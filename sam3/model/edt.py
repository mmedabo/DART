# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

"""Euclidean distance transform (EDT).

Two implementations live here:

* `edt_triton` — the original Triton kernel, used when Triton is installed and
  the input is on CUDA.
* `edt_cpu_fallback` — a portable OpenCV/SciPy implementation used everywhere
  else.

`edt` dispatches between them and is what callers should use. Triton publishes
no macOS wheels, so on Apple Silicon the fallback is always taken; importing
this module must therefore never require Triton.
"""

import numpy as np
import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - platform dependent
    HAS_TRITON = False

    class _TritonStub:
        """Keeps the ``@triton.jit`` decorator and ``tl.constexpr`` annotation
        below importable without Triton.

        The decorated kernel is never *called* on a Triton-less machine — `edt`
        routes to the fallback — so leaving the function undecorated is enough
        to let the module import. Attribute access returns an inert placeholder
        because Python evaluates the `horizontal: tl.constexpr` annotation at
        definition time.
        """

        @staticmethod
        def jit(fn):
            return fn

        def __getattr__(self, name):
            return _TritonStub

    triton = _TritonStub()  # type: ignore[assignment]
    tl = _TritonStub()  # type: ignore[assignment]

"""
Disclaimer: This implementation is not meant to be extremely efficient. A CUDA kernel would likely be more efficient.
Even in Triton, there may be more suitable algorithms.

The goal of this kernel is to mimic cv2.distanceTransform(input, cv2.DIST_L2, 0).
Recall that the euclidean distance transform (EDT) calculates the L2 distance to the closest zero pixel for each pixel of the source image.

For images of size NxN, the naive algorithm would be to compute pairwise distances between every pair of points, leading to a O(N^4) algorithm, which is obviously impractical.
One can do better using the following approach:
- First, compute the distance to the closest point in the same row. We can write it as Row_EDT[i,j] = min_k (sqrt((k-j)^2) if input[i,k]==0 else +infinity). With a naive implementation, this step has a O(N^3) complexity
- Then, because of triangular inequality, we notice that the EDT for a given location [i,j] is the min of the row EDTs in the same column. EDT[i,j] = min_k Row_EDT[k, j]. This is also O(N^3)

Overall, this algorithm is quite amenable to parallelization, and has a complexity O(N^3). Can we do better?

It turns out that we can leverage the structure of the L2 distance (nice and convex) to find the minimum in a more efficient way.
We follow the algorithm from "Distance Transforms of Sampled Functions" (https://cs.brown.edu/people/pfelzens/papers/dt-final.pdf), which is also what's implemented in opencv

For a single dimension EDT, we can compute the EDT of an arbitrary function F, that we discretize over the grid. Note that for the binary EDT that we're interested in, we can set F(i,j) = 0 if input[i,j]==0 else +infinity
For now, we'll compute the EDT squared, and will take the sqrt only at the very end.
The basic idea is that each point at location i spawns a parabola around itself, with a bias equal to F(i). So specifically, we're looking at the parabola (x - i)^2 + F(i)
When we're looking for the row EDT at location j, we're effectively looking for min_i (x-i)^2 + F(i). In other word we want to find the lowest parabola at location j.

To do this efficiently, we need to maintain the lower envelope of the union of parabolas. This can be constructed on the fly using a sort of stack approach:
 - every time we want to add a new parabola, we check if it may be covering the current right-most parabola. If so, then that parabola was useless, so we can pop it from the stack
 - repeat until we can't find any more parabola to pop. Then push the new one.

This algorithm runs in O(N) for a single row, so overall O(N^2) when applied to all rows
Similarly as before, we notice that we can decompose the algorithm for rows and columns, leading to an overall run-time of O(N^2)

This algorithm is less suited for to GPUs, since the one-dimensional EDT computation is quite sequential in nature. However, we can parallelize over batch and row dimensions.
In Triton, things are particularly bad at the moment, since there is no support for reading/writing to the local memory at a specific index (a local gather is coming soon, see https://github.com/triton-lang/triton/issues/974, but no mention of writing, ie scatter)
One could emulate these operations with masking, but in initial tests, it proved to be worst than naively reading and writing to the global memory. My guess is that the cache is compensating somewhat for the repeated single-point accesses.


The timing obtained on a H100 for a random batch of masks of dimension 256 x 1024 x 1024 are as follows:
- OpenCV: 1780ms (including round-trip to cpu, but discounting the fact that it introduces a synchronization point)
- triton, O(N^3) algo: 627ms
- triton, O(N^2) algo: 322ms

Overall, despite being quite naive, this implementation is roughly 5.5x faster than the openCV cpu implem

"""


@triton.jit
def edt_kernel(inputs_ptr, outputs_ptr, v, z, height, width, horizontal: tl.constexpr):
    # This is a somewhat verbatim implementation of the efficient 1D EDT algorithm described above
    # It can be applied horizontally or vertically depending if we're doing the first or second stage.
    # It's parallelized across batch+row (or batch+col if horizontal=False)
    # TODO: perhaps the implementation can be revisited if/when local gather/scatter become available in triton
    batch_id = tl.program_id(axis=0)
    if horizontal:
        row_id = tl.program_id(axis=1)
        block_start = (batch_id * height * width) + row_id * width
        length = width
        stride = 1
    else:
        col_id = tl.program_id(axis=1)
        block_start = (batch_id * height * width) + col_id
        length = height
        stride = width

    # This will be the index of the right most parabola in the envelope ("the top of the stack")
    k = 0
    for q in range(1, length):
        # Read the function value at the current location. Note that we're doing a singular read, not very efficient
        cur_input = tl.load(inputs_ptr + block_start + (q * stride))
        # location of the parabola on top of the stack
        r = tl.load(v + block_start + (k * stride))
        # associated boundary
        z_k = tl.load(z + block_start + (k * stride))
        # value of the function at the parabola location
        previous_input = tl.load(inputs_ptr + block_start + (r * stride))
        # intersection between the two parabolas
        s = (cur_input - previous_input + q * q - r * r) / (q - r) / 2

        # we'll pop as many parabolas as required
        while s <= z_k and k - 1 >= 0:
            k = k - 1
            r = tl.load(v + block_start + (k * stride))
            z_k = tl.load(z + block_start + (k * stride))
            previous_input = tl.load(inputs_ptr + block_start + (r * stride))
            s = (cur_input - previous_input + q * q - r * r) / (q - r) / 2

        # Store the new one
        k = k + 1
        tl.store(v + block_start + (k * stride), q)
        tl.store(z + block_start + (k * stride), s)
        if k + 1 < length:
            tl.store(z + block_start + ((k + 1) * stride), 1e9)

    # Last step, we read the envelope to find the min in every location
    k = 0
    for q in range(length):
        while (
            k + 1 < length
            and tl.load(
                z + block_start + ((k + 1) * stride), mask=(k + 1) < length, other=q
            )
            < q
        ):
            k += 1
        r = tl.load(v + block_start + (k * stride))
        d = q - r
        old_value = tl.load(inputs_ptr + block_start + (r * stride))
        tl.store(outputs_ptr + block_start + (q * stride), old_value + d * d)


def edt_cpu_fallback(data: torch.Tensor) -> torch.Tensor:
    """Portable EDT for devices without Triton (Apple Silicon / MPS, CPU).

    Matches `edt_triton` semantics: input is a (B, H, W) boolean batch and the
    output is the L2 distance from each True pixel to the nearest False pixel,
    equivalent to a batched ``cv2.distanceTransform(img, cv2.DIST_L2, 0)``.

    The transform runs on the CPU via OpenCV (SciPy if OpenCV is missing) and
    the result is moved back to the input device. This costs a device sync, but
    the EDT is only used for interactive click sampling, not in the detection
    hot path.
    """
    assert data.dim() == 3, f"expected (B, H, W), got {tuple(data.shape)}"

    device = data.device
    arrays = data.detach().to("cpu").numpy().astype(np.uint8)

    try:
        import cv2

        out = np.stack(
            [cv2.distanceTransform(img, cv2.DIST_L2, 0) for img in arrays]
        ).astype(np.float32)
    except ImportError:
        from scipy import ndimage

        # distance_transform_edt measures distance to the nearest zero, which is
        # the same quantity cv2.distanceTransform returns.
        out = np.stack(
            [ndimage.distance_transform_edt(img) for img in arrays]
        ).astype(np.float32)

    return torch.from_numpy(out).to(device)


def edt(data: torch.Tensor) -> torch.Tensor:
    """Euclidean distance transform, dispatched to the best available backend.

    Uses the Triton kernel for CUDA tensors when Triton is installed, and the
    OpenCV fallback otherwise (always the case on macOS).
    """
    if HAS_TRITON and data.is_cuda:
        return edt_triton(data)
    return edt_cpu_fallback(data)


def edt_triton(data: torch.Tensor):
    """
    Computes the Euclidean Distance Transform (EDT) of a batch of binary images.

    Args:
        data: A tensor of shape (B, H, W) representing a batch of binary images.

    Returns:
        A tensor of the same shape as data containing the EDT.
        It should be equivalent to a batched version of cv2.distanceTransform(input, cv2.DIST_L2, 0)
    """
    assert data.dim() == 3
    assert data.is_cuda
    B, H, W = data.shape
    data = data.contiguous()

    # Allocate the "function" tensor. Implicitly the function is 0 if data[i,j]==0 else +infinity
    output = torch.where(data, 1e18, 0.0)
    assert output.is_contiguous()

    # Scratch tensors for the parabola stacks
    parabola_loc = torch.zeros(B, H, W, dtype=torch.uint32, device=data.device)
    parabola_inter = torch.empty(B, H, W, dtype=torch.float, device=data.device)
    parabola_inter[:, :, 0] = -1e18
    parabola_inter[:, :, 1] = 1e18

    # Grid size (number of blocks)
    grid = (B, H)

    # Launch initialization kernel
    edt_kernel[grid](
        output.clone(),
        output,
        parabola_loc,
        parabola_inter,
        H,
        W,
        horizontal=True,
    )

    # reset the parabola stacks
    parabola_loc.zero_()
    parabola_inter[:, :, 0] = -1e18
    parabola_inter[:, :, 1] = 1e18

    grid = (B, W)
    edt_kernel[grid](
        output.clone(),
        output,
        parabola_loc,
        parabola_inter,
        H,
        W,
        horizontal=False,
    )
    # don't forget to take sqrt at the end
    return output.sqrt()
