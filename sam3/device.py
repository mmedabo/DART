# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Device abstraction for DART.

DART was originally written for CUDA on Windows: `torch.cuda.synchronize()`,
`torch.autocast("cuda", ...)` and `.cuda()` are hard-coded throughout the
codebase. This module centralises those calls so the same code runs on Apple
Silicon (MPS), CUDA and CPU.

The rules encoded here:

* **Auto-detection order is MPS → CUDA → CPU.** On an Apple Silicon Mac the
  GPU is the only accelerator, so it is picked first.
* **Synchronisation is a no-op on CPU** and dispatches to the right backend
  otherwise. Timing code must call `synchronize()` or it will measure the
  time to *enqueue* work, not to run it.
* **Autocast dtype is float16 on MPS.** MPS has no bfloat16 matmul support on
  many macOS versions, and float32 accumulation is what the Metal backend
  does internally anyway.
* **Every CUDA-only feature has an explicit capability check** rather than
  failing deep inside a kernel launch with an opaque error.

Typical use::

    from sam3.device import get_device, synchronize, autocast

    device = get_device()            # "mps" on Apple Silicon
    with autocast(device, enabled=use_fp16):
        feats = backbone(images)
    synchronize(device)
"""

from __future__ import annotations

import contextlib
import os
import platform
from typing import Optional, Union

import torch

__all__ = [
    "get_device",
    "resolve_device",
    "normalize_device",
    "device_type",
    "is_mps",
    "is_cuda",
    "is_cpu",
    "synchronize",
    "empty_cache",
    "autocast",
    "autocast_dtype",
    "disable_autocast",
    "no_autocast",
    "supports_fp16",
    "supports_bf16",
    "module_device",
    "to_device",
    "device_name",
    "describe_device",
    "assert_cuda",
    "has_cuda_graphs",
    "has_triton",
    "has_tensorrt",
    "is_apple_silicon",
    "max_memory_allocated",
    "reset_peak_memory_stats",
]

DeviceLike = Union[str, torch.device, None]

# Honoured by `get_device()` so users can force a backend without editing code,
# e.g. `DART_DEVICE=cpu python demo_multiclass.py ...`
_DEVICE_ENV_VAR = "DART_DEVICE"


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #


def is_apple_silicon() -> bool:
    """True on an arm64 macOS host (M1/M2/M3/M4...)."""
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    if backend is None:
        return False
    try:
        return bool(backend.is_available() and backend.is_built())
    except Exception:
        return False


def get_device(preferred: DeviceLike = None) -> str:
    """Return the device string DART should run on.

    Resolution order:

    1. An explicit `preferred` argument (anything other than ``None``/``"auto"``).
    2. The ``DART_DEVICE`` environment variable.
    3. Auto-detection: MPS → CUDA → CPU.

    A requested backend that is unavailable falls back to the next best option
    with a warning rather than crashing, so a CUDA-flavoured command line still
    runs on a Mac.
    """
    if preferred is not None and str(preferred) != "auto":
        return resolve_device(preferred)

    env = os.environ.get(_DEVICE_ENV_VAR)
    if env:
        return resolve_device(env)

    if _mps_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def resolve_device(spec: DeviceLike) -> str:
    """Normalise `spec` to a usable device string, downgrading if unavailable."""
    if spec is None or str(spec) == "auto":
        return get_device()

    spec = str(spec)
    kind = spec.split(":", 1)[0]

    if kind == "cuda" and not torch.cuda.is_available():
        fallback = "mps" if _mps_available() else "cpu"
        _warn(
            f"CUDA was requested but is not available on this machine; "
            f"falling back to '{fallback}'. "
            f"Set {_DEVICE_ENV_VAR} to override."
        )
        return fallback

    if kind == "mps" and not _mps_available():
        fallback = "cuda" if torch.cuda.is_available() else "cpu"
        _warn(
            f"MPS was requested but is not available on this machine "
            f"(needs macOS 12.3+ on Apple Silicon with an MPS-enabled PyTorch); "
            f"falling back to '{fallback}'."
        )
        return fallback

    return spec


def normalize_device(spec: DeviceLike) -> torch.device:
    """Like `resolve_device`, but returns a `torch.device`."""
    return torch.device(resolve_device(spec))


def device_type(spec: DeviceLike) -> str:
    """Return just the backend name (``"mps"``, ``"cuda"`` or ``"cpu"``)."""
    if spec is None:
        return get_device()
    if isinstance(spec, torch.device):
        return spec.type
    return str(spec).split(":", 1)[0]


def is_mps(spec: DeviceLike = None) -> bool:
    return device_type(spec) == "mps"


def is_cuda(spec: DeviceLike = None) -> bool:
    return device_type(spec) == "cuda"


def is_cpu(spec: DeviceLike = None) -> bool:
    return device_type(spec) == "cpu"


# --------------------------------------------------------------------------- #
# Synchronisation and memory
# --------------------------------------------------------------------------- #


def synchronize(spec: DeviceLike = None) -> None:
    """Block until queued work on `spec` has finished.

    A no-op on CPU. Call this before reading a timer — both CUDA and MPS
    dispatch asynchronously, so without it you time the enqueue, not the work.
    """
    kind = device_type(spec)
    if kind == "cuda":
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    elif kind == "mps":
        backend = getattr(torch, "mps", None)
        if backend is not None and hasattr(backend, "synchronize"):
            backend.synchronize()


def empty_cache(spec: DeviceLike = None) -> None:
    """Release cached allocator blocks back to the driver."""
    kind = device_type(spec)
    if kind == "cuda":
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elif kind == "mps":
        backend = getattr(torch, "mps", None)
        if backend is not None and hasattr(backend, "empty_cache"):
            backend.empty_cache()


def max_memory_allocated(spec: DeviceLike = None) -> int:
    """Peak allocated bytes on `spec`, or 0 where the backend can't report it."""
    kind = device_type(spec)
    if kind == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    if kind == "mps":
        backend = getattr(torch, "mps", None)
        getter = getattr(backend, "current_allocated_memory", None)
        if getter is not None:
            # MPS exposes current, not peak, allocation.
            return int(getter())
    return 0


def reset_peak_memory_stats(spec: DeviceLike = None) -> None:
    if device_type(spec) == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


# --------------------------------------------------------------------------- #
# Precision
# --------------------------------------------------------------------------- #


def supports_fp16(spec: DeviceLike = None) -> bool:
    """Whether half precision is worth using on `spec`.

    True on CUDA and MPS. False on CPU, where fp16 is emulated and slower than
    fp32 for essentially every op in this codebase.
    """
    return device_type(spec) in ("cuda", "mps")


def supports_bf16(spec: DeviceLike = None) -> bool:
    """Whether bfloat16 is natively supported.

    MPS support for bfloat16 is incomplete across macOS versions, so DART
    treats it as unsupported there and uses float16 instead.
    """
    kind = device_type(spec)
    if kind == "cuda":
        return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    if kind == "cpu":
        return True
    return False


def autocast_dtype(spec: DeviceLike = None) -> torch.dtype:
    """The half-precision dtype to autocast to on `spec`."""
    kind = device_type(spec)
    if kind == "mps":
        # MPS autocast only implements float16.
        return torch.float16
    if kind == "cpu":
        return torch.bfloat16
    return torch.float16


def disable_autocast():
    """Force full precision for a block, on every backend.

    ``torch.autocast(device_type="cuda", enabled=False)`` only suppresses *CUDA*
    autocast. Under MPS autocast it is a no-op, so a block meant to run in fp32
    would silently run in fp16 — which matters for the numerically sensitive
    parts of this model (RoPE tables, coordinate maths, normalisation).
    This disables autocast for every backend that could be active.
    """
    stack = contextlib.ExitStack()
    for kind in ("cuda", "mps", "cpu"):
        try:
            stack.enter_context(torch.autocast(device_type=kind, enabled=False))
        except (RuntimeError, ValueError):
            # Backend not compiled into this PyTorch build; nothing to disable.
            continue
    return stack


def no_autocast(fn):
    """Decorator form of `disable_autocast`, for precision-sensitive methods."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with disable_autocast():
            return fn(*args, **kwargs)

    return wrapper


def autocast(
    spec: DeviceLike = None,
    dtype: Optional[torch.dtype] = None,
    enabled: bool = True,
    prefer_bf16: bool = False,
):
    """Device-agnostic replacement for ``torch.autocast("cuda", ...)``.

    Returns a context manager. Autocast is disabled on CPU regardless of
    `enabled`, because half precision on CPU is a slowdown, not a speedup.

    `prefer_bf16` asks for bfloat16 where the backend supports it (CUDA), and
    quietly uses float16 where it does not (MPS). Call sites that hard-coded
    bfloat16 for CUDA use this — asking MPS for bfloat16 directly would fail.
    """
    kind = device_type(spec)

    if not enabled or kind == "cpu":
        return contextlib.nullcontext()

    if dtype is None:
        dtype = (
            torch.bfloat16
            if (prefer_bf16 and supports_bf16(kind))
            else autocast_dtype(kind)
        )

    try:
        return torch.autocast(device_type=kind, dtype=dtype, enabled=True)
    except (RuntimeError, ValueError):
        # Older PyTorch builds may not implement autocast for this backend.
        return contextlib.nullcontext()


# --------------------------------------------------------------------------- #
# Placement
# --------------------------------------------------------------------------- #


def module_device(module, default: str = "cpu") -> torch.device:
    """The device a module's own tensors live on.

    Use this — never `get_device()` — when a module builds a cache or lookup
    table for its own use. `get_device()` answers "what accelerator should DART
    use?", which is a *global* question; a submodule must follow the model it
    belongs to. Asking the global question inside a module strands its caches on
    the auto-detected accelerator when the caller requested a different device,
    producing "expected all tensors to be on the same device" at forward time.

    Falls back to `default` (CPU) when the module holds no tensors yet, since
    that is where a freshly constructed module's parameters are.
    """
    for tensor in module.parameters():
        return tensor.device
    for tensor in module.buffers():
        return tensor.device
    return torch.device(default)


def to_device(obj, spec: DeviceLike = None, non_blocking: bool = False):
    """Move a tensor / module / (nested) container to `spec`.

    Replaces bare ``.cuda()`` calls. ``non_blocking`` is ignored on MPS and CPU,
    which have no equivalent of CUDA's pinned-memory async copy.
    """
    device = normalize_device(spec)
    kind = device.type

    if obj is None:
        return None

    if isinstance(obj, torch.Tensor):
        if kind == "cuda":
            return obj.to(device, non_blocking=non_blocking)
        return obj.to(device)

    if isinstance(obj, torch.nn.Module):
        return obj.to(device)

    if isinstance(obj, dict):
        return {k: to_device(v, device, non_blocking) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        moved = [to_device(v, device, non_blocking) for v in obj]
        return type(obj)(moved) if isinstance(obj, tuple) else moved

    return obj


# --------------------------------------------------------------------------- #
# Capabilities
# --------------------------------------------------------------------------- #


def has_cuda_graphs(spec: DeviceLike = None) -> bool:
    """CUDA graph capture is a CUDA-only feature; MPS has no equivalent."""
    return device_type(spec) == "cuda" and torch.cuda.is_available()


def has_triton() -> bool:
    """Whether Triton is importable.

    Triton ships no macOS wheels, so this is False on every Mac. Call sites must
    have a PyTorch or OpenCV fallback.
    """
    try:
        import triton  # noqa: F401
    except Exception:
        return False
    return True


def has_tensorrt() -> bool:
    """Whether TensorRT is importable. Always False on macOS — NVIDIA ships no
    macOS build."""
    try:
        import tensorrt  # noqa: F401
    except Exception:
        return False
    return True


def assert_cuda(feature: str, spec: DeviceLike = None) -> None:
    """Raise a clear, actionable error when a CUDA-only feature is requested.

    Used to turn opaque failures deep in a kernel launch into a message that
    names the feature and the Mac alternative.
    """
    if device_type(spec) == "cuda" and torch.cuda.is_available():
        return

    current = device_type(spec)
    raise RuntimeError(
        f"{feature} requires an NVIDIA GPU with CUDA, but the active device is "
        f"'{current}'.\n"
        f"On Apple Silicon use the PyTorch MPS path instead — drop the TensorRT "
        f"(`--trt` / `--trt-enc-dec`) and CUDA-graph flags and DART will run the "
        f"equivalent computation on the Metal backend.\n"
        f"See the 'Running on macOS' section of the README."
    )


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def device_name(spec: DeviceLike = None) -> str:
    """A human-readable name for the accelerator, for logs and benchmarks."""
    kind = device_type(spec)
    if kind == "cuda" and torch.cuda.is_available():
        index = 0
        if isinstance(spec, torch.device) and spec.index is not None:
            index = spec.index
        elif isinstance(spec, str) and ":" in spec:
            index = int(spec.split(":", 1)[1])
        return torch.cuda.get_device_name(index)
    if kind == "mps":
        machine = platform.machine()
        return f"Apple Silicon GPU ({machine}, Metal/MPS)"
    return platform.processor() or platform.machine() or "CPU"


def describe_device(spec: DeviceLike = None) -> str:
    """One-line summary used by the demos on startup."""
    kind = device_type(spec)
    name = device_name(spec)
    precision = "fp16" if supports_fp16(kind) else "fp32"
    return f"device={kind} ({name}), autocast={precision}"


def setup_backend(spec: DeviceLike = None) -> str:
    """Apply per-backend performance settings. Returns the resolved device.

    Call once at startup. On CUDA this enables TF32 on Ampere+; on MPS it turns
    on the CPU fallback for the handful of ops the Metal backend still lacks,
    so a missing kernel degrades to a slow op instead of a hard crash.
    """
    device = resolve_device(spec)
    kind = device_type(device)

    if kind == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        if props.major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    elif kind == "mps":
        # Opt in unless the user has explicitly set it themselves.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    return device


def _warn(message: str) -> None:
    import warnings

    warnings.warn(f"[DART] {message}", RuntimeWarning, stacklevel=3)
