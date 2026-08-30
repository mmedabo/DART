#!/usr/bin/env python3
"""Validate the macOS/MPS port without downloading the SAM3 checkpoint.

`facebook/sam3` is a gated HuggingFace repo, so the real weights may not be
available. Detection *accuracy* needs them — but nothing else does. This script
builds the model with randomly initialised weights and exercises every code path
the macOS port touches:

  * model construction and placement on MPS (the `.cuda()` bug would strand it
    on the CPU)
  * a full ViT-H + encoder/decoder forward pass under fp16 autocast on Metal
  * the Triton-free fallbacks, reached simply by importing on a Mac
  * MPS vs CPU agreement on identical weights and inputs — the check that says
    whether Metal's fp16 is trustworthy for this model

A pass means the port is sound and only the gated download stands between you
and real detections. It says nothing about detection quality, which needs the
real weights.

Usage:
    python scripts/validate_mac_port.py
    python scripts/validate_mac_port.py --imgsz 224      # lower memory
    python scripts/validate_mac_port.py --skip-cpu-check # faster, less thorough

Memory: builds one ViT-H (~850M parameters, ~3.4 GB in fp32). On an 8 GB
machine, use --imgsz 224 and expect swapping. The model is built once and moved
between devices rather than duplicated.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from sam3.device import describe_device, get_device, synchronize  # noqa: E402


# Divisible by 14 (the ViT patch size); small enough to keep this quick.
DEFAULT_IMGSZ = 336
CLASSES = ["person", "car"]


def build_model(imgsz, device):
    """Build SAM3 with random weights — no checkpoint, no download."""
    from sam3.model_builder import build_sam3_image_model

    print(f"  Building SAM3 with random weights on {device} ...")
    t0 = time.perf_counter()
    model = build_sam3_image_model(
        device=device,
        eval_mode=True,
        # The two arguments that matter here: no local checkpoint, and do not
        # reach for the gated HuggingFace repo.
        checkpoint_path=None,
        load_from_HF=False,
    )
    if imgsz != 1008:
        model.backbone.vision_backbone.position_encoding.precompute_for_resolution(
            imgsz
        )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Built in {time.perf_counter() - t0:.1f}s ({n_params/1e6:.0f}M parameters)")
    return model


def run_once(model, device, imgsz, seed=0, warmup=True):
    """Run one detection pass. Returns (results, backbone features, seconds).

    The backbone features are what the cross-check compares. With random
    weights the presence head fires for nothing, so the detection list comes
    back empty on every backend — comparing empty tensors would pass
    vacuously. The backbone output is always populated and is where the bulk
    of the fp16 matmul work happens, so it is the honest signal.
    """
    from PIL import Image
    from sam3.model.sam3_multiclass_fast import Sam3MultiClassPredictorFast

    model.to(device)

    predictor = Sam3MultiClassPredictorFast(
        model,
        device=device,
        resolution=imgsz,
        use_fp16=True,
        # Random weights make every class look absent; disable the early exit
        # so the encoder/decoder actually run.
        presence_threshold=0.0,
        detection_only=True,
    )
    predictor.set_classes(CLASSES)

    # A fixed synthetic image, so CPU and MPS see byte-identical input.
    generator = torch.Generator().manual_seed(seed)
    array = torch.randint(0, 256, (imgsz, imgsz, 3), generator=generator, dtype=torch.uint8)
    image = Image.fromarray(array.numpy(), mode="RGB")

    # Metal compiles shaders on first dispatch, so an untimed warmup is the
    # difference between measuring the model and measuring compilation.
    if warmup:
        warm_state = predictor.set_image(image)
        predictor.predict(warm_state, confidence_threshold=0.0, nms_threshold=1.0)
        synchronize(device)

    synchronize(device)
    t0 = time.perf_counter()
    state = predictor.set_image(image)
    results = predictor.predict(state, confidence_threshold=0.0, nms_threshold=1.0)
    synchronize(device)
    elapsed = time.perf_counter() - t0

    # Flatten the backbone feature maps into one comparable vector.
    backbone_out = state.get("backbone_out", {})
    feats = []
    for value in backbone_out.values():
        if isinstance(value, torch.Tensor):
            feats.append(value.detach().float().reshape(-1).cpu())
        elif isinstance(value, (list, tuple)):
            feats.extend(
                v.detach().float().reshape(-1).cpu()
                for v in value
                if isinstance(v, torch.Tensor)
            )
    features = torch.cat(feats) if feats else torch.empty(0)

    return results, features, elapsed


def check_results(results, device):
    """Sanity-check the output structure and look for NaN/Inf."""
    problems = []

    for key in ("boxes", "scores", "class_ids"):
        if key not in results:
            problems.append(f"missing '{key}' in results")

    scores = results.get("scores")
    boxes = results.get("boxes")

    if scores is not None:
        if scores.device.type != device.split(":")[0]:
            problems.append(
                f"scores came back on {scores.device.type}, expected {device} "
                f"— the model may not have been moved to the accelerator"
            )
        if not torch.isfinite(scores).all():
            problems.append(
                "scores contain NaN or Inf — fp16 overflow on this backend"
            )
    if boxes is not None and boxes.numel() and not torch.isfinite(boxes).all():
        problems.append("boxes contain NaN or Inf")

    return problems


def main():
    parser = argparse.ArgumentParser(
        description="Validate the macOS/MPS port using random weights."
    )
    parser.add_argument(
        "--imgsz", type=int, default=DEFAULT_IMGSZ,
        help=f"Input resolution, divisible by 14 (default {DEFAULT_IMGSZ}). "
             f"Use 224 on a low-memory machine.",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Force a device (mps, cuda, cpu) instead of auto-detecting. Use "
             "this to check that an explicitly requested device is honoured "
             "everywhere, not just the auto-detected one.",
    )
    parser.add_argument(
        "--skip-cpu-check", action="store_true",
        help="Skip the CPU cross-check. Faster, but does not verify MPS numerics.",
    )
    parser.add_argument(
        "--tolerance", type=float, default=0.05,
        help="Max acceptable relative difference in backbone features between "
             "MPS and CPU, as a fraction (default 0.05 = 5%%).",
    )
    args = parser.parse_args()

    if args.imgsz % 14 != 0:
        print(f"ERROR: --imgsz must be divisible by 14, got {args.imgsz}")
        return 1

    print("=" * 62)
    print("DART macOS port validation (random weights, no checkpoint)")
    print("=" * 62)

    device = get_device(args.device)
    print(f"\n{describe_device(device)}")
    print(f"Resolution: {args.imgsz}px\n")

    if device == "cpu":
        print("NOTE: no accelerator detected — this only validates the CPU path.")
        print("      Run scripts/check_mac_env.py to diagnose MPS.\n")

    print("Step 1: build the model")
    try:
        model = build_model(args.imgsz, device)
    except Exception as exc:
        print(f"\nFAILED to build the model: {type(exc).__name__}: {exc}")
        raise

    # Every tensor must sit on the requested device. Submodules that build
    # caches from a *global* device lookup rather than their own placement
    # strand them on the auto-detected accelerator, which surfaces later as
    # "expected all tensors to be on the same device" inside the encoder.
    stray = {
        str(t.device)
        for t in list(model.parameters()) + list(model.buffers())
        if t.device.type != device.split(":")[0]
    }
    if stray:
        print(f"  PROBLEM: model holds tensors on {sorted(stray)}, "
              f"but {device} was requested")
        print("\nResult: FAILED")
        return 1
    print(f"  All parameters and buffers are on {device}")

    print(f"\nStep 2: forward pass on {device}")
    results, features, elapsed = run_once(model, device, args.imgsz)
    n_dets = len(results["scores"])
    print(f"  Completed in {elapsed*1000:.0f}ms, {n_dets} raw detections")
    print(f"  backbone features: {features.numel()} values")
    if features.numel() == 0:
        print("  PROBLEM: the backbone produced no features")
        print("\nResult: FAILED")
        return 1
    if not torch.isfinite(features).all():
        print(f"  PROBLEM: backbone features contain NaN or Inf — fp16 "
              f"overflow on {device}")
        print("\nResult: FAILED")
        return 1
    print(f"  Features are finite (mean {features.mean():.4f}, "
          f"std {features.std():.4f})")

    problems = check_results(results, device)
    if problems:
        for problem in problems:
            print(f"  PROBLEM: {problem}")
        print("\nResult: FAILED")
        return 1
    print("  Output is well-formed and finite")

    # Random weights make absolute values meaningless. Agreement between
    # backends on identical weights is the signal that matters.
    if args.skip_cpu_check or device == "cpu":
        print("\nStep 3: CPU cross-check skipped")
    else:
        print("\nStep 3: CPU cross-check (same weights, same input)")
        print("  This is slow — a ViT-H forward pass on the CPU.")
        _, cpu_features, cpu_elapsed = run_once(model, "cpu", args.imgsz)
        print(f"  Completed in {cpu_elapsed:.1f}s")

        if features.shape != cpu_features.shape:
            print(
                f"  PROBLEM: feature shape mismatch "
                f"{tuple(features.shape)} vs {tuple(cpu_features.shape)}"
            )
            print("\nResult: FAILED")
            return 1

        diff = (features - cpu_features).abs()
        scale = cpu_features.abs().mean().item()
        mean_diff = diff.mean().item()
        max_diff = diff.max().item()
        relative = mean_diff / max(scale, 1e-6)
        print(
            f"  mean |{device} - cpu| = {mean_diff:.4f} "
            f"({relative*100:.1f}% of mean feature magnitude {scale:.4f})"
        )
        print(f"  max |{device} - cpu| = {max_diff:.4f}")

        if relative > args.tolerance:
            print(
                f"  PROBLEM: {device} and CPU features differ by "
                f"{relative*100:.1f}%, above the {args.tolerance*100:.0f}% "
                f"tolerance. Metal fp16 is not reproducing the CPU result for "
                f"this model; fp16 should be made opt-in on MPS."
            )
            print("\nResult: FAILED")
            return 1
        print(f"  Within tolerance — {device} fp16 tracks the CPU reference")

        speedup = cpu_elapsed / max(elapsed, 1e-6)
        print(f"  {device} is {speedup:.1f}x faster than CPU at {args.imgsz}px")
        if speedup < 1.5 and args.imgsz < 500:
            print(
                f"  (At {args.imgsz}px there is too little work for the GPU to "
                f"pay off — kernel-launch overhead dominates. Re-run with "
                f"--imgsz 672 for a representative number.)"
            )

    print("\n" + "=" * 62)
    print("Result: PASSED — the macOS port works end to end.")
    print("Detection *quality* still needs the real weights from")
    print("https://huggingface.co/facebook/sam3 (gated; request access there).")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
