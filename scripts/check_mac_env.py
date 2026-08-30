#!/usr/bin/env python3
"""Environment doctor for running DART on macOS (Apple Silicon).

Checks the things that actually break a Mac install — an x86 Python under
Rosetta, a PyTorch built without MPS, a missing OpenCV fallback for video — and
reports what is unavailable by design (TensorRT, Triton, decord) so those are
not mistaken for setup failures.

Usage:
    python scripts/check_mac_env.py
    python scripts/check_mac_env.py --run-smoke-test   # also runs a tiny MPS matmul

Exit status is 0 when DART can run, 1 when something is genuinely broken.
"""

import argparse
import importlib
import platform
import sys
from pathlib import Path

# Work from a plain checkout too, not only from an installed package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OK = "  [ok]  "
WARN = "  [warn]"
FAIL = "  [FAIL]"
NA = "  [n/a] "


class Report:
    """Collects check results and tracks whether anything is fatal."""

    def __init__(self):
        self.failed = False
        self.warned = False

    def ok(self, message):
        print(f"{OK} {message}")

    def na(self, message):
        print(f"{NA} {message}")

    def warn(self, message):
        self.warned = True
        print(f"{WARN} {message}")

    def fail(self, message):
        self.failed = True
        print(f"{FAIL} {message}")


def check_platform(report):
    """Print platform facts. Returns True on Apple Silicon."""
    print("\nPlatform")
    system = platform.system()
    machine = platform.machine()

    if system != "Darwin":
        report.na(
            f"Not macOS ({system}/{machine}). This script checks the Mac path; "
            f"DART also runs on CUDA and CPU."
        )
        report.ok(
            f"Python {sys.version_info.major}.{sys.version_info.minor}"
            f".{sys.version_info.micro} ({machine})"
        )
        return False

    if machine == "arm64":
        report.ok(f"macOS on Apple Silicon ({machine}), release {platform.mac_ver()[0]}")
    elif machine == "x86_64":
        report.fail(
            "Python is running as x86_64. On an Apple Silicon Mac this means "
            "Python is under Rosetta and cannot reach the GPU — MPS is "
            "unavailable to x86 processes.\n"
            "        Fix: install an arm64 Python (e.g. an arm64 Miniforge or "
            "python.org universal2 build) and recreate the environment."
        )
    else:
        report.warn(f"Unrecognised macOS architecture: {machine}")

    version = sys.version_info
    if version < (3, 11):
        report.fail(
            f"Python {version.major}.{version.minor} is too old; DART needs 3.11+."
        )
    else:
        report.ok(f"Python {version.major}.{version.minor}.{version.micro} ({machine})")

    return machine == "arm64"


def check_torch(report, on_apple_silicon):
    """Check torch, and MPS availability.

    A missing MPS backend is only a failure on Apple Silicon — elsewhere it is
    simply not the relevant accelerator, so it is reported as informational.
    """
    print("\nPyTorch and MPS")
    try:
        import torch
    except ImportError:
        report.fail(
            "torch is not installed. Install it first:\n"
            "        pip install torch torchvision"
        )
        return None

    report.ok(f"torch {torch.__version__}")

    # Off Apple Silicon, no MPS is expected rather than broken.
    mps_problem = report.fail if on_apple_silicon else report.na

    backend = getattr(torch.backends, "mps", None)
    if backend is None:
        mps_problem(
            "This PyTorch build has no MPS backend at all. On Apple Silicon, "
            "install the official arm64 wheel: "
            "pip install --force-reinstall torch torchvision"
        )
        return torch

    if not backend.is_built():
        mps_problem(
            "PyTorch was built without MPS support. On Apple Silicon, reinstall "
            "the official macOS wheel: "
            "pip install --force-reinstall torch torchvision"
        )
    elif not backend.is_available():
        mps_problem(
            "MPS is built but unavailable. On a Mac this usually means macOS is "
            "older than 12.3, or Python is running under Rosetta."
        )
    else:
        report.ok("MPS backend is built and available — DART will use the GPU")

    if not on_apple_silicon and torch.cuda.is_available():
        report.ok(f"CUDA is available: {torch.cuda.get_device_name(0)}")

    return torch


def check_core_imports(report):
    print("\nCore dependencies")
    required = [
        ("numpy", "array maths"),
        ("cv2", "video decoding and image IO (the decord replacement on macOS)"),
        ("PIL", "image IO"),
        ("torchvision", "transforms and NMS"),
        ("transformers", "text encoder"),
        ("huggingface_hub", "checkpoint download"),
        ("timm", "backbone layers"),
        ("scipy", "distance transform fallback"),
    ]
    for name, purpose in required:
        try:
            importlib.import_module(name)
        except ImportError:
            report.fail(f"{name} is missing — needed for {purpose}. Run: pip install -e .")
        else:
            report.ok(f"{name} ({purpose})")


def check_unavailable_by_design(report):
    print("\nNot available on macOS (expected — DART falls back automatically)")
    expectations = [
        (
            "tensorrt",
            "NVIDIA publishes no macOS build",
            "the PyTorch backbone runs on MPS instead; omit --trt/--trt-enc-dec",
        ),
        (
            "triton",
            "Triton publishes no macOS wheels",
            "the RMSNorm, focal-loss and EDT kernels use PyTorch/OpenCV fallbacks",
        ),
        (
            "decord",
            "no Apple Silicon wheel, and it will not build from source",
            "video decoding falls back to OpenCV",
        ),
    ]
    for name, why, fallback in expectations:
        try:
            importlib.import_module(name)
        except ImportError:
            report.na(f"{name}: absent ({why}) — {fallback}")
        else:
            report.ok(f"{name} is importable (unusual on macOS, but harmless)")


def check_dart(report):
    print("\nDART import")
    try:
        from sam3.device import describe_device, get_device
    except ImportError as exc:
        report.fail(f"Could not import sam3.device: {exc}\n        Run: pip install -e .")
        return None

    device = get_device()
    report.ok(f"sam3.device resolves to: {describe_device(device)}")

    if device == "cpu":
        report.warn(
            "DART will run on the CPU. Inference will be very slow (minutes per "
            "frame at 1008px). Resolve the accelerator issues above to use a GPU."
        )

    try:
        importlib.import_module("sam3.model_builder")
    except ImportError as exc:
        report.fail(
            f"Could not import sam3.model_builder: {exc}\n"
            f"        This is the import that historically failed on macOS via "
            f"Triton; if the error names triton, the fallback is not being taken."
        )
    else:
        report.ok("sam3.model_builder imports cleanly (no Triton/TensorRT required)")

    return device


def run_smoke_test(report, torch, device):
    print("\nSmoke test")
    if torch is None or device is None:
        report.warn("Skipped — torch or DART did not import.")
        return

    from sam3.device import autocast, synchronize

    try:
        a = torch.randn(512, 512, device=device)
        b = torch.randn(512, 512, device=device)
        with autocast(device):
            c = a @ b
        synchronize(device)
        # Compare against a CPU reference to catch a backend that silently
        # returns garbage rather than raising.
        expected = a.cpu().float() @ b.cpu().float()
        max_err = (c.cpu().float() - expected).abs().max().item()
        scale = expected.abs().max().item()
        if max_err > max(1e-2 * scale, 1.0):
            report.fail(
                f"512x512 matmul on {device} disagrees with the CPU result "
                f"(max abs error {max_err:.3f}). The backend is not trustworthy."
            )
        else:
            report.ok(
                f"512x512 autocast matmul on {device} matches CPU "
                f"(max abs error {max_err:.4f})"
            )
    except Exception as exc:
        report.fail(f"Matmul on {device} raised: {type(exc).__name__}: {exc}")


def main():
    parser = argparse.ArgumentParser(
        description="Check that this machine can run DART (macOS-focused)."
    )
    parser.add_argument(
        "--run-smoke-test",
        action="store_true",
        help="Also run a small matmul on the selected device and verify the result.",
    )
    args = parser.parse_args()

    print("=" * 62)
    print("DART environment check")
    print("=" * 62)

    report = Report()
    on_apple_silicon = check_platform(report)
    torch = check_torch(report, on_apple_silicon)
    check_core_imports(report)
    check_unavailable_by_design(report)
    device = check_dart(report)

    if args.run_smoke_test:
        run_smoke_test(report, torch, device)

    print("\n" + "=" * 62)
    if report.failed:
        print("Result: NOT READY — fix the [FAIL] items above.")
        return 1
    if report.warned:
        print("Result: usable, with warnings above.")
    else:
        print("Result: ready.")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
