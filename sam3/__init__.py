# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

import os

# The Metal backend still lacks kernels for a handful of ops. Without this,
# hitting one is a hard crash; with it, the op falls back to the CPU and the
# model keeps running. PyTorch reads this when its MPS fallback is registered,
# so it has to be set before torch is imported — hence before the lazy
# `build_sam3_image_model` import below, and before any submodule pulls in
# torch. Setting it in the shell is still the most reliable route if you
# `import torch` yourself first.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

__version__ = "0.1.0"

__all__ = ["build_sam3_image_model"]


def __getattr__(name):
    """Import the model builder lazily.

    `sam3.model_builder` pulls in torch, transformers, timm and the whole model
    tree. Importing it eagerly here would mean `from sam3.device import
    get_device` — used by the environment check and by every module in the
    package — could not run until all of that was installed and importable.
    """
    if name == "build_sam3_image_model":
        from .model_builder import build_sam3_image_model

        return build_sam3_image_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
