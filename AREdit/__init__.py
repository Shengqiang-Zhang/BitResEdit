"""
AREdit: Training-Free Text-Guided Image Editing with Visual Autoregressive Model

Based on the paper: https://arxiv.org/abs/2503.23897

This module implements the AREdit method for text-guided image editing using
the Infinity Visual Autoregressive model. The method is training-free and
uses three key components:
1. Caching mechanism for source image probability distributions
2. Adaptive fine-grained masking for identifying edit regions
3. Token re-assembling for combining cached and new tokens
"""

from .aredit import AREdit
from .cam_edit import CAMEdit
from .csas import CSAS
from .infinity_editor import CacheEntry, EditCache, InfinityEditor
from .isrr import ISRR
from .pmc_mpt import PMC_MPT
from .utils import compute_tv_distance, load_image, save_image

__all__ = [
    "InfinityEditor",
    "AREdit",
    "CAMEdit",
    "CSAS",
    "ISRR",
    "PMC_MPT",
    "CacheEntry",
    "EditCache",
    # Backward-compatible re-exports (canonical home: ResidualEdit)
    "DCRE",
    "DCREScope",
    "ECB",
    "FDRI",
    "GBG",
    "SFDE",
    "load_image",
    "save_image",
    "compute_tv_distance",
]
__version__ = "0.1.0"

# ---------------------------------------------------------------------------
# Backward-compatible lazy re-exports for classes that moved to ResidualEdit.
#
# These are deferred so that importing AREdit does NOT eagerly pull in
# ResidualEdit, which would create a circular import:
#   AREdit/__init__ → ResidualEdit.dcre → ResidualEdit.residual_editor
#     → AREdit.infinity_editor → AREdit/__init__  (boom)
# ---------------------------------------------------------------------------
_RESIDUAL_EDIT_NAMES = {
    "DCRE": ("ResidualEdit.dcre", "DCRE"),
    "DCREScope": ("ResidualEdit.dcre_scope", "DCREScope"),
    "ECB": ("ResidualEdit.ecb", "ECB"),
    "FDRI": ("ResidualEdit.fdri", "FDRI"),
    "GBG": ("ResidualEdit.gbg", "GBG"),
    "SFDE": ("ResidualEdit.sfde", "SFDE"),
}


def __getattr__(name: str):
    if name in _RESIDUAL_EDIT_NAMES:
        import importlib

        module_path, attr = _RESIDUAL_EDIT_NAMES[name]
        mod = importlib.import_module(module_path)
        value = getattr(mod, attr)
        # Cache in this module's namespace so __getattr__ isn't called again
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
