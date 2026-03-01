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

# Backward-compatible re-exports: these classes moved to ResidualEdit/
from ResidualEdit.dcre import DCRE  # noqa: F401
from ResidualEdit.ecb import ECB  # noqa: F401
from ResidualEdit.fdri import FDRI  # noqa: F401
from ResidualEdit.gbg import GBG  # noqa: F401
from ResidualEdit.sfde import SFDE  # noqa: F401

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
    "ECB",
    "FDRI",
    "GBG",
    "SFDE",
    "load_image",
    "save_image",
    "compute_tv_distance",
]
__version__ = "0.1.0"
