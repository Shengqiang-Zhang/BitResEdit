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
from .dcre import DCRE
from .ecb import ECB
from .fdri import FDRI
from .gbg import GBG
from .isrr import ISRR
from .pmc_mpt import PMC_MPT
from .sfde import SFDE
from .utils import compute_tv_distance, load_image, save_image

__all__ = [
    "AREdit",
    "CAMEdit",
    "SFDE",
    "CSAS",
    "DCRE",
    "ECB",
    "FDRI",
    "GBG",
    "ISRR",
    "PMC_MPT",
    "load_image",
    "save_image",
    "compute_tv_distance",
]
__version__ = "0.1.0"
