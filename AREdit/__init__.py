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
from .utils import load_image, save_image, compute_tv_distance

__all__ = ["AREdit", "load_image", "save_image", "compute_tv_distance"]
__version__ = "0.1.0"
