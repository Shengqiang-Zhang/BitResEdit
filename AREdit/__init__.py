"""AREdit: training-free text-guided image editing with the Infinity VAR model.

Based on the paper: https://arxiv.org/abs/2503.23897

This package provides the AREdit editing method and the shared
``InfinityEditor`` base class used by both AREdit and BitResEdit. The
method is training-free and relies on three components:
1. caching the source-image probability distributions,
2. adaptive fine-grained masking to localize the edit region, and
3. token re-assembly to combine cached and newly generated tokens.
"""

from .aredit import AREdit
from .infinity_editor import CacheEntry, EditCache, InfinityEditor
from .utils import compute_tv_distance, load_image, save_image

__all__ = [
    "InfinityEditor",
    "AREdit",
    "CacheEntry",
    "EditCache",
    "load_image",
    "save_image",
    "compute_tv_distance",
]
__version__ = "0.1.0"
