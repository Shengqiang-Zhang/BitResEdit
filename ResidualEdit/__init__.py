"""
ResidualEdit: Continuous Code-Space Residual Injection for Image Editing

This package implements a family of training-free image editing methods that
operate in continuous VAE code space rather than discrete token space.
All methods in this family share a common formulation:

    C_edit = C_src + G ⊙ (C_tgt - C_src)

where G is a soft spatial gate and C_src, C_tgt are continuous codes from the
source and target distributions respectively.

Methods:
- DCRE: Dual-Codebook Residual Editing (base residual method)
- DCREScope: DCRE with SCOPE source-conditioned gating
- ECB: Expected Code Blending (probability-weighted expected codes)
- GBG: Gaussian-Blurred Gate Fusion (DCRE with spatial smoothing)
- FDRI: Frequency-Domain Residual Injection (frequency-band-aware editing)
- SFDE: Scale-Frequency Disentangled Editing (scale-frequency-aware strategies)
- BitResEdit: self-contained, mask-only BitEdit + ResEdit method
  (X0 + X1 + X3 source-negative AR-CFG + per-scale gated source-anchored
  residual + GT-mask gate; the canonical full-method row of the BitResEdit
  ablation table, formerly v1_x1_x0_x3_forward).
"""

from .bitresedit import BitResEdit
from .dcre import DCRE
from .dcre_scope import DCREScope
from .ecb import ECB
from .fdri import FDRI
from .gbg import GBG
from .residual_editor import ResidualEditor
from .sfde import SFDE

__all__ = [
    "ResidualEditor",
    "BitResEdit",
    "DCRE",
    "DCREScope",
    "ECB",
    "FDRI",
    "GBG",
    "SFDE",
]
__version__ = "0.1.0"
