"""
ResidualEditor: Base class for continuous code-space residual injection methods.

This module provides the base class for all editing methods that operate in
continuous VAE code space using gated residual injection, rather than discrete
token reassembly. The ResidualEditor extends InfinityEditor with shared
infrastructure for computing spatial gates and applying residuals.

The core formulation shared by all subclasses:
    C_edit = C_src + G ⊙ (C_tgt - C_src)

where:
    G = spatial gate in [0, 1], computed from probability divergence
    C_src = continuous codes from source distribution
    C_tgt = continuous codes from target distribution
"""

from AREdit.infinity_editor import InfinityEditor


class ResidualEditor(InfinityEditor):
    """Base class for continuous code-space residual injection editors.

    Extends InfinityEditor with common infrastructure for residual-based editing.
    All residual methods share the principle of computing edits as soft-gated
    residuals in continuous code space, avoiding discrete token quantization.

    Subclasses:
        - DCRE: Dual-Codebook Residual Editing
        - ECB: Expected Code Blending
        - GBG: Gaussian-Blurred Gate Fusion
        - FDRI: Frequency-Domain Residual Injection
        - SFDE: Scale-Frequency Disentangled Editing
    """

    pass
