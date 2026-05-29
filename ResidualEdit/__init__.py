"""ResidualEdit: continuous code-space residual editing for the Infinity VAR model.

This package implements BitResEdit, a training-free image-editing method that
operates in continuous VAE code space rather than discrete token space:

    C_edit = C_src + G ⊙ (C_tgt - C_src)

where ``G`` is a soft spatial gate (the GT edit mask composite) and
``C_src`` / ``C_tgt`` are continuous codes from the source and target
distributions respectively.

Public API:
- ``ResidualEditor``: base class providing prompt-conditioning + caching.
- ``BitResEdit``: the self-contained, mask-only method that combines the
  per-bit AR-CFG guidance with a per-scale gated source-anchored residual
  and a GT-mask composite.
"""

from .bitresedit import BitResEdit
from .residual_editor import ResidualEditor

__all__ = [
    "ResidualEditor",
    "BitResEdit",
]
__version__ = "0.1.0"
