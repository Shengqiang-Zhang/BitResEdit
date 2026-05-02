"""GeoCFG-Cluster helpers: source-negative AR-CFG + MBT-Cluster transport.

This module implements the two components of the "GeoCFG-Cluster" idea:
    - **Component A (AR-CFG)**: classifier-free guidance whose negative
      direction is the source prompt, with calibration-safe controls
      (η-clamp, neutral source prefix, non-shared-token mask, cross-scale
      anneal).
    - **Component B (MBT-Cluster)**: cube-graph boundary transport that
      replaces the soft Euclidean blend with a deterministic per-bit
      flip schedule shared across spatial blocks, with optional
      antithetic pairing and a high-density-path restriction.

Functions here are intentionally pure (no DCRE state) so they can be unit-
tested in isolation and reused by other residual editors.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


# ----- Component A: source-negative AR-CFG ------------------------------------


# Names of the cross-scale annealing schedules accepted by ``compute_arcfg_eta``.
_VALID_ANNEAL_SCHEDULES = ("none", "linear_decay", "cosine_decay")


def compute_arcfg_eta(
    eta_0: float,
    scale_idx: int,
    num_scales: int,
    schedule: str = "linear_decay",
) -> float:
    """Return the per-scale negative-source coefficient η_k.

    The plan recommends ``linear_decay`` so the negative-source pressure
    is full at coarse scales (where W4 contamination is largest) and
    tapers to vanilla AR at fine scales. We use the boundary-correct
    convention ``progress = scale_idx / (num_scales - 1)`` so that the
    last scale receives ``η = 0`` exactly, instead of the literal
    ``1 − k/K`` formula in the plan which would leave a residual
    ``η_0 / K`` at the last scale.
    """
    if schedule not in _VALID_ANNEAL_SCHEDULES:
        raise ValueError(
            f"Unknown anneal schedule {schedule!r}. "
            f"Expected one of {_VALID_ANNEAL_SCHEDULES}."
        )
    if eta_0 < 0:
        raise ValueError(f"eta_0 must be non-negative, got {eta_0}")
    if eta_0 == 0.0:
        return 0.0
    if num_scales <= 1:
        return float(eta_0)
    if schedule == "none":
        return float(eta_0)
    progress = scale_idx / (num_scales - 1)
    progress = max(0.0, min(1.0, progress))
    if schedule == "linear_decay":
        factor = 1.0 - progress
    else:  # cosine_decay
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(eta_0) * float(factor)


def apply_arcfg_logits(
    *,
    logits_gen: torch.Tensor,
    tgt_logits: torch.Tensor,
    neg_logits: torch.Tensor,
    src_logits: torch.Tensor,
    eta_k: float,
    clamp_threshold: float,
    position_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute source-negative AR-CFG logits with η-clamp + position mask.

    Numerics: the delta computation and L∞ clamp run in float32 even
    when callers pass bfloat16 logits, so the clamp threshold (often
    sub-unit) is not lost to bf16 mantissa truncation. The result is
    cast back to the input dtype before returning.

    Args:
        logits_gen: Existing CFG-merged logits ``ℓ_∅ + s·(ℓ_T − ℓ_∅)`` at
            shape ``[B, L*D, 2]`` (raw, pre-temperature).
        tgt_logits: Target-prompt-conditional logits ``ℓ_T`` at the same
            shape.
        neg_logits: Null/negative-prompt logits ``ℓ_∅`` at the same shape.
        src_logits: Source-prompt logits ``ℓ_S`` (typically the Pass-1
            cached logits, computed against the clean source prefix).
        eta_k: Negative-source coefficient at the current scale.
        clamp_threshold: L∞ bound on ``ℓ_guided − ℓ_T``. Set ≤ 0 to
            disable clamping.
        position_mask: Optional ``[B, L*D, 1]`` (broadcastable) float
            tensor in [0, 1] selecting where to apply the negative term.
            ``None`` means apply everywhere.

    Returns:
        Guided logits with the same shape and dtype as ``logits_gen``.
    """
    if not (eta_k > 0):
        return logits_gen
    original_dtype = logits_gen.dtype
    logits_gen_f = logits_gen.float()
    tgt_logits_f = tgt_logits.float()
    neg_logits_f = neg_logits.float()
    src_logits_f = src_logits.float()
    arcfg_logits = logits_gen_f - float(eta_k) * (src_logits_f - neg_logits_f)
    if clamp_threshold > 0:
        delta_from_tgt = (arcfg_logits - tgt_logits_f).clamp(
            min=-float(clamp_threshold), max=float(clamp_threshold)
        )
        arcfg_logits = tgt_logits_f + delta_from_tgt
    if position_mask is not None:
        # ``torch.where`` keeps unmodified positions exactly equal to
        # ``logits_gen_f`` even if the AR-CFG arithmetic accidentally
        # produced a non-finite value somewhere; the arithmetic blend
        # ``mask * arcfg + (1 - mask) * logits_gen`` would propagate
        # ``0 * NaN = NaN`` instead.
        mask_bool = position_mask.float() > 0
        # Broadcast the [B, L*D, 1] mask to [B, L*D, 2] for ``where``.
        mask_bool = mask_bool.expand_as(arcfg_logits)
        arcfg_logits = torch.where(mask_bool, arcfg_logits, logits_gen_f)
    return arcfg_logits.to(original_dtype)


def build_arcfg_position_mask(
    gate_native: torch.Tensor,
    bit_dim: int,
    threshold: float = 0.0,
) -> torch.Tensor:
    """Convert a native-scale spatial gate into a per-bit logit mask.

    The mask is binary (1 inside the edit region, 0 outside) and is
    broadcastable to ``[B, L*D, 2]`` logit tensors used by the AR head.
    """
    if gate_native.dim() != 4 or gate_native.shape[1] != 1:
        raise ValueError(
            f"gate_native must have shape [B, 1, h, w], got {tuple(gate_native.shape)}"
        )
    if bit_dim <= 0:
        raise ValueError(f"bit_dim must be positive, got {bit_dim}")
    batch_size, _, scale_h, scale_w = gate_native.shape
    spatial = scale_h * scale_w
    flat = gate_native.reshape(batch_size, spatial)
    active = (flat > threshold).to(gate_native.dtype)
    bit_mask = active.unsqueeze(-1).expand(batch_size, spatial, bit_dim)
    return bit_mask.reshape(batch_size, spatial * bit_dim, 1)


# ----- Component B: MBT-Cluster cube-graph transport --------------------------


def _bit_density_table(
    density_table_path: Optional[str],
) -> Optional[torch.Tensor]:
    """Load the per-bit codeword density table from disk if provided."""
    if not density_table_path:
        return None
    table_path = Path(density_table_path)
    if not table_path.exists():
        raise FileNotFoundError(
            f"MBT density table not found at {density_table_path!r}"
        )
    table = torch.load(table_path, map_location="cpu")
    if isinstance(table, dict) and "density" in table:
        table = table["density"]
    if not isinstance(table, torch.Tensor):
        raise TypeError(
            f"Expected a torch.Tensor density table or dict, got {type(table)!r}"
        )
    return table.float()


def sample_block_taus(
    *,
    batch_size: int,
    bit_dim: int,
    scale_h: int,
    scale_w: int,
    block_size: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: Optional[torch.Generator] = None,
    antithetic: bool = False,
) -> torch.Tensor:
    """Sample per-bit flip-time τ shared across ``block_size`` blocks.

    The output shape is ``[B, scale_h, scale_w, bit_dim]`` and each
    ``block_size × block_size`` neighbourhood shares the same per-bit
    schedule. Adjacent positions inheriting the same flip-time
    eliminates the salt-and-pepper boundary aliasing that breaks AR
    conditioning at the next scale.

    Sampling boundary semantics: τ ∈ (0, 1] (strictly positive) so that a
    position with gate exactly 0 never flips when paired with the
    strict ``gate > tau`` comparison in :func:`mbt_combine_bits`.

    Block-size truncation: when ``scale_h`` or ``scale_w`` is not a
    multiple of ``block_size`` (e.g. ``scale_h=5, block_size=4``) the
    last block-row / block-column carries the τ of the next block.
    The "shared τ" guarantee therefore strictly holds only inside
    complete ``block_size × block_size`` tiles.

    When ``antithetic`` is True the schedule is complemented (``1 − τ``)
    on every other AR-native row, providing DMT-style variance
    reduction for the per-bit flip schedule. The pairing is along the
    height axis (rows ``h % 2 == 1``) so that paired positions sit on
    the same vertical column within a block.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    blocks_h = max(1, (scale_h + block_size - 1) // block_size)
    blocks_w = max(1, (scale_w + block_size - 1) // block_size)
    block_taus = torch.empty(
        batch_size,
        blocks_h,
        blocks_w,
        bit_dim,
        device=device,
        dtype=torch.float32,
    )
    # Sample τ strictly inside ``(0, 1)`` so the strict ``gate > tau``
    # comparison gives the correct degenerate-case behavior: gate=0
    # never flips (any τ > 0) and gate=1 always flips (any τ < 1).
    # Without this clamp ``uniform_(0, 1)`` may emit exactly 0.0 or
    # exactly 1.0 due to IEEE 754 rounding, breaking the limits.
    if generator is not None:
        block_taus.uniform_(0.0, 1.0, generator=generator)
    else:
        block_taus.uniform_(0.0, 1.0)
    f32_eps = torch.finfo(torch.float32).eps
    block_taus = block_taus.clamp(min=f32_eps, max=1.0 - f32_eps)
    taus = block_taus.repeat_interleave(block_size, dim=1).repeat_interleave(block_size, dim=2)
    taus = taus[:, :scale_h, :scale_w, :]
    if antithetic and block_size >= 2:
        # Antithetic pairing along the height axis: rows with h % 2 == 1
        # use 1 − τ so each (h, h+1) pair samples the antithetic point
        # in the cube-graph geodesic.
        antithetic_mask = torch.zeros(
            1, scale_h, scale_w, 1, device=device, dtype=torch.bool
        )
        antithetic_mask[:, 1::2, :, :] = True
        taus = torch.where(antithetic_mask, 1.0 - taus, taus)
    return taus.to(dtype=dtype)


def restrict_taus_high_density(
    taus: torch.Tensor,
    density_table: Optional[torch.Tensor],
    top_frac: float,
) -> torch.Tensor:
    """Restrict per-bit flip times to high-density LFQ codewords.

    Given a 1-D per-bit empirical density table (length ``bit_dim``),
    bits whose marginal density is at-or-below the ``1 - top_frac``
    quantile have their flip time pushed to 1.0 so they never flip
    during boundary transport.

    **v1 simplification**: the plan describes a *joint* codebook
    density restriction over the LFQ codeword space, but the joint
    table is exponentially large (``2 ** bit_dim`` codewords). This
    function uses the *per-bit marginal* density instead, which is
    sound when the LFQ bits are approximately independent but is an
    approximation otherwise. Pass ``top_frac == 1.0`` (the default) to
    disable the restriction entirely.
    """
    if density_table is None:
        return taus
    if not (0.0 < top_frac <= 1.0):
        raise ValueError(f"top_frac must be in (0, 1], got {top_frac}")
    if top_frac >= 1.0:
        return taus
    if density_table.dim() != 1:
        raise ValueError(
            f"density_table must be 1-D over bit_dim, got shape {tuple(density_table.shape)}"
        )
    bit_dim = taus.shape[-1]
    if density_table.shape[0] != bit_dim:
        raise ValueError(
            f"density_table size {density_table.shape[0]} does not match bit_dim {bit_dim}"
        )
    # ``<=`` (not strict) so that ties at the quantile boundary are
    # restricted on the low-density side; matches the colloquial
    # "bottom (1 - top_frac) fraction" language.
    threshold = torch.quantile(density_table.float(), q=1.0 - top_frac)
    inactive = density_table <= threshold
    inactive = inactive.view(*([1] * (taus.dim() - 1)), bit_dim).to(taus.device)
    return torch.where(inactive, torch.ones_like(taus), taus)


def mbt_combine_bits(
    *,
    src_bits: torch.Tensor,
    tgt_bits: torch.Tensor,
    gate_native: torch.Tensor,
    taus: torch.Tensor,
    boundary_eps: float = 0.0,
) -> torch.Tensor:
    """Combine source/target bits via per-bit flip schedule.

    For each spatial position ``p`` and bit ``b`` where the source and
    target bits differ, the combined bit equals ``tgt_bits[p, b]`` when
    ``gate_native[p] > taus[p, b]`` and ``src_bits[p, b]`` otherwise.
    Bits where source and target already agree are kept unchanged.

    Args:
        src_bits: Source bit indices in ``{0, 1}`` at shape
            ``[B, h, w, D]`` with integer dtype (long / int).
        tgt_bits: Target bit indices in ``{0, 1}`` at the same shape and
            dtype.
        gate_native: Native-scale gate at shape ``[B, 1, h, w]`` with
            values in ``[0, 1]``.
        taus: Per-bit flip times at shape ``[B, h, w, D]``.
        boundary_eps: Width of the strict-source / strict-target
            envelope. Must be in ``[0, 0.5)``. Inside ``[0, eps]`` the
            source bit wins; inside ``[1 - eps, 1]`` the target bit
            wins; otherwise the per-bit flip schedule decides. The
            target-band takes precedence over the source-band when both
            apply (impossible when ``eps < 0.5``, but handled
            defensively for robustness).

    Returns:
        Combined bits at shape ``[B, h, w, D]`` (same dtype as
        ``src_bits``).
    """
    if src_bits.shape != tgt_bits.shape:
        raise ValueError(
            f"src_bits and tgt_bits must have the same shape, "
            f"got {tuple(src_bits.shape)} vs {tuple(tgt_bits.shape)}"
        )
    if gate_native.shape[0] != src_bits.shape[0]:
        raise ValueError("gate_native and bit batch sizes must match")
    if gate_native.shape[-2:] != src_bits.shape[1:3]:
        raise ValueError(
            f"gate spatial dims {tuple(gate_native.shape[-2:])} must match "
            f"bit spatial dims {tuple(src_bits.shape[1:3])}"
        )
    if taus.shape != src_bits.shape:
        raise ValueError(
            f"taus shape {tuple(taus.shape)} must match bit shape "
            f"{tuple(src_bits.shape)}"
        )
    eps = float(boundary_eps)
    if not 0.0 <= eps < 0.5:
        raise ValueError(f"boundary_eps must be in [0, 0.5), got {eps}")
    gate_per_position = gate_native.squeeze(1).unsqueeze(-1).to(taus.dtype)  # [B, h, w, 1]
    # Strict ``>`` comparison ensures gate=0 cannot flip any bit
    # regardless of the τ values, even when τ lands on the lower
    # bound. Combined with τ ∈ (0, 1] from ``sample_block_taus`` this
    # makes the gate=0 → src and gate=1 → tgt limits exact.
    flip_decision = gate_per_position > taus  # [B, h, w, D] bool
    if eps > 0:
        force_src = gate_per_position <= eps  # bool
        force_tgt = gate_per_position >= (1.0 - eps)  # bool
        # Apply force_src first then force_tgt so target precedence is
        # well-defined; the explicit ``where`` calls also avoid the
        # arithmetic-dtype pitfalls of ``(1 - force_src) * flip``.
        flip_decision = torch.where(force_src, torch.zeros_like(flip_decision), flip_decision)
        flip_decision = torch.where(force_tgt, torch.ones_like(flip_decision), flip_decision)
    differing = src_bits != tgt_bits  # bool
    decision = flip_decision & differing
    return torch.where(decision, tgt_bits, src_bits)


def load_density_table(density_table_path: Optional[str]) -> Optional[torch.Tensor]:
    """Public wrapper for the lazy bit-density-table loader."""
    return _bit_density_table(density_table_path)


__all__ = [
    "compute_arcfg_eta",
    "apply_arcfg_logits",
    "build_arcfg_position_mask",
    "sample_block_taus",
    "restrict_taus_high_density",
    "mbt_combine_bits",
    "load_density_table",
]
