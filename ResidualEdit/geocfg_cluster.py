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

It also implements the **GeoCFG-A2** redesign of Component A
(``ep_ctarcfg``): a phrase-contrast Bernoulli AR-CFG with locked anchors
and a closed-form per-bit Bernoulli-KL trust region. All ep_ctarcfg
helpers are *per-scale* (operate on tensors shaped ``[B, P_k, D]``) — the
caller invokes them once per Pass-2 scale so the variable position
count ``P_k`` stays correct.

Functions here are intentionally pure (no DCRE state) so they can be unit-
tested in isolation and reused by other residual editors.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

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


def compute_arcfg_v1_diagnostics(
    *,
    pre_arcfg_logits_gen: torch.Tensor,
    post_arcfg_logits_gen: torch.Tensor,
    src_logits: torch.Tensor,
    neg_logits: torch.Tensor,
    eta_k: float,
    tau: float,
    position_mask: Optional[torch.Tensor] = None,
) -> dict:
    """Compute §11.11 distribution diagnostics on the v1 source-negative
    AR-CFG path. Mirrors ``apply_ep_ctarcfg``'s diag schema so the same
    runner aggregator and report builder can consume both.

    The v1 path operates on PRE-τ two-class logits; the §11.11 diag fields
    are defined on POST-τ log-odds. We compute both:

        * ``d_T_cfg_v1 = (pre_arcfg[..., 1] − pre_arcfg[..., 0]) / τ``
        * ``d_g_v1     = (post_arcfg[..., 1] − post_arcfg[..., 0]) / τ``
        * ``d_neg_raw_v1 = (src[..., 1] − src[..., 0]) − (neg[..., 1] − neg[..., 0])``

    The PRE-τ ``d_neg_raw_v1`` matches ``apply_ep_ctarcfg``'s
    ``d_neg_raw`` convention (also pre-τ in the ratio formula).

    ``argmax_flip_rate``, ``mean_per_bit_kl``, ``mean_prob_shift`` follow
    the ep_ctarcfg definitions but are evaluated against the v1 pre-arcfg
    log-odds rather than the ep_ctarcfg post-τ ``d_T_cfg``. v1 has no
    trust-region projector, so ``mean_alpha`` and ``frac_kl_clipped`` are
    set to placeholder values (``1.0`` and ``0.0`` respectively) for
    schema parity.

    Args:
        pre_arcfg_logits_gen: 2-class logits before AR-CFG, shape
            ``[B, L*D, 2]`` (the PRE-τ CFG-merged target).
        post_arcfg_logits_gen: 2-class logits after AR-CFG, same shape.
        src_logits: Source-prompt 2-class logits (same shape).
        neg_logits: Null/negative-prompt 2-class logits (same shape).
        eta_k: Negative-source coefficient at the current scale.
        tau: Sampling temperature applied AFTER apply_arcfg_logits.
        position_mask: Optional ``[B, L*D, 1]`` (broadcastable) mask used
            during AR-CFG; when supplied, the diagnostics are restricted
            to active positions so the v1 vs ep_ctarcfg comparison is on
            the same bit population.

    Returns:
        A dict with the same §11.11 fields ``apply_ep_ctarcfg.diag``
        produces, suitable for the per-scale aggregator.
    """
    if tau <= 0:
        raise ValueError(f"tau must be positive, got {tau}")
    pre_f = pre_arcfg_logits_gen.detach().float()
    post_f = post_arcfg_logits_gen.detach().float()
    src_f = src_logits.detach().float()
    neg_f = neg_logits.detach().float()
    d_T_cfg = (pre_f[..., 1] - pre_f[..., 0]) / float(tau)
    d_g = (post_f[..., 1] - post_f[..., 0]) / float(tau)
    d_S = src_f[..., 1] - src_f[..., 0]
    d_neg_logits = neg_f[..., 1] - neg_f[..., 0]
    d_neg_raw = d_S - d_neg_logits
    if position_mask is not None:
        # Broadcast the [B, L*D, 1] mask to [B, L*D]; the > 0 check makes
        # the comparison numerically identical to apply_arcfg_logits's
        # active-position selection.
        mask_2d = (position_mask.detach().float().squeeze(-1) > 0)
        if mask_2d.any():
            d_T_cfg = d_T_cfg[mask_2d]
            d_g = d_g[mask_2d]
            d_neg_raw = d_neg_raw[mask_2d]
        else:
            # No active positions ⇒ diagnostics are degenerate; return
            # zeros so the aggregator does not divide by zero.
            zero = float(0.0)
            return {
                "argmax_flip_rate": zero,
                "mean_per_bit_kl": zero,
                "mean_prob_shift": zero,
                "mean_eta_kpb": float(eta_k),
                "use_phrase_contrast": False,
                "neg_direction_mode": "v1_source_negative",
                "mean_abs_d_neg_raw": zero,
                "arcfg_neg_direction": "v1",
                "arcfg_sign_inject_magnitude": 0.0,
                "mean_alpha": 1.0,
                "frac_kl_clipped": 0.0,
                "frac_at_unit_alpha": 1.0,
                "mean_abs_d_T_cfg": zero,
                "median_abs_d_T_cfg": zero,
                "p25_abs_d_T_cfg": zero,
                "p75_abs_d_T_cfg": zero,
                "median_abs_d_neg_raw": zero,
                "p25_abs_d_neg_raw": zero,
                "p75_abs_d_neg_raw": zero,
                "frac_d_T_cfg_gt_5": zero,
                "ratio_k": zero,
                "n_bits_active": 0,
            }
    abs_d_T_cfg_flat = d_T_cfg.reshape(-1).abs()
    # ratio_k is computed against the post-τ |d_neg_raw / τ| so the index
    # stays τ-invariant: under τ → cτ, both d_T_cfg and (d_neg_raw / τ)
    # scale by 1/c, leaving the ratio unchanged. Divide ahead of the
    # quartile call so all post-τ magnitudes share the same scale.
    abs_d_neg_raw_flat = (d_neg_raw / float(tau)).reshape(-1).abs()
    n_bits_active_local = int(abs_d_T_cfg_flat.numel())
    if n_bits_active_local == 0:
        # Empty bit population — return zero scalars consistent with the
        # ep_ctarcfg path's early-return on n_bits_active == 0 (plan
        # §11.11 reviewer note).
        zero = float(0.0)
        return {
            "argmax_flip_rate": zero,
            "mean_per_bit_kl": zero,
            "mean_prob_shift": zero,
            "mean_eta_kpb": float(eta_k),
            "use_phrase_contrast": False,
            "neg_direction_mode": "v1_source_negative",
            "mean_abs_d_neg_raw": zero,
            "arcfg_neg_direction": "v1",
            "arcfg_sign_inject_magnitude": 0.0,
            "mean_alpha": 1.0,
            "frac_kl_clipped": 0.0,
            "frac_at_unit_alpha": 1.0,
            "mean_abs_d_T_cfg": zero,
            "median_abs_d_T_cfg": zero,
            "p25_abs_d_T_cfg": zero,
            "p75_abs_d_T_cfg": zero,
            "median_abs_d_neg_raw": zero,
            "p25_abs_d_neg_raw": zero,
            "p75_abs_d_neg_raw": zero,
            "frac_d_T_cfg_gt_5": zero,
            "ratio_k": zero,
            "n_bits_active": 0,
        }
    p_g = torch.sigmoid(d_g)
    p_T_cfg = torch.sigmoid(d_T_cfg)
    argmax_flip = float(((d_g > 0) != (d_T_cfg > 0)).float().mean().item())
    mean_kl = float(bernoulli_kl_logodds(d_g, d_T_cfg).mean().item())
    mean_prob_shift = float((p_g - p_T_cfg).abs().mean().item())
    # mean_abs_d_neg_raw is the pre-τ mean (matches §11.9 schema for
    # backward compatibility). The post-τ |d_neg_raw / τ| is exposed
    # through median_abs_d_neg_raw / quartiles below.
    mean_abs_d_neg_raw = float(d_neg_raw.abs().mean().item())
    quartile_q = torch.tensor(
        [0.25, 0.5, 0.75],
        device=abs_d_T_cfg_flat.device,
        dtype=abs_d_T_cfg_flat.dtype,
    )
    q_d_T_cfg = torch.quantile(abs_d_T_cfg_flat, quartile_q)
    q_d_neg_raw = torch.quantile(abs_d_neg_raw_flat, quartile_q)
    p25_abs_d_T_cfg = float(q_d_T_cfg[0].item())
    median_abs_d_T_cfg = float(q_d_T_cfg[1].item())
    p75_abs_d_T_cfg = float(q_d_T_cfg[2].item())
    p25_abs_d_neg_raw = float(q_d_neg_raw[0].item())
    median_abs_d_neg_raw = float(q_d_neg_raw[1].item())
    p75_abs_d_neg_raw = float(q_d_neg_raw[2].item())
    mean_abs_d_T_cfg = float(abs_d_T_cfg_flat.mean().item())
    frac_d_T_cfg_gt_5 = float(
        (abs_d_T_cfg_flat > _HARD_LOGIT_THRESHOLD).float().mean().item()
    )
    ratio_k = float(median_abs_d_neg_raw / max(median_abs_d_T_cfg, 1e-12))
    return {
        "argmax_flip_rate": argmax_flip,
        "mean_per_bit_kl": mean_kl,
        "mean_prob_shift": mean_prob_shift,
        "mean_eta_kpb": float(eta_k),
        "use_phrase_contrast": False,
        "neg_direction_mode": "v1_source_negative",
        "mean_abs_d_neg_raw": mean_abs_d_neg_raw,
        "arcfg_neg_direction": "v1",
        "arcfg_sign_inject_magnitude": 0.0,
        # TR-projector placeholders so the schema matches ep_ctarcfg.
        "mean_alpha": 1.0,
        "frac_kl_clipped": 0.0,
        "frac_at_unit_alpha": 1.0,
        # §11.11 distribution diagnostics.
        "mean_abs_d_T_cfg": mean_abs_d_T_cfg,
        "median_abs_d_T_cfg": median_abs_d_T_cfg,
        "p25_abs_d_T_cfg": p25_abs_d_T_cfg,
        "p75_abs_d_T_cfg": p75_abs_d_T_cfg,
        "median_abs_d_neg_raw": median_abs_d_neg_raw,
        "p25_abs_d_neg_raw": p25_abs_d_neg_raw,
        "p75_abs_d_neg_raw": p75_abs_d_neg_raw,
        "frac_d_T_cfg_gt_5": frac_d_T_cfg_gt_5,
        "ratio_k": ratio_k,
        "n_bits_active": int(abs_d_T_cfg_flat.numel()),
    }


def build_arcfg_position_mask(
    gate_native: torch.Tensor,
    bit_dim: int,
    threshold: float = 0.0,
) -> torch.Tensor:
    """Convert a spatial gate into a per-bit logit mask.

    The mask is binary (1 inside the edit region, 0 outside) and is
    broadcastable to ``[B, L*D, 2]`` logit tensors used by the AR head.

    The function is grid-agnostic: it just expands ``gate_native``'s
    ``H * W`` spatial slots across ``bit_dim`` and threshold-binarises.
    Callers under ``apply_spatial_patchify=0`` pass the model-token
    grid (``[B, 1, scale_h, scale_w]``) directly; callers under
    patchify=1 pass the vae-token grid (``[B, 1, 2*scale_h, 2*scale_w]``)
    via ``DCRE._arcfg_edit_region_at_logit_grid`` so the resulting
    ``[B, H*W*bit_dim, 1]`` mask aligns with the X3 reshape ``[B, P_k,
    bit_dim, 2]`` where ``P_k = vae_spatial``.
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


# ----- GeoCFG-A2 (ep_ctarcfg) per-scale helpers -------------------------------
#
# All helpers below operate per-scale on tensors of shape ``[B, P_k, D]``
# (batch / positions-at-scale-k / LFQ bit-width). The Pass-2 loop calls each
# helper once per scale with that scale's slice; we never stack across scales
# because ``P_k`` differs across scales (see plan §3.2). KL math is performed
# in fp32 even when the model logits are bf16.


# Operators recognised by the prompt-diff edit-phrase parser.
_VALID_OPERATORS = ("REPLACE", "ATTR", "ADD", "DELETE", "STYLE")
# Default per-operator multiplier on η_0 (overridable from config).
DEFAULT_OPERATOR_ETA_MULT: dict[str, float] = {
    "REPLACE": 1.0,
    "ATTR": 0.5,
    "ADD": 0.0,
    "DELETE": 1.0,
    "STYLE": 0.3,
}
# Anneal schedule names accepted by ``compute_positionwise_eta``.
_VALID_EP_ANNEAL_SCHEDULES = ("linear_decay", "linear_growth", "drift_proportional")
# Aggregation modes for the per-bit JS divergence → position-level scalar.
_VALID_DIV_AGGREGATES = ("mean", "max")


@dataclass(frozen=True)
class EditPhraseSpec:
    """Result of the prompt-diff edit-phrase parser.

    Attributes:
        p_s_phrase: Minimal source edit phrase ``P_S^Δ`` (text inside ``[]``
            on the source side; empty when the operator is ADD).
        p_t_phrase: Minimal target edit phrase ``P_T^Δ`` (empty for DELETE).
        operator: One of REPLACE / ATTR / ADD / DELETE / STYLE.
        parser_status: ``CLEAN`` when the parse succeeded, otherwise
            ``FALLBACK_FULL_PROMPT`` (caller must use the full source
            prompt as the negative direction in that case).
    """

    p_s_phrase: str
    p_t_phrase: str
    operator: str
    parser_status: str


def _extract_bracketed(text: str) -> List[str]:
    """Return the list of substrings inside ``[...]`` (no nesting)."""
    if not text:
        return []
    return [m.strip() for m in re.findall(r"\[([^\[\]]+)\]", text)]


def _strip_brackets(text: str) -> str:
    """Remove ``[`` and ``]`` characters from the prompt (text-encoder safe)."""
    return text.replace("[", "").replace("]", "") if text else ""


def parse_edit_phrases(
    p_src: Optional[str],
    p_tgt: Optional[str],
    blended_word: Optional[str] = None,
) -> EditPhraseSpec:
    """Parse the PIE-Bench bracketed edit annotation.

    The parser is purely a function of the prompt strings; it never reads
    ``editing_type_id``. Inputs ``p_src`` / ``p_tgt`` are the **bracket-
    preserving** prompt strings as they appear in the annotation file
    (the runner must NOT strip ``[`` / ``]`` before passing them here —
    see plan §4.6).

    Returns:
        ``EditPhraseSpec(p_s_phrase, p_t_phrase, operator, parser_status)``.
        On any failure the result has ``parser_status == "FALLBACK_FULL_PROMPT"``
        with empty phrase strings; callers must then use the full prompts
        as the negative direction (matching v2 behaviour).
    """
    # Guard against ``None`` only — empty strings are a legitimate input
    # (a pure DELETE example may have ``editing_prompt`` empty after
    # bracket stripping; the bracket-extraction step below correctly
    # routes it to the DELETE branch via "no brackets on target").
    if p_src is None or p_tgt is None:
        return EditPhraseSpec("", "", "REPLACE", "FALLBACK_FULL_PROMPT")
    src_phrases = _extract_bracketed(p_src)
    tgt_phrases = _extract_bracketed(p_tgt)
    has_src_bracket = len(src_phrases) > 0
    has_tgt_bracket = len(tgt_phrases) > 0
    # No brackets on either side ⇒ we cannot localise the edit; fall back.
    if not has_src_bracket and not has_tgt_bracket:
        return EditPhraseSpec("", "", "REPLACE", "FALLBACK_FULL_PROMPT")
    # ADD: source has no bracketed phrase but target does.
    if not has_src_bracket and has_tgt_bracket:
        joined_t = " ".join(tgt_phrases).strip()
        return EditPhraseSpec("", joined_t, "ADD", "CLEAN")
    # DELETE: source has bracketed phrase but target does not.
    if has_src_bracket and not has_tgt_bracket:
        joined_s = " ".join(src_phrases).strip()
        return EditPhraseSpec(joined_s, "", "DELETE", "CLEAN")
    # Both sides have brackets: classify REPLACE / ATTR / STYLE.
    src_phrase = " ".join(src_phrases).strip()
    tgt_phrase = " ".join(tgt_phrases).strip()
    operator = _classify_replace_attr_style(p_src, p_tgt, src_phrase, tgt_phrase)
    return EditPhraseSpec(src_phrase, tgt_phrase, operator, "CLEAN")


def _classify_replace_attr_style(
    p_src: str,
    p_tgt: str,
    src_phrase: str,
    tgt_phrase: str,
) -> str:
    """Classify a both-sides-bracketed edit as REPLACE / ATTR / STYLE.

    Heuristics (rule-based; no POS tagger required):
        * STYLE — the first bracket is at the start of the prompt and the
          tail (text outside all brackets) is identical between source and
          target. Captures patterns like ``"[a photo] of cat"`` →
          ``"[a painting] of cat"``.
        * ATTR — both phrases are multi-word and share their last token
          (e.g. ``"[red cat]"`` → ``"[blue cat]"``). The shared trailing
          token is interpreted as the noun head; the difference is the
          attribute.
        * REPLACE — anything else (default).
    """
    s_words = src_phrase.split()
    t_words = tgt_phrase.split()
    if not s_words or not t_words:
        return "REPLACE"
    src_tail = _strip_brackets(p_src).strip()
    tgt_tail = _strip_brackets(p_tgt).strip()
    src_starts_with_bracket = p_src.lstrip().startswith("[")
    tgt_starts_with_bracket = p_tgt.lstrip().startswith("[")
    # STYLE: bracket at sentence start AND non-bracketed remainder is shared.
    if src_starts_with_bracket and tgt_starts_with_bracket:
        # Compare what remains after stripping the FIRST bracketed run on
        # each side. When the suffix matches verbatim we are in the
        # "[X] of A" → "[Y] of A" pattern.
        src_suffix = re.sub(r"^\s*\[[^\[\]]+\]", "", p_src, count=1).strip()
        tgt_suffix = re.sub(r"^\s*\[[^\[\]]+\]", "", p_tgt, count=1).strip()
        src_suffix_clean = _strip_brackets(src_suffix)
        tgt_suffix_clean = _strip_brackets(tgt_suffix)
        if src_suffix_clean and src_suffix_clean == tgt_suffix_clean:
            return "STYLE"
    # ATTR: both phrases multi-word and share trailing token (the noun head).
    if len(s_words) >= 2 and len(t_words) >= 2 and s_words[-1] == t_words[-1]:
        return "ATTR"
    # REPLACE default.
    return "REPLACE"


def to_logodds(logits_2c: torch.Tensor) -> torch.Tensor:
    """Convert two-class logits ``[..., 2]`` to per-bit log-odds.

    The Infinity AR head emits per-bit Bernoulli logits with raw shape
    ``[..., 2]`` for ``(b=0, b=1)``. The per-bit log-odds is
    ``Δℓ = ℓ(b=1) − ℓ(b=0)``; this is gauge-invariant under additive
    constants on the raw logits and is the natural parameterisation for
    Bernoulli-KL guidance (see plan §3.2). Output dtype matches input.
    """
    if logits_2c.shape[-1] != 2:
        raise ValueError(
            f"Expected last dim 2 for two-class logits, got {tuple(logits_2c.shape)}"
        )
    return logits_2c[..., 1] - logits_2c[..., 0]


def logodds_to_two_class_logits(d: torch.Tensor) -> torch.Tensor:
    """Repack per-bit log-odds ``[B, P_k, D]`` into AR-head logits ``[B, P_k * D, 2]``.

    Uses the all-zero gauge for the ``b=0`` channel so the softmax along
    the last dim equals ``σ(d)`` for ``b=1``. This gives a Bernoulli draw
    matching the per-bit log-odds while preserving the existing
    top-k / nucleus filtering inside :func:`AREdit.utils.sample_from_logits`.
    """
    if d.dim() != 3:
        raise ValueError(f"Expected log-odds shape [B, P_k, D], got {tuple(d.shape)}")
    bsz, p_k, d_dim = d.shape
    zeros = torch.zeros_like(d)
    stacked = torch.stack([zeros, d], dim=-1)  # [B, P_k, D, 2]
    return stacked.reshape(bsz, p_k * d_dim, 2)


def bernoulli_kl_logodds(
    d_p: torch.Tensor,
    d_q: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-bit ``KL(Bern(σ(d_p)) ∥ Bern(σ(d_q)))`` from log-odds in fp32.

    Uses the closed form
    ``p · (log(p) − log(q)) + (1 − p) · (log(1 − p) − log(1 − q))``
    where ``p = σ(d_p)`` and ``q = σ(d_q)``. We compute log probabilities
    via ``F.logsigmoid`` (numerically stable) so the result is
    non-negative and finite even for log-odds with magnitude ≈ 30.
    Returns a tensor with the same broadcasted shape as the inputs.
    """
    d_p_f = d_p.float()
    d_q_f = d_q.float()
    log_p1 = F.logsigmoid(d_p_f)            # log σ(d_p)
    log_p0 = F.logsigmoid(-d_p_f)           # log (1 − σ(d_p))
    log_q1 = F.logsigmoid(d_q_f)
    log_q0 = F.logsigmoid(-d_q_f)
    p1 = log_p1.exp()
    p0 = log_p0.exp()
    kl = p1 * (log_p1 - log_q1) + p0 * (log_p0 - log_q0)
    # KL is non-negative analytically; clamp at zero to absorb numerical
    # drift (∼1e-8 from log/exp round-trip in fp32).
    return kl.clamp_min(0.0)


def bernoulli_kl_conflict_mask(
    d_T: torch.Tensor,
    d_S: torch.Tensor,
    kappa: float,
) -> torch.Tensor:
    """Boolean mask of position-bits where ``KL(Bern(p_T) ∥ Bern(p_S)) > κ``.

    Returns a ``torch.bool`` tensor with the same broadcasted shape as the
    inputs (typically ``[B, P_k, D]``). ``True`` marks the bits where
    source and target Bernoullis genuinely disagree above ``κ`` nats —
    these are the bits where AR-CFG has something to suppress at all.
    """
    if kappa < 0:
        raise ValueError(f"kappa must be non-negative, got {kappa}")
    kl = bernoulli_kl_logodds(d_T, d_S)
    return kl > float(kappa)


def _bernoulli_js_logodds(d_p: torch.Tensor, d_q: torch.Tensor) -> torch.Tensor:
    """Per-bit Jensen–Shannon divergence between two Bernoullis (fp32).

    JS is symmetric and bounded in ``[0, log 2]``. We compute it as the
    average of ``KL(p ∥ m)`` and ``KL(q ∥ m)`` where ``m = (p + q) / 2``;
    the m-side log probabilities use ``logaddexp`` for numerical stability.
    """
    d_p_f = d_p.float()
    d_q_f = d_q.float()
    log_p1 = F.logsigmoid(d_p_f)
    log_p0 = F.logsigmoid(-d_p_f)
    log_q1 = F.logsigmoid(d_q_f)
    log_q0 = F.logsigmoid(-d_q_f)
    # log m1 = log((p1 + q1) / 2) = logaddexp(log p1, log q1) − log 2
    log_two = math.log(2.0)
    log_m1 = torch.logaddexp(log_p1, log_q1) - log_two
    log_m0 = torch.logaddexp(log_p0, log_q0) - log_two
    p1 = log_p1.exp()
    p0 = log_p0.exp()
    q1 = log_q1.exp()
    q0 = log_q0.exp()
    kl_pm = p1 * (log_p1 - log_m1) + p0 * (log_p0 - log_m0)
    kl_qm = q1 * (log_q1 - log_m1) + q0 * (log_q0 - log_m0)
    js = 0.5 * (kl_pm + kl_qm)
    return js.clamp_min(0.0)


def build_spatial_gate(
    edit_gate: torch.Tensor,
    d_T: torch.Tensor,
    d_S: torch.Tensor,
    *,
    alpha_attn: Optional[torch.Tensor] = None,
    kappa_div: float = 0.05,
    aggregate: str = "mean",
) -> torch.Tensor:
    """Per-scale spatial gate ``g_kp ∈ [0, 1]`` over ``[B, P_k]``.

    Combines (i) the existing edit-region gate, (ii) a per-bit JS
    divergence between target and source Bernoullis aggregated to
    position level, and (iii) optional cross-attention strength to the
    changed prompt tokens (``alpha_attn``).

    Args:
        edit_gate: ``[B, P_k]`` float tensor in ``[0, 1]`` from the
            existing DCRE edit-region indicator (``arcfg_edit_region_native``
            flattened over spatial dims).
        d_T: ``[B, P_k, D]`` per-bit target log-odds.
        d_S: ``[B, P_k, D]`` per-bit source log-odds.
        alpha_attn: Optional ``[B, P_k]`` cross-attention weights in
            ``[0, 1]``. ``None`` keeps the gate as ``edit_gate × 1[js > κ]``.
        kappa_div: Threshold on the aggregated JS divergence (nats).
        aggregate: ``"mean"`` (default) or ``"max"`` over the bit dim.

    Returns:
        ``[B, P_k]`` float gate in ``[0, 1]``.
    """
    if aggregate not in _VALID_DIV_AGGREGATES:
        raise ValueError(
            f"aggregate must be one of {_VALID_DIV_AGGREGATES}, got {aggregate!r}"
        )
    if kappa_div < 0:
        raise ValueError(f"kappa_div must be non-negative, got {kappa_div}")
    js = _bernoulli_js_logodds(d_T, d_S)  # [B, P_k, D]
    js_kp = js.mean(dim=-1) if aggregate == "mean" else js.amax(dim=-1)
    # Use torch.where instead of arithmetic multiply: a NaN entry in
    # ``edit_gate`` (e.g. from a degenerate sigmoid in the upstream gate
    # computation) would otherwise propagate via ``0 * NaN = NaN`` into
    # ``eta_kpb`` and corrupt the guided log-odds. ``apply_arcfg_logits``
    # uses the same defensive pattern (see geocfg_cluster.py line ~138).
    div_mask = js_kp > float(kappa_div)
    zero_gate = torch.zeros_like(edit_gate)
    gate = torch.where(div_mask, edit_gate, zero_gate)
    if alpha_attn is not None:
        # Pre-zero NaN in ``alpha_attn`` so a degenerate cross-attention
        # weight at a div-masked-True position does not propagate NaN
        # through ``gate * attn``. ``clamp(0, 1)`` of NaN returns NaN
        # in PyTorch, so the zeroing must happen before the clamp.
        attn = torch.nan_to_num(
            alpha_attn.to(gate.dtype), nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        gate = torch.where(div_mask, gate * attn, zero_gate)
    return gate.clamp(0.0, 1.0)


def compute_positionwise_eta(
    eta0: float,
    scale_idx: int,
    num_scales: int,
    *,
    drift_k: Optional[float] = None,
    anneal_schedule: str = "linear_decay",
    spatial_gate: torch.Tensor,
    conflict_mask: torch.Tensor,
    operator_mult: float = 1.0,
) -> torch.Tensor:
    """Per-(p, b) η at the current scale.

    Returns a tensor with the same broadcasted shape as
    ``conflict_mask`` (typically ``[B, P_k, D]``). The per-position
    spatial gate broadcasts across the bit dimension; the per-bit
    conflict mask blocks bits where source and target already agree.

    Args:
        eta0: Base coefficient ``η_0`` from config.
        scale_idx: Current scale index ``k``.
        num_scales: Total number of Pass-2 scales ``K``.
        drift_k: Drift signal (only consulted when
            ``anneal_schedule == "drift_proportional"``).
        anneal_schedule: One of ``linear_decay`` / ``linear_growth`` /
            ``drift_proportional``.
        spatial_gate: ``[B, P_k]`` float gate. Typically produced by
            :func:`build_spatial_gate` (continuous edit-region gate
            multiplied by JS-divergence indicator). The §11.16 cell-J
            ``arcfg_spatial_gate_mode = "v1_binary"`` path supplies a
            binary 0/1 ``(edit_gate > arcfg_position_threshold)`` gate
            in the same ``[B, P_k]`` shape; ``compute_positionwise_eta``
            does not distinguish between the two — both are broadcast
            over the bit dim via the ``unsqueeze(-1)`` below.
        conflict_mask: ``[B, P_k, D]`` boolean mask from
            :func:`bernoulli_kl_conflict_mask`.
        operator_mult: Multiplier from the operator policy table (e.g.
            ``ADD → 0.0``, ``STYLE → 0.3``).

    Returns:
        ``[B, P_k, D]`` float tensor of η values.
    """
    if eta0 < 0:
        raise ValueError(f"eta0 must be non-negative, got {eta0}")
    if anneal_schedule not in _VALID_EP_ANNEAL_SCHEDULES:
        raise ValueError(
            f"anneal_schedule must be one of {_VALID_EP_ANNEAL_SCHEDULES}, "
            f"got {anneal_schedule!r}"
        )
    if num_scales <= 1:
        progress = 0.0
    else:
        progress = max(0.0, min(1.0, scale_idx / (num_scales - 1)))
    if anneal_schedule == "linear_decay":
        anneal_factor = 1.0 - progress
    elif anneal_schedule == "linear_growth":
        anneal_factor = progress
    else:  # drift_proportional
        # ``drift_k`` is expected to be a scalar already normalised to ``[0, 1]``;
        # we clamp defensively because callers may supply unnormalised drifts
        # in early development.
        drift_value = float(drift_k) if drift_k is not None else 0.0
        anneal_factor = max(0.0, min(1.0, drift_value))
    base = float(eta0) * float(anneal_factor) * float(operator_mult)
    if base == 0.0:
        return torch.zeros_like(conflict_mask, dtype=spatial_gate.dtype)
    spatial_b = spatial_gate.unsqueeze(-1).to(spatial_gate.dtype)  # [B, P_k, 1]
    conflict_b = conflict_mask.to(spatial_gate.dtype)              # [B, P_k, D]
    return base * spatial_b * conflict_b


def project_logodds_bernkl_tr(
    d_raw: torch.Tensor,
    d_ref: torch.Tensor,
    kl_delta: float,
    *,
    l_inf_clamp: float = 5.0,
    n_newton_steps: int = 4,
) -> Tuple[torch.Tensor, dict]:
    """Closed-form per-bit Bernoulli-KL trust-region projection.

    For each bit, find the largest ``α ∈ [0, 1]`` such that
    ``KL(Bern(σ(α · d_raw + (1 − α) · d_ref)) ∥ Bern(σ(d_ref))) ≤ δ``.
    Bernoulli-KL is convex and monotone in ``α`` along the line segment
    connecting ``d_ref`` (α=0, KL=0) and ``d_raw`` (α=1), so a small
    fixed-iteration bisection converges to the boundary. Bits whose
    ``α=1`` already satisfies the bound are returned unchanged.

    A secondary L∞ clip ``|d_g − d_ref|_∞ ≤ l_inf_clamp`` catches
    numerical pathology only and operates *after* the α projection.

    Returns:
        ``(d_g, diag)`` where ``d_g`` matches ``d_raw`` shape and
        ``diag`` is a small dict of summary statistics (mean α, fraction
        of bits clipped by KL or L∞).
    """
    if kl_delta <= 0:
        raise ValueError(f"kl_delta must be positive, got {kl_delta}")
    if n_newton_steps < 1:
        raise ValueError(f"n_newton_steps must be >= 1, got {n_newton_steps}")
    d_raw_f = d_raw.float()
    d_ref_f = d_ref.float()
    delta = float(kl_delta)
    # KL(α=1 → d_raw) — the candidate guided distribution.
    kl_full = bernoulli_kl_logodds(d_raw_f, d_ref_f)
    feasible = kl_full <= delta
    # Bisection on α ∈ [0, 1]: ``alpha_lo`` is always known-feasible
    # (KL ≤ δ), ``alpha_hi`` is always known-infeasible (KL > δ). At the
    # end we return ``alpha_lo`` so the projected distribution is
    # guaranteed inside the trust region (modulo a 2⁻ⁿ_steps gap to the
    # exact boundary, which is acceptable for 4–8 steps).
    alpha_lo = torch.zeros_like(d_raw_f)
    alpha_hi = torch.ones_like(d_raw_f)
    for _ in range(int(n_newton_steps)):
        mid = 0.5 * (alpha_lo + alpha_hi)
        d_mid = mid * d_raw_f + (1.0 - mid) * d_ref_f
        kl_mid = bernoulli_kl_logodds(d_mid, d_ref_f)
        within = kl_mid <= delta
        alpha_lo = torch.where(within, mid, alpha_lo)
        alpha_hi = torch.where(within, alpha_hi, mid)
    # Bits already feasible at α=1 keep full guidance; others use the
    # conservative lower bound so KL(d_g ∥ d_ref) ≤ δ holds bit-wise.
    alpha = torch.where(feasible, torch.ones_like(alpha_lo), alpha_lo)
    d_g = alpha * d_raw_f + (1.0 - alpha) * d_ref_f
    # Secondary L∞ safety net (post-α projection).
    if l_inf_clamp > 0:
        delta_d = (d_g - d_ref_f).clamp(min=-float(l_inf_clamp), max=float(l_inf_clamp))
        d_g = d_ref_f + delta_d
    diag = {
        "mean_alpha": float(alpha.mean().item()),
        "frac_kl_clipped": float((~feasible).float().mean().item()),
        "frac_at_unit_alpha": float(((alpha - 1.0).abs() < 1e-3).float().mean().item()),
    }
    return d_g.to(d_raw.dtype), diag


# Threshold separating "structurally hard" post-τ logits from those a
# kl_delta=0.3-bounded local tilt can flip. Pinned at 5.0 by plan §11.11.2:
# a Bernoulli prior with |d| > 5 has p > σ(5) ≈ 0.9933, and KL(σ(0)∥σ(5)) ≈
# 5.005 nats, way above kl_delta=0.3 ⇒ a single-step TR-bounded perturbation
# cannot move it across the decision boundary.
_HARD_LOGIT_THRESHOLD = 5.0


_VALID_ARCFG_NEG_DIRECTIONS = ("phrase_contrast", "full_prompt", "sign_injected")


# §11.13 per-correction ablation knob: which log-odds math path the AR-CFG
# update follows. ``per_bit_bernoulli`` (default) is the GeoCFG-A2 v2
# correction #2 — log-odds + closed-form Bernoulli-KL trust region.
# ``raw_2vec_l_inf`` reverts correction #2: skip the per-bit Bernoulli-KL
# projection and fall back to v1's L∞ clamp on ``|d_g − d_T_cfg|`` (the
# log-odds analogue of v1's L∞ on ``ℓ_guided − ℓ_T``). Negative direction
# (#3) is unchanged across modes — only the budget shape differs.
_VALID_ARCFG_LOGODDS_MODES = ("per_bit_bernoulli", "raw_2vec_l_inf")


# §11.16 / §11.17 cell-K knob: where the L∞ clamp on the AR-CFG update
# lands relative to the per-bit Bernoulli-KL α-projection AND the post-τ
# divide. ``v2_post_tau_post_alpha`` (default) preserves the GeoCFG-A2
# v2 production path — apply the α-projection first, then clip
# ``|d_g − d_T_cfg|`` on the post-τ delta. ``v1_pre_tau`` mirrors v1's
# ``apply_arcfg_logits`` clamp position: clip ``|d_raw − d_T_cfg| · τ``
# (i.e. on the PRE-τ logit delta) BEFORE the α-projection, then divide
# back by τ to return to the post-τ log-odds space the rest of
# ``apply_ep_ctarcfg`` operates in. The α-projection still runs after
# the pre-τ clip but with its post-α L∞ clip suppressed (set to 0) so
# the budget is applied exactly once. At τ = 1.0 the two orderings
# differ only when the α-projection engages (frac_kl_clipped > 0); at
# τ ≠ 1.0 they additionally differ by the τ-rescale of the clamp
# budget. The §11.2 permissive setup runs at τ = 1.0 with
# frac_kl_clipped = 0, so cell K is expected to be byte-identical to
# cell A in the §11.16 framework — that is itself the §11.17 verdict
# the plan enumerates as a possible NULL outcome.
_VALID_ARCFG_CLAMP_ORDERS = ("v2_post_tau_post_alpha", "v1_pre_tau")


def apply_ep_ctarcfg(
    *,
    d_T: torch.Tensor,
    d_null: torch.Tensor,
    d_S_edit: torch.Tensor,
    d_T_phrase: torch.Tensor,
    d_S_phrase: torch.Tensor,
    cfg_scale: float,
    eta_kpb: torch.Tensor,
    tau: float,
    use_phrase_contrast: bool,
    margin: float = 0.0,
    kl_delta: float = 0.3,
    l_inf_clamp: float = 5.0,
    n_newton_steps: int = 4,
    arcfg_neg_direction: str = "phrase_contrast",
    arcfg_sign_inject_magnitude: float = 2.0,
    arcfg_diagnostics_active: bool = False,
    arcfg_logodds_mode: str = "per_bit_bernoulli",
    arcfg_clamp_order: str = "v2_post_tau_post_alpha",
    d_neg_raw_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, dict]:
    """Phrase-Contrast Bernoulli AR-CFG with locked anchors and Bernoulli-KL TR.

    Implements the GeoCFG-A2 forward (plan §3.7 — guidance applied AFTER
    the temperature divide):

        Δℓ_T_cfg   = (Δℓ_T + (s − 1) · (Δℓ_T − Δℓ_∅)) / τ
        Δℓ_neg_raw = Δℓ_S_phrase − Δℓ_T_phrase   if use_phrase_contrast
                     Δℓ_S_edit   − Δℓ_T          otherwise (full-prompt fallback)
        Δℓ_neg     = Δℓ_neg_raw  ·  1[|Δℓ_neg_raw| > margin]   (signed magnitude gate)
        Δℓ_raw     = Δℓ_T_cfg − η_kpb · (Δℓ_neg / τ)
        Δℓ_g       = closed-form per-bit Bernoulli-KL trust region applied
                     to ``Δℓ_raw`` toward ``Δℓ_T_cfg``.

    All inputs and outputs are per-bit log-odds tensors of shape
    ``[B, P_k, D]``. The KL math runs in fp32 even when callers pass bf16
    log-odds; the result is cast back to ``d_T.dtype`` before returning.

    DEBUG-ONLY parameters (plan §11.9 head-diagnostic ablation):
        arcfg_neg_direction: One of ``"phrase_contrast"`` / ``"full_prompt"``
            / ``"sign_injected"``. Default ``"phrase_contrast"`` defers to
            ``use_phrase_contrast`` (production behaviour); set explicitly
            only when running the §11.9 cells. ``"full_prompt"`` forces the
            full-prompt fallback regardless of ``use_phrase_contrast``;
            ``"sign_injected"`` replaces ``Δℓ_neg_raw`` with
            ``sign(Δℓ_S_edit − Δℓ_T) · arcfg_sign_inject_magnitude``.
        arcfg_sign_inject_magnitude: Magnitude C used by the
            ``"sign_injected"`` branch (cell C uses 2.0, cell C′ uses 5.0).
        arcfg_diagnostics_active: Caller assertion that
            ``arcfg_log_diagnostics == True`` in the runner config; required
            (asserted) when ``arcfg_neg_direction == "sign_injected"`` so
            the debug branch is never reachable in a production run.
        arcfg_logodds_mode: §11.13 per-correction ablation knob — selects
            the log-odds budget shape for the post-guidance projection.
            ``"per_bit_bernoulli"`` (default) applies the closed-form
            per-bit Bernoulli-KL trust region (correction #2 — production).
            ``"raw_2vec_l_inf"`` skips the trust region in favour of v1's
            L∞ clamp on ``|d_g − d_T_cfg|``; the placeholder TR diag
            (mean_alpha=1.0, frac_kl_clipped=0.0, frac_at_unit_alpha=1.0)
            keeps schema parity so the runner aggregator can consume both.
        arcfg_clamp_order: §11.16 / §11.17 cell-K ablation knob — selects
            where the L∞ clamp lands relative to the α-projection and the
            post-τ divide. ``"v2_post_tau_post_alpha"`` (default) preserves
            the GeoCFG-A2 v2 production order: α-project, then clip the
            post-τ delta. ``"v1_pre_tau"`` mirrors v1's
            ``apply_arcfg_logits`` clamp position — clip the pre-τ delta
            ``|d_raw − d_T_cfg| · τ`` first, then divide by τ to return
            to post-τ space, then α-project with the post-α L∞ clip
            suppressed (so the budget is applied exactly once).
        d_neg_raw_override: P0b extension (added 2026-05-05; plan
            ``plan/improve_geocfg_a1.md`` Task 1.5). When not ``None``,
            the helper uses this tensor verbatim as ``d_neg_raw`` and
            ignores the ``arcfg_neg_direction`` switch (and thus also
            ``use_phrase_contrast``). This decouples the negative
            direction from the CFG-amplification term ``d_T_cfg``, which
            remains bound to ``d_null``. The v1 forward-ablation X3 cell
            uses this to propagate the X1 anchor swap cleanly: v1
            assembles ``d_neg_raw = d_S_log − d_anchor_log`` itself
            (X1-aware) and feeds it in, leaving ``d_null`` permanently
            bound to the unconditional logit. The default ``None``
            preserves byte-identical behaviour for every pre-existing
            caller.

    Diagnostic-only fields added in plan §11.11 (per-scale |d_T_cfg| vs
    |Δℓ_neg| distribution diagnostic). These describe the post-τ
    unguided log-odds prior strength (``|d_T_cfg|``) and the post-τ
    negative direction magnitude (``|d_neg_raw / τ|``) for the bits
    handled by this single per-scale call. ``d_neg_raw`` is divided by
    τ before quartile / mean computation so the resulting ``ratio_k``
    stays τ-invariant (under τ → cτ both numerator and denominator
    scale by 1/c). The fields are written to the returned ``diag``
    dict and MUST NOT alter the guided log-odds path:

        ``mean_abs_d_T_cfg``, ``median_abs_d_T_cfg``,
        ``p25_abs_d_T_cfg``, ``p75_abs_d_T_cfg``,
        ``median_abs_d_neg_raw``, ``p25_abs_d_neg_raw``,
        ``p75_abs_d_neg_raw``, ``frac_d_T_cfg_gt_5``, ``ratio_k``,
        ``n_bits_active``.

    The legacy ``mean_abs_d_neg_raw`` field is kept on the **pre-τ**
    convention for backward compatibility with §11.9 / §5.4 baselines;
    the §11.11 quartile fields above use the post-τ convention.

    The runner's per-scale aggregator
    (``scripts/section11p9_head_diagnostic.py``) collects these scalars
    across calls into the length-K ``per_scale_*`` lists used by the
    §11.11 figure and decision rules.
    """
    if cfg_scale <= 0:
        raise ValueError(f"cfg_scale must be positive, got {cfg_scale}")
    if tau <= 0:
        raise ValueError(f"tau must be positive, got {tau}")
    if margin < 0:
        raise ValueError(f"margin must be non-negative, got {margin}")
    if arcfg_neg_direction not in _VALID_ARCFG_NEG_DIRECTIONS:
        raise ValueError(
            f"arcfg_neg_direction must be one of {_VALID_ARCFG_NEG_DIRECTIONS}, "
            f"got {arcfg_neg_direction!r}"
        )
    if arcfg_sign_inject_magnitude <= 0:
        raise ValueError(
            "arcfg_sign_inject_magnitude must be positive, got "
            f"{arcfg_sign_inject_magnitude}"
        )
    if arcfg_logodds_mode not in _VALID_ARCFG_LOGODDS_MODES:
        raise ValueError(
            f"arcfg_logodds_mode must be one of {_VALID_ARCFG_LOGODDS_MODES}, "
            f"got {arcfg_logodds_mode!r}"
        )
    if arcfg_clamp_order not in _VALID_ARCFG_CLAMP_ORDERS:
        raise ValueError(
            f"arcfg_clamp_order must be one of {_VALID_ARCFG_CLAMP_ORDERS}, "
            f"got {arcfg_clamp_order!r}"
        )
    target_dtype = d_T.dtype
    d_T_f = d_T.float()
    d_null_f = d_null.float()
    d_S_edit_f = d_S_edit.float()
    # Post-τ unguided target log-odds.
    d_T_cfg = (d_T_f + (float(cfg_scale) - 1.0) * (d_T_f - d_null_f)) / float(tau)
    # Δℓ_neg_raw branch selection (plan §3.3 + §11.9.1).
    # P0b — explicit override path (plan §Task 1.5). When provided, the
    # caller has already computed the negative direction (e.g. v1
    # forward-ablation X3 wiring with X1-aware anchor swap) and we use
    # it verbatim, ignoring arcfg_neg_direction. d_null remains bound
    # to its CFG-amplification role above.
    if d_neg_raw_override is not None:
        if d_neg_raw_override.shape != d_T.shape:
            raise ValueError(
                "d_neg_raw_override.shape "
                f"{tuple(d_neg_raw_override.shape)} must match d_T.shape "
                f"{tuple(d_T.shape)}"
            )
        d_neg_raw = d_neg_raw_override.float()
        neg_direction_mode = "override"
    elif arcfg_neg_direction == "sign_injected":
        # §11.9 cell C / C′: replace Δℓ_neg with a sign-only injection at
        # a pinned magnitude. Diagnostic-only path (asserted below); the
        # production path never reaches this branch.
        assert arcfg_diagnostics_active, (
            "arcfg_neg_direction='sign_injected' is reachable only when "
            "the runner config has arcfg_log_diagnostics=True (plan §11.9.5)"
        )
        d_neg_raw = (
            torch.sign(d_S_edit_f - d_T_f)
            * float(arcfg_sign_inject_magnitude)
        )
        neg_direction_mode = "sign_injected"
    elif arcfg_neg_direction == "full_prompt":
        # §11.9 cell B: force the full-prompt fallback on every example,
        # regardless of the per-edit ``use_phrase_contrast`` choice.
        d_neg_raw = d_S_edit_f - d_T_f
        neg_direction_mode = "full_prompt"
    else:
        # Default ``"phrase_contrast"`` defers to use_phrase_contrast — the
        # production path. Cell A of §11.9 lands here with the same
        # per-edit decision as the §11.2 permissive run, so cell A is a
        # byte-identical regression of §11.2.
        if use_phrase_contrast:
            d_neg_raw = d_S_phrase.float() - d_T_phrase.float()
            neg_direction_mode = "phrase"
        else:
            d_neg_raw = d_S_edit_f - d_T_f
            neg_direction_mode = "full_prompt"
    # Capture |Δℓ_neg_raw| BEFORE the magnitude gate and trust region so
    # cell-A vs cell-B vs cell-C comparisons isolate the head-side signal
    # (plan §11.9.2).
    mean_abs_d_neg_raw = float(d_neg_raw.abs().mean().item())
    if margin > 0:
        mag_mask = d_neg_raw.abs() > float(margin)
        d_neg = torch.where(mag_mask, d_neg_raw, torch.zeros_like(d_neg_raw))
    else:
        d_neg = d_neg_raw
    # Apply post-τ guidance with the per-(p, b) η.
    eta_f = eta_kpb.float()
    d_raw = d_T_cfg - eta_f * (d_neg / float(tau))
    # §11.16 / §11.17 cell-K — v1_pre_tau clamp ordering. v1's
    # ``apply_arcfg_logits`` clamps ``|ℓ_guided − ℓ_T|_∞`` on the raw
    # PRE-τ logit delta. ``d_raw`` and ``d_T_cfg`` here are POST-τ
    # log-odds, so the faithful PRE-τ clamp on the un-divided delta is:
    # multiply by τ → enter PRE-τ space, clip by ±l_inf_clamp, divide
    # by τ → return to POST-τ. The α-projection then runs on this
    # pre-clipped d_raw with its post-α L∞ safety net suppressed (set
    # to 0) so the clamp budget fires exactly once. At τ = 1.0 the
    # τ-rescale collapses to identity; the only operational difference
    # vs ``v2_post_tau_post_alpha`` then is the clamp-vs-α-projection
    # ordering (significant only when frac_kl_clipped > 0).
    v1_pre_tau_clip_engaged = 0.0
    if arcfg_clamp_order == "v1_pre_tau" and l_inf_clamp > 0:
        delta_pre_tau = (d_raw - d_T_cfg) * float(tau)
        delta_pre_tau_clipped = delta_pre_tau.clamp(
            min=-float(l_inf_clamp), max=float(l_inf_clamp)
        )
        v1_pre_tau_clip_engaged = float(
            (delta_pre_tau.abs() > float(l_inf_clamp)).float().mean().item()
        )
        d_raw = d_T_cfg + (delta_pre_tau_clipped / float(tau))
    # When v1_pre_tau is active, the L∞ clamp has already been applied
    # in PRE-τ space above; suppress the POST-α (or post-τ raw_2vec)
    # safety-net clip to avoid double-clamping. ``effective_l_inf_clamp``
    # is the clamp budget passed to the projection stage below. The
    # caller's ``l_inf_clamp`` is already a Python ``float`` per the
    # signature, so the assignment is a passthrough on the v2 branch.
    effective_l_inf_clamp = (
        0.0 if arcfg_clamp_order == "v1_pre_tau" else l_inf_clamp
    )
    if arcfg_logodds_mode == "raw_2vec_l_inf":
        # §11.13 cell E / F: revert correction #2. Skip the per-bit
        # Bernoulli-KL trust region in favour of v1's L∞ clamp on the
        # log-odds delta. Per-bit Bernoulli is gauge-invariant under
        # additive constants on the 2-vec, so clipping ``|Δd|`` by
        # ``l_inf_clamp`` is the log-odds image of v1's
        # ``‖ℓ_guided − ℓ_T‖_∞ ≤ l_inf_clamp``. Caveat: v1 applies its
        # clamp on PRE-τ logits and we apply ours on POST-τ log-odds
        # here, so the budget is faithful to v1 only when τ = 1.0
        # (the §11.2 permissive setup §11.13 inherits). For any future
        # cell that sweeps τ, the clamp interpretation diverges and
        # this branch would need an explicit τ-rescale.
        #
        # Trust-region diagnostic placeholders: ``mean_alpha=1.0`` and
        # ``frac_kl_clipped=0.0`` are NOT semantically equivalent to
        # the per_bit_bernoulli path's "no projection needed". They
        # mean "the per-bit Bernoulli-KL trust region was bypassed
        # entirely". The ``tr_mode`` field below disambiguates so any
        # secondary analysis treating these scalars as TR engagement
        # signals can short-circuit on raw_2vec_l_inf rows; the
        # primary ``raw_2vec_clip_engaged`` field reports whether the
        # L∞ clamp actually fired in this call.
        if effective_l_inf_clamp > 0:
            delta_pre_clip = d_raw - d_T_cfg
            delta_d = delta_pre_clip.clamp(
                min=-effective_l_inf_clamp, max=effective_l_inf_clamp
            )
            d_g = d_T_cfg + delta_d
            raw_2vec_clip_engaged = float(
                (delta_pre_clip.abs() > effective_l_inf_clamp).float().mean().item()
            )
        else:
            d_g = d_raw
            raw_2vec_clip_engaged = 0.0
        tr_diag = {
            "mean_alpha": 1.0,
            "frac_kl_clipped": 0.0,
            "frac_at_unit_alpha": 1.0,
            "tr_mode": "raw_2vec_l_inf",
            "raw_2vec_clip_engaged": raw_2vec_clip_engaged,
        }
    else:
        d_g, tr_diag = project_logodds_bernkl_tr(
            d_raw=d_raw,
            d_ref=d_T_cfg,
            kl_delta=kl_delta,
            l_inf_clamp=effective_l_inf_clamp,
            n_newton_steps=n_newton_steps,
        )
        # Tag the per_bit_bernoulli path so downstream consumers can
        # filter cells by TR mode without inferring from arcfg_logodds_mode.
        tr_diag["tr_mode"] = "per_bit_bernoulli"
        tr_diag["raw_2vec_clip_engaged"] = 0.0
    # Diagnostics: mechanism-active signals (plan §5.4).
    p_g = torch.sigmoid(d_g.float())
    p_T_cfg = torch.sigmoid(d_T_cfg.float())
    argmax_flip = ((d_g > 0) != (d_T_cfg > 0)).float().mean().item()
    mean_kl = bernoulli_kl_logodds(d_g.float(), d_T_cfg).mean().item()
    mean_prob_shift = (p_g - p_T_cfg).abs().mean().item()
    # §11.11 distribution diagnostics on the post-τ logit prior
    # |d_T_cfg| and the post-τ negative-direction magnitude
    # |d_neg_raw / τ|. The negative direction is divided by τ here so
    # the resulting ``ratio_k`` is τ-invariant (under τ → cτ both
    # numerator and denominator scale by 1/c, leaving the index
    # unchanged); the plan §11.11.2 calls it the "dimensionless
    # signal-sufficiency index" and this division enforces that.
    # Diagnostic-only — d_g is computed and returned unchanged. We
    # detach so no autograd traces the quartile sort, and flatten so a
    # single torch.quantile call covers all (B, P_k, D) bits.
    abs_d_T_cfg_flat = d_T_cfg.detach().reshape(-1).abs()
    abs_d_neg_raw_flat = (d_neg_raw / float(tau)).detach().reshape(-1).abs()
    n_bits_active = int(abs_d_T_cfg_flat.numel())
    if n_bits_active == 0:
        # Empty bit population (e.g. caller fed a zero-element scale
        # tensor — unusual but possible if a future code path trims
        # batches dynamically). Mirror the v1 helper's empty-mask
        # short-circuit so the diagnostic stays consistent across paths.
        median_abs_d_T_cfg = 0.0
        p25_abs_d_T_cfg = 0.0
        p75_abs_d_T_cfg = 0.0
        median_abs_d_neg_raw = 0.0
        p25_abs_d_neg_raw = 0.0
        p75_abs_d_neg_raw = 0.0
        mean_abs_d_T_cfg = 0.0
        frac_d_T_cfg_gt_5 = 0.0
        ratio_k = 0.0
    else:
        quartile_q = torch.tensor(
            [0.25, 0.5, 0.75],
            device=abs_d_T_cfg_flat.device,
            dtype=abs_d_T_cfg_flat.dtype,
        )
        q_d_T_cfg = torch.quantile(abs_d_T_cfg_flat, quartile_q)
        q_d_neg_raw = torch.quantile(abs_d_neg_raw_flat, quartile_q)
        p25_abs_d_T_cfg = float(q_d_T_cfg[0].item())
        median_abs_d_T_cfg = float(q_d_T_cfg[1].item())
        p75_abs_d_T_cfg = float(q_d_T_cfg[2].item())
        p25_abs_d_neg_raw = float(q_d_neg_raw[0].item())
        median_abs_d_neg_raw = float(q_d_neg_raw[1].item())
        p75_abs_d_neg_raw = float(q_d_neg_raw[2].item())
        mean_abs_d_T_cfg = float(abs_d_T_cfg_flat.mean().item())
        # frac_d_T_cfg_gt_5: fraction of bits where the post-τ logit
        # magnitude exceeds the hard-logit threshold (plan §11.11.2).
        # See _HARD_LOGIT_THRESHOLD for justification.
        frac_d_T_cfg_gt_5 = float(
            (abs_d_T_cfg_flat > _HARD_LOGIT_THRESHOLD).float().mean().item()
        )
        # ratio_k = median(|Δℓ_neg|) / median(|d_T_cfg|) — the
        # dimensionless signal-sufficiency index (plan §11.11.2). The
        # denominator floor prevents /0 when an unusual batch has
        # identically zero d_T_cfg; in practice the post-τ prior is
        # non-trivial so the floor is essentially never engaged.
        ratio_k = float(median_abs_d_neg_raw / max(median_abs_d_T_cfg, 1e-12))
    # ``neg_direction_mode`` records which Δℓ_neg branch fired. The smoke
    # test asserts ``"full_prompt"`` for cat-3 DELETE examples (plan
    # §5.1.10(d) — verifying use_phrase_contrast=False alone is not enough,
    # the actual logit slice must match the full-prompt direction).
    diag = {
        **tr_diag,
        "argmax_flip_rate": float(argmax_flip),
        "mean_per_bit_kl": float(mean_kl),
        "mean_prob_shift": float(mean_prob_shift),
        "mean_eta_kpb": float(eta_f.mean().item()),
        "use_phrase_contrast": bool(use_phrase_contrast),
        "neg_direction_mode": neg_direction_mode,
        "mean_abs_d_neg_raw": mean_abs_d_neg_raw,
        "arcfg_neg_direction": arcfg_neg_direction,
        "arcfg_sign_inject_magnitude": float(arcfg_sign_inject_magnitude),
        "arcfg_logodds_mode": arcfg_logodds_mode,
        "arcfg_clamp_order": arcfg_clamp_order,
        "v1_pre_tau_clip_engaged": v1_pre_tau_clip_engaged,
        # §11.11 per-scale distribution diagnostics (diagnostic-only).
        "mean_abs_d_T_cfg": mean_abs_d_T_cfg,
        "median_abs_d_T_cfg": median_abs_d_T_cfg,
        "p25_abs_d_T_cfg": p25_abs_d_T_cfg,
        "p75_abs_d_T_cfg": p75_abs_d_T_cfg,
        "median_abs_d_neg_raw": median_abs_d_neg_raw,
        "p25_abs_d_neg_raw": p25_abs_d_neg_raw,
        "p75_abs_d_neg_raw": p75_abs_d_neg_raw,
        "frac_d_T_cfg_gt_5": frac_d_T_cfg_gt_5,
        "ratio_k": ratio_k,
        "n_bits_active": n_bits_active,
    }
    return d_g.to(target_dtype), diag


__all__ = [
    "compute_arcfg_eta",
    "apply_arcfg_logits",
    "compute_arcfg_v1_diagnostics",
    "build_arcfg_position_mask",
    "sample_block_taus",
    "restrict_taus_high_density",
    "mbt_combine_bits",
    "load_density_table",
    # GeoCFG-A2 (ep_ctarcfg) helpers.
    "EditPhraseSpec",
    "DEFAULT_OPERATOR_ETA_MULT",
    "parse_edit_phrases",
    "to_logodds",
    "logodds_to_two_class_logits",
    "bernoulli_kl_logodds",
    "bernoulli_kl_conflict_mask",
    "build_spatial_gate",
    "compute_positionwise_eta",
    "project_logodds_bernkl_tr",
    "apply_ep_ctarcfg",
]
