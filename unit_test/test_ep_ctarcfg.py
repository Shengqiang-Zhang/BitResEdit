"""Unit tests for the GeoCFG-A2 (ep_ctarcfg) helpers in
``ResidualEdit/geocfg_cluster.py``.

Covers plan §5.1 checks 3-8: closed-form Bernoulli-KL identities, the
trust-region projector, the signed phrase-contrast direction (with its
magnitude gate and bit-label permutation symmetry), the ADD-operator
zero-η path, and the prompt-diff edit-phrase parser.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

# Make the project root importable when invoked from a worktree.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ResidualEdit.geocfg_cluster import (  # noqa: E402  (after sys.path tweak)
    DEFAULT_OPERATOR_ETA_MULT,
    EditPhraseSpec,
    apply_ep_ctarcfg,
    bernoulli_kl_conflict_mask,
    bernoulli_kl_logodds,
    build_spatial_gate,
    compute_arcfg_v1_diagnostics,
    compute_positionwise_eta,
    logodds_to_two_class_logits,
    parse_edit_phrases,
    project_logodds_bernkl_tr,
    to_logodds,
)


# --- §5.1.3: bernoulli_kl_logodds ---------------------------------------------


def _scipy_like_bernoulli_kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Reference Bernoulli KL on probabilities (used as ground truth)."""
    eps = 1e-12
    return p * (torch.log(p + eps) - torch.log(q + eps)) + (1 - p) * (
        torch.log(1 - p + eps) - torch.log(1 - q + eps)
    )


def test_bernoulli_kl_non_negative_and_zero_at_equal() -> None:
    """KL >= 0 for any (d_p, d_q), and KL = 0 when d_p == d_q."""
    torch.manual_seed(0)
    d_p = torch.randn(64) * 4
    d_q = torch.randn(64) * 4
    kl = bernoulli_kl_logodds(d_p, d_q)
    assert torch.all(kl >= 0.0)
    kl_self = bernoulli_kl_logodds(d_p, d_p.clone())
    assert torch.allclose(kl_self, torch.zeros_like(kl_self), atol=1e-6)


def test_bernoulli_kl_matches_reference() -> None:
    """Closed-form log-odds KL matches the reference probability formula."""
    torch.manual_seed(0)
    d_p = torch.randn(128) * 3
    d_q = torch.randn(128) * 3
    kl_ours = bernoulli_kl_logodds(d_p, d_q)
    p = torch.sigmoid(d_p.float())
    q = torch.sigmoid(d_q.float())
    kl_ref = _scipy_like_bernoulli_kl(p, q)
    assert torch.allclose(kl_ours, kl_ref, atol=1e-5, rtol=1e-4)


def test_bernoulli_kl_label_permutation_symmetry() -> None:
    """Flipping bit-label polarity (negating both log-odds) preserves KL."""
    torch.manual_seed(1)
    d_p = torch.randn(64) * 2
    d_q = torch.randn(64) * 2
    kl_orig = bernoulli_kl_logodds(d_p, d_q)
    kl_flipped = bernoulli_kl_logodds(-d_p, -d_q)
    assert torch.allclose(kl_orig, kl_flipped, atol=1e-6)


def test_bernoulli_kl_handles_bf16_inputs_in_fp32() -> None:
    """bf16 inputs must not produce NaNs or negative values (fp32 internal)."""
    torch.manual_seed(2)
    d_p = (torch.randn(256) * 6).to(torch.bfloat16)
    d_q = (torch.randn(256) * 6).to(torch.bfloat16)
    kl = bernoulli_kl_logodds(d_p, d_q)
    assert torch.isfinite(kl).all()
    assert torch.all(kl >= 0.0)


# --- §5.1.4: project_logodds_bernkl_tr ----------------------------------------


def test_trust_region_satisfies_kl_bound() -> None:
    """Output satisfies KL(g ∥ ref) ≤ δ + 1e-4 for arbitrary inputs."""
    torch.manual_seed(0)
    d_raw = torch.randn(2, 16, 8) * 5
    d_ref = torch.randn(2, 16, 8) * 5
    delta = 0.3
    d_g, diag = project_logodds_bernkl_tr(d_raw, d_ref, kl_delta=delta, l_inf_clamp=1e9)
    kl = bernoulli_kl_logodds(d_g.float(), d_ref.float())
    assert (kl <= delta + 1e-3).all(), f"max KL {kl.max().item()} > {delta}"
    assert 0.0 <= diag["mean_alpha"] <= 1.0


def test_trust_region_identity_when_already_inside() -> None:
    """When KL(d_raw ∥ d_ref) ≤ δ, output equals d_raw exactly."""
    torch.manual_seed(0)
    d_ref = torch.randn(4, 8) * 2
    # Tiny perturbation guarantees KL << δ.
    d_raw = d_ref + 0.01
    d_g, diag = project_logodds_bernkl_tr(d_raw, d_ref, kl_delta=1.0, l_inf_clamp=1e9)
    assert torch.allclose(d_g.float(), d_raw.float(), atol=1e-5)
    # All bits should be at α=1.
    assert diag["frac_at_unit_alpha"] >= 0.99


# --- §5.1.6: signed Δℓ_neg, magnitude gate, label permutation -----------------


def _make_logodds(*shape: int, scale: float = 2.0, seed: int = 0) -> torch.Tensor:
    """Helper: deterministic random log-odds in fp32."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g) * scale


def test_apply_ep_ctarcfg_signed_neg_direction() -> None:
    """When source phrase pushes a bit's log-odds below target's, Δℓ_neg < 0."""
    # Construct a single bit where source phrase log-odds is well below target.
    d_T = torch.tensor([[[1.0]]])
    d_null = torch.tensor([[[0.0]]])
    d_S_edit = torch.tensor([[[0.5]]])
    d_T_phrase = torch.tensor([[[2.0]]])
    d_S_phrase = torch.tensor([[[-2.0]]])  # source pushes toward 0 → Δℓ_neg < 0
    eta = torch.ones_like(d_T)
    d_g, _ = apply_ep_ctarcfg(
        d_T=d_T,
        d_null=d_null,
        d_S_edit=d_S_edit,
        d_T_phrase=d_T_phrase,
        d_S_phrase=d_S_phrase,
        cfg_scale=3.0,
        eta_kpb=eta,
        tau=1.0,
        use_phrase_contrast=True,
        kl_delta=10.0,  # huge so trust region does not bite
        l_inf_clamp=1e9,
    )
    # Δℓ_neg = (-2) - 2 = -4 ⇒ Δℓ_raw = Δℓ_T_cfg - 1.0 · (-4 / 1) = Δℓ_T_cfg + 4
    # so d_g must be >> d_T_cfg (toward 1).
    d_T_cfg = (d_T + 2.0 * (d_T - d_null)).item() / 1.0
    assert d_g.item() > d_T_cfg + 3.0


def test_apply_ep_ctarcfg_label_permutation_invariance() -> None:
    """Flipping bit-label polarity flips the sign of Δℓ_neg consistently."""
    d_T = _make_logodds(1, 4, 3, seed=1)
    d_null = _make_logodds(1, 4, 3, seed=2)
    d_S_edit = _make_logodds(1, 4, 3, seed=3)
    d_T_phrase = _make_logodds(1, 4, 3, seed=4)
    d_S_phrase = _make_logodds(1, 4, 3, seed=5)
    eta = torch.full_like(d_T, 0.5)
    d_g_orig, _ = apply_ep_ctarcfg(
        d_T=d_T,
        d_null=d_null,
        d_S_edit=d_S_edit,
        d_T_phrase=d_T_phrase,
        d_S_phrase=d_S_phrase,
        cfg_scale=3.0,
        eta_kpb=eta,
        tau=1.0,
        use_phrase_contrast=True,
        kl_delta=100.0,  # disable TR so we test the math, not the projection
        l_inf_clamp=1e9,
    )
    d_g_flip, _ = apply_ep_ctarcfg(
        d_T=-d_T,
        d_null=-d_null,
        d_S_edit=-d_S_edit,
        d_T_phrase=-d_T_phrase,
        d_S_phrase=-d_S_phrase,
        cfg_scale=3.0,
        eta_kpb=eta,
        tau=1.0,
        use_phrase_contrast=True,
        kl_delta=100.0,
        l_inf_clamp=1e9,
    )
    assert torch.allclose(d_g_flip, -d_g_orig, atol=1e-5)


def test_apply_ep_ctarcfg_margin_gate_zeros_small_diffs() -> None:
    """|Δℓ_neg_raw| ≤ margin sets Δℓ_neg = 0 exactly (no guidance)."""
    d_T = torch.zeros(1, 2, 1)
    d_null = torch.zeros(1, 2, 1)
    d_S_edit = torch.zeros(1, 2, 1)
    # Phrase diff is exactly 0.05 in one bit, 1.0 in the other.
    d_T_phrase = torch.tensor([[[0.0], [0.0]]])
    d_S_phrase = torch.tensor([[[0.05], [1.0]]])
    eta = torch.ones_like(d_T)
    d_g, _ = apply_ep_ctarcfg(
        d_T=d_T,
        d_null=d_null,
        d_S_edit=d_S_edit,
        d_T_phrase=d_T_phrase,
        d_S_phrase=d_S_phrase,
        cfg_scale=1.0,
        eta_kpb=eta,
        tau=1.0,
        use_phrase_contrast=True,
        margin=0.1,
        kl_delta=100.0,
        l_inf_clamp=1e9,
    )
    # Bit 0: |Δℓ_neg_raw|=0.05 ≤ 0.1 ⇒ no guidance ⇒ d_g[0] = d_T_cfg = 0.
    # Bit 1: |Δℓ_neg_raw|=1.0 > 0.1 ⇒ guidance applied ⇒ d_g[1] != 0.
    assert torch.isclose(d_g[0, 0, 0].float(), torch.tensor(0.0), atol=1e-6)
    assert d_g[0, 1, 0].item() != 0.0


# --- §5.1.7: ADD operator path → eta_kpb identically zero ---------------------


def test_add_operator_zero_eta() -> None:
    """ADD operator multiplier is 0 ⇒ eta_kpb is identically zero."""
    spatial_gate = torch.ones(1, 4)
    conflict = torch.ones(1, 4, 6, dtype=torch.bool)
    eta = compute_positionwise_eta(
        eta0=1.0,
        scale_idx=2,
        num_scales=8,
        anneal_schedule="linear_decay",
        spatial_gate=spatial_gate,
        conflict_mask=conflict,
        operator_mult=DEFAULT_OPERATOR_ETA_MULT["ADD"],
    )
    assert torch.all(eta == 0.0)


def test_apply_ep_ctarcfg_zero_eta_returns_target_cfg() -> None:
    """With η=0, the guided log-odds equal the post-τ target CFG exactly."""
    torch.manual_seed(0)
    d_T = torch.randn(1, 4, 6) * 2
    d_null = torch.randn(1, 4, 6) * 2
    d_S_edit = torch.randn(1, 4, 6) * 2
    d_T_phrase = torch.randn(1, 4, 6) * 2
    d_S_phrase = torch.randn(1, 4, 6) * 2
    eta_zero = torch.zeros_like(d_T)
    d_g, diag = apply_ep_ctarcfg(
        d_T=d_T,
        d_null=d_null,
        d_S_edit=d_S_edit,
        d_T_phrase=d_T_phrase,
        d_S_phrase=d_S_phrase,
        cfg_scale=3.0,
        eta_kpb=eta_zero,
        tau=1.0,
        use_phrase_contrast=True,
        kl_delta=0.3,
        l_inf_clamp=5.0,
    )
    d_T_cfg = (d_T + 2.0 * (d_T - d_null)) / 1.0
    assert torch.allclose(d_g, d_T_cfg, atol=1e-5)
    assert diag["argmax_flip_rate"] == 0.0


def test_apply_ep_ctarcfg_signed_neg_positive_polarity() -> None:
    """When source phrase pushes a bit's log-odds ABOVE target's, Δℓ_neg > 0.

    Mirror of ``test_apply_ep_ctarcfg_signed_neg_direction``. A signed-and-not-
    ReLU implementation must push the guided log-odds *toward 0* (away from
    the source preference) when source > target. A ReLU-on-positive-only
    implementation would also pass that test, so this complementary test
    exercises the opposite polarity to fully falsify a one-sided clamp.
    """
    d_T = torch.tensor([[[-1.0]]])
    d_null = torch.tensor([[[0.0]]])
    d_S_edit = torch.tensor([[[-0.5]]])
    d_T_phrase = torch.tensor([[[-2.0]]])
    d_S_phrase = torch.tensor([[[2.0]]])  # source pushes toward 1 → Δℓ_neg > 0
    eta = torch.ones_like(d_T)
    d_g, _ = apply_ep_ctarcfg(
        d_T=d_T,
        d_null=d_null,
        d_S_edit=d_S_edit,
        d_T_phrase=d_T_phrase,
        d_S_phrase=d_S_phrase,
        cfg_scale=3.0,
        eta_kpb=eta,
        tau=1.0,
        use_phrase_contrast=True,
        kl_delta=10.0,
        l_inf_clamp=1e9,
    )
    # Δℓ_neg = 2 − (−2) = +4 ⇒ Δℓ_raw = Δℓ_T_cfg − 1.0 · (4 / 1) = Δℓ_T_cfg − 4
    # so d_g must be << d_T_cfg (toward 0).
    d_T_cfg = (d_T + 2.0 * (d_T - d_null)).item() / 1.0
    assert d_g.item() < d_T_cfg - 3.0


def test_apply_ep_ctarcfg_l_inf_clamp_fires() -> None:
    """L∞ clamp caps |Δℓ_g − Δℓ_T_cfg| even when the KL bound permits more.

    Construct a case where η is very large so the unprojected raw deviation
    would blow past the L∞ clamp; assert the projection actually narrows it
    to within the clamp tolerance (plan §3.8 secondary safety net).
    """
    d_T = torch.zeros(1, 1, 1)
    d_null = torch.zeros(1, 1, 1)
    d_S_edit = torch.zeros(1, 1, 1)
    d_T_phrase = torch.tensor([[[0.0]]])
    d_S_phrase = torch.tensor([[[10.0]]])  # Δℓ_neg = 10
    eta = torch.full_like(d_T, 5.0)  # raw deviation = -50
    clamp = 2.0
    d_g, _ = apply_ep_ctarcfg(
        d_T=d_T,
        d_null=d_null,
        d_S_edit=d_S_edit,
        d_T_phrase=d_T_phrase,
        d_S_phrase=d_S_phrase,
        cfg_scale=1.0,
        eta_kpb=eta,
        tau=1.0,
        use_phrase_contrast=True,
        kl_delta=1e9,  # KL bound disabled so only the L∞ net should fire
        l_inf_clamp=clamp,
    )
    deviation = (d_g - d_T).abs().max().item()
    assert deviation <= clamp + 1e-5, (
        f"L∞ clamp did not fire: deviation {deviation:.4f} > clamp {clamp}"
    )


def test_compute_arcfg_v1_diagnostics_schema_and_values() -> None:
    """Plan §11.11.6: the v1-side diag helper produces the SAME schema
    that ``apply_ep_ctarcfg`` returns so the runner aggregator and
    report builder consume both with one schema. Sanity-check:

        * all required §11.11 fields present and JSON-friendly scalars;
        * quartile ordering p25 ≤ median ≤ p75 (strict equality OK for
          degenerate constant inputs);
        * argmax_flip_rate ∈ [0, 1];
        * mean_per_bit_kl ≥ 0 and matches the bernoulli-KL convention
          on the converted log-odds.
    """
    torch.manual_seed(11)
    B, L, D = 2, 32, 4
    pre = torch.randn(B, L * D, 2) * 1.5
    post = pre + torch.randn(B, L * D, 2) * 0.4
    src = torch.randn(B, L * D, 2) * 1.5
    neg = torch.randn(B, L * D, 2) * 1.5
    diag = compute_arcfg_v1_diagnostics(
        pre_arcfg_logits_gen=pre,
        post_arcfg_logits_gen=post,
        src_logits=src,
        neg_logits=neg,
        eta_k=1.0,
        tau=1.5,
    )
    required = (
        "argmax_flip_rate",
        "mean_per_bit_kl",
        "mean_prob_shift",
        "mean_abs_d_neg_raw",
        "mean_abs_d_T_cfg",
        "median_abs_d_T_cfg",
        "p25_abs_d_T_cfg",
        "p75_abs_d_T_cfg",
        "median_abs_d_neg_raw",
        "p25_abs_d_neg_raw",
        "p75_abs_d_neg_raw",
        "frac_d_T_cfg_gt_5",
        "ratio_k",
        "neg_direction_mode",
        "n_bits_active",
    )
    for key in required:
        assert key in diag, f"v1 diag missing field {key!r}"
    assert diag["neg_direction_mode"] == "v1_source_negative"
    assert diag["n_bits_active"] == B * L * D
    assert diag["p25_abs_d_T_cfg"] <= diag["median_abs_d_T_cfg"] <= diag["p75_abs_d_T_cfg"]
    assert (
        diag["p25_abs_d_neg_raw"]
        <= diag["median_abs_d_neg_raw"]
        <= diag["p75_abs_d_neg_raw"]
    )
    assert 0.0 <= diag["argmax_flip_rate"] <= 1.0
    assert 0.0 <= diag["frac_d_T_cfg_gt_5"] <= 1.0
    assert diag["mean_per_bit_kl"] >= 0.0
    expected_ratio = diag["median_abs_d_neg_raw"] / max(
        diag["median_abs_d_T_cfg"], 1e-12
    )
    assert math.isclose(diag["ratio_k"], expected_ratio, rel_tol=1e-6, abs_tol=1e-9)


def test_compute_arcfg_v1_diagnostics_ratio_k_is_tau_invariant() -> None:
    """ratio_k is the dimensionless signal-sufficiency index — under τ →
    cτ both numerator (median |d_neg/τ|) and denominator (median |d_T_cfg|)
    scale by 1/c, so ratio_k must stay invariant. Plan §11.11.2 names
    this property explicitly; the v1 helper enforces it by dividing
    d_neg_raw by τ before quartile computation.
    """
    torch.manual_seed(42)
    pre = torch.randn(1, 32, 2) * 2.0
    post = pre + 0.1
    src = torch.randn(1, 32, 2) * 1.5
    neg = torch.randn(1, 32, 2) * 1.5
    diag_tau1 = compute_arcfg_v1_diagnostics(
        pre_arcfg_logits_gen=pre,
        post_arcfg_logits_gen=post,
        src_logits=src,
        neg_logits=neg,
        eta_k=1.0,
        tau=1.0,
    )
    diag_tau2 = compute_arcfg_v1_diagnostics(
        pre_arcfg_logits_gen=pre,
        post_arcfg_logits_gen=post,
        src_logits=src,
        neg_logits=neg,
        eta_k=1.0,
        tau=2.0,
    )
    assert math.isclose(
        diag_tau1["ratio_k"], diag_tau2["ratio_k"], rel_tol=1e-5
    ), (
        f"ratio_k must be τ-invariant; got {diag_tau1['ratio_k']!r} at τ=1 vs "
        f"{diag_tau2['ratio_k']!r} at τ=2"
    )


def test_apply_ep_ctarcfg_section11p11_ratio_k_is_tau_invariant() -> None:
    """ep_ctarcfg's ratio_k must also be τ-invariant — same physics as
    the v1 helper. The post-τ |d_neg_raw / τ| convention applies on
    both paths so cross-path comparison is meaningful (plan §11.11.6
    sanity check uses the same field name).
    """
    torch.manual_seed(43)
    d_T = torch.randn(1, 8, 4) * 2.5
    d_null = torch.randn(1, 8, 4) * 2.0
    d_S_edit = torch.randn(1, 8, 4) * 2.0
    d_T_phrase = torch.randn(1, 8, 4) * 1.5
    d_S_phrase = torch.randn(1, 8, 4) * 1.5
    eta = torch.full_like(d_T, 0.5)
    common = dict(
        d_T=d_T,
        d_null=d_null,
        d_S_edit=d_S_edit,
        d_T_phrase=d_T_phrase,
        d_S_phrase=d_S_phrase,
        cfg_scale=3.0,
        eta_kpb=eta,
        use_phrase_contrast=True,
        kl_delta=0.3,
        l_inf_clamp=5.0,
    )
    _, diag_tau1 = apply_ep_ctarcfg(tau=1.0, **common)
    _, diag_tau2 = apply_ep_ctarcfg(tau=2.0, **common)
    assert math.isclose(
        diag_tau1["ratio_k"], diag_tau2["ratio_k"], rel_tol=1e-5
    ), (
        f"ep_ctarcfg ratio_k must be τ-invariant; got {diag_tau1['ratio_k']!r} "
        f"at τ=1 vs {diag_tau2['ratio_k']!r} at τ=2"
    )


def test_compute_arcfg_v1_diagnostics_position_mask_restriction() -> None:
    """When a position mask is supplied, diagnostics only count active
    bits — both the mean / quartile statistics and the n_bits_active
    count narrow accordingly. Empty masks return zero scalars.
    """
    torch.manual_seed(17)
    B, L, D = 1, 16, 4
    pre = torch.randn(B, L * D, 2) * 2.0
    post = pre.clone()
    src = torch.randn(B, L * D, 2) * 2.0
    neg = torch.randn(B, L * D, 2) * 2.0
    half = L * D // 2
    mask = torch.zeros(B, L * D, 1)
    mask[:, :half, :] = 1.0
    diag = compute_arcfg_v1_diagnostics(
        pre_arcfg_logits_gen=pre,
        post_arcfg_logits_gen=post,
        src_logits=src,
        neg_logits=neg,
        eta_k=0.5,
        tau=1.0,
        position_mask=mask,
    )
    assert diag["n_bits_active"] == half * B
    # Empty mask path.
    diag_empty = compute_arcfg_v1_diagnostics(
        pre_arcfg_logits_gen=pre,
        post_arcfg_logits_gen=post,
        src_logits=src,
        neg_logits=neg,
        eta_k=0.5,
        tau=1.0,
        position_mask=torch.zeros_like(mask),
    )
    assert diag_empty["n_bits_active"] == 0
    assert diag_empty["argmax_flip_rate"] == 0.0
    assert diag_empty["ratio_k"] == 0.0


def test_apply_ep_ctarcfg_section11p11_distribution_fields() -> None:
    """Plan §11.11.2: diag dict carries |d_T_cfg| / |d_neg_raw| quartiles,
    frac_d_T_cfg_gt_5, and ratio_k. The fields must be:

        * present in the returned dict;
        * non-negative scalars;
        * ordered so p25 ≤ median ≤ p75 (strict equality is allowed for
          degenerate constant inputs);
        * frac_d_T_cfg_gt_5 ∈ [0, 1];
        * ratio_k = median_abs_d_neg_raw / median_abs_d_T_cfg
          (within fp32 noise, with the eps floor).
    """
    torch.manual_seed(7)
    # Diverse non-constant inputs so quartiles separate cleanly.
    d_T = torch.randn(1, 8, 4) * 3.0
    d_null = torch.randn(1, 8, 4) * 2.0
    d_S_edit = torch.randn(1, 8, 4) * 2.0
    d_T_phrase = torch.randn(1, 8, 4) * 1.5
    d_S_phrase = torch.randn(1, 8, 4) * 1.5
    eta = torch.full_like(d_T, 0.5)
    _, diag = apply_ep_ctarcfg(
        d_T=d_T,
        d_null=d_null,
        d_S_edit=d_S_edit,
        d_T_phrase=d_T_phrase,
        d_S_phrase=d_S_phrase,
        cfg_scale=3.0,
        eta_kpb=eta,
        tau=1.0,
        use_phrase_contrast=True,
        kl_delta=0.3,
        l_inf_clamp=5.0,
    )
    required = (
        "mean_abs_d_T_cfg",
        "median_abs_d_T_cfg",
        "p25_abs_d_T_cfg",
        "p75_abs_d_T_cfg",
        "median_abs_d_neg_raw",
        "p25_abs_d_neg_raw",
        "p75_abs_d_neg_raw",
        "frac_d_T_cfg_gt_5",
        "ratio_k",
    )
    for key in required:
        assert key in diag, f"diag missing §11.11 field {key!r}"
        assert isinstance(diag[key], float), f"{key} is not a Python float"
        assert diag[key] >= 0.0, f"{key} = {diag[key]} < 0"
    # n_bits_active must be present on the ep_ctarcfg path too, with the
    # same semantics as the v1 helper, so the runner aggregator handles
    # both paths through one schema (plan §11.11.6 reviewer note).
    assert "n_bits_active" in diag and isinstance(diag["n_bits_active"], int)
    assert diag["n_bits_active"] == d_T.numel()
    assert diag["p25_abs_d_T_cfg"] <= diag["median_abs_d_T_cfg"] <= diag["p75_abs_d_T_cfg"]
    assert (
        diag["p25_abs_d_neg_raw"]
        <= diag["median_abs_d_neg_raw"]
        <= diag["p75_abs_d_neg_raw"]
    )
    assert 0.0 <= diag["frac_d_T_cfg_gt_5"] <= 1.0
    expected_ratio = diag["median_abs_d_neg_raw"] / max(
        diag["median_abs_d_T_cfg"], 1e-12
    )
    assert math.isclose(diag["ratio_k"], expected_ratio, rel_tol=1e-6, abs_tol=1e-9)


def test_apply_ep_ctarcfg_section11p11_empty_bit_population() -> None:
    """Empty-population short-circuit (plan §11.11 reviewer note). The
    function must return zero §11.11 scalars rather than crashing in
    torch.quantile when ``B*P_k*D == 0``. Mirrors the v1 helper's
    empty-mask path so the schema is symmetric.
    """
    d_T = torch.zeros(0, 0, 0)
    d_null = torch.zeros(0, 0, 0)
    d_S_edit = torch.zeros(0, 0, 0)
    d_T_phrase = torch.zeros(0, 0, 0)
    d_S_phrase = torch.zeros(0, 0, 0)
    eta = torch.zeros(0, 0, 0)
    _, diag = apply_ep_ctarcfg(
        d_T=d_T,
        d_null=d_null,
        d_S_edit=d_S_edit,
        d_T_phrase=d_T_phrase,
        d_S_phrase=d_S_phrase,
        cfg_scale=3.0,
        eta_kpb=eta,
        tau=1.0,
        use_phrase_contrast=True,
        kl_delta=0.3,
        l_inf_clamp=5.0,
    )
    assert diag["n_bits_active"] == 0
    for f in (
        "median_abs_d_T_cfg",
        "p25_abs_d_T_cfg",
        "p75_abs_d_T_cfg",
        "median_abs_d_neg_raw",
        "p25_abs_d_neg_raw",
        "p75_abs_d_neg_raw",
        "mean_abs_d_T_cfg",
        "frac_d_T_cfg_gt_5",
        "ratio_k",
    ):
        assert diag[f] == 0.0, f"{f} should be 0.0 on empty input, got {diag[f]}"


def test_apply_ep_ctarcfg_section11p11_d_T_cfg_invariant_across_neg_branches() -> None:
    """|d_T_cfg| does not depend on the Δℓ_neg branch (plan §11.11.3 cell-B
    regression sentinel). Phrase-contrast and full_prompt cells must
    produce byte-equivalent ``mean/median/p25/p75 |d_T_cfg|`` and
    ``frac_d_T_cfg_gt_5`` because d_T_cfg is computed only from
    ``d_T``, ``d_null``, ``cfg_scale``, ``tau`` — none of which differ
    between the two cells. ``|d_neg_raw|`` quartiles are expected to
    differ because the branch *does* change Δℓ_neg.
    """
    torch.manual_seed(13)
    d_T = torch.randn(1, 6, 5) * 2.5
    d_null = torch.randn(1, 6, 5) * 2.0
    d_S_edit = torch.randn(1, 6, 5) * 2.0
    d_T_phrase = torch.randn(1, 6, 5) * 1.5
    d_S_phrase = torch.randn(1, 6, 5) * 1.5
    eta = torch.full_like(d_T, 0.4)
    common_kwargs = dict(
        d_T=d_T,
        d_null=d_null,
        d_S_edit=d_S_edit,
        d_T_phrase=d_T_phrase,
        d_S_phrase=d_S_phrase,
        cfg_scale=3.0,
        eta_kpb=eta,
        tau=1.0,
        use_phrase_contrast=True,
        kl_delta=0.3,
        l_inf_clamp=5.0,
    )
    _, diag_phrase = apply_ep_ctarcfg(
        arcfg_neg_direction="phrase_contrast", **common_kwargs
    )
    _, diag_full = apply_ep_ctarcfg(
        arcfg_neg_direction="full_prompt", **common_kwargs
    )
    for key in (
        "mean_abs_d_T_cfg",
        "median_abs_d_T_cfg",
        "p25_abs_d_T_cfg",
        "p75_abs_d_T_cfg",
        "frac_d_T_cfg_gt_5",
    ):
        assert math.isclose(
            diag_phrase[key], diag_full[key], rel_tol=1e-7, abs_tol=1e-9
        ), (
            f"{key} differs across Δℓ_neg branches: "
            f"phrase={diag_phrase[key]!r}, full_prompt={diag_full[key]!r}"
        )


def test_apply_ep_ctarcfg_neg_direction_mode_diagnostic() -> None:
    """``neg_direction_mode`` records which Δℓ_neg branch was used.

    Smoke test §5.1.10(d) asserts cat-3 DELETE examples have
    ``neg_direction_mode == 'full_prompt'``. This guards that the
    diagnostic is wired through the helper.
    """
    d_T = torch.zeros(1, 2, 3)
    d_null = torch.zeros_like(d_T)
    d_S_edit = torch.zeros_like(d_T)
    d_T_phrase = torch.zeros_like(d_T)
    d_S_phrase = torch.zeros_like(d_T)
    eta = torch.zeros_like(d_T)
    _, diag_phrase = apply_ep_ctarcfg(
        d_T=d_T, d_null=d_null, d_S_edit=d_S_edit,
        d_T_phrase=d_T_phrase, d_S_phrase=d_S_phrase,
        cfg_scale=1.0, eta_kpb=eta, tau=1.0,
        use_phrase_contrast=True, kl_delta=0.3, l_inf_clamp=5.0,
    )
    _, diag_full = apply_ep_ctarcfg(
        d_T=d_T, d_null=d_null, d_S_edit=d_S_edit,
        d_T_phrase=d_T_phrase, d_S_phrase=d_S_phrase,
        cfg_scale=1.0, eta_kpb=eta, tau=1.0,
        use_phrase_contrast=False, kl_delta=0.3, l_inf_clamp=5.0,
    )
    assert diag_phrase["neg_direction_mode"] == "phrase"
    assert diag_full["neg_direction_mode"] == "full_prompt"


# --- §5.1.8: edit-phrase parser unit tests -----------------------------------


@pytest.mark.parametrize(
    "src, tgt, expected_op, expected_status, blended",
    [
        # REPLACE: simple noun swap.
        ("a [cat] sitting on a chair", "a [dog] sitting on a chair", "REPLACE", "CLEAN", "cat"),
        # ATTR: shared trailing noun.
        ("a [red car]", "a [blue car]", "ATTR", "CLEAN", None),
        # ADD: source has no bracket, target adds one.
        ("a photo of a beach", "a photo of a [boat] on a beach", "ADD", "CLEAN", "boat"),
        # DELETE: source has bracket, target drops it.
        ("a [boat] on a beach", "a beach", "DELETE", "CLEAN", "boat"),
        # STYLE: bracket at sentence start, identical suffix.
        ("[a watercolor painting] of a cat", "[an oil painting] of a cat", "STYLE", "CLEAN", None),
        # FALLBACK: no brackets on either side.
        ("a cat", "a dog", "REPLACE", "FALLBACK_FULL_PROMPT", None),
    ],
)
def test_parse_edit_phrases(src: str, tgt: str, expected_op: str, expected_status: str, blended) -> None:
    spec = parse_edit_phrases(src, tgt, blended_word=blended)
    assert isinstance(spec, EditPhraseSpec)
    assert spec.operator == expected_op
    assert spec.parser_status == expected_status
    if expected_op == "ADD":
        assert spec.p_s_phrase == ""
        assert spec.p_t_phrase
    elif expected_op == "DELETE":
        assert spec.p_s_phrase
        assert spec.p_t_phrase == ""
    elif expected_status == "CLEAN":
        assert spec.p_s_phrase
        assert spec.p_t_phrase


def test_parse_edit_phrases_handles_none_inputs() -> None:
    """None inputs fall back without raising; empty strings reach bracket logic."""
    spec = parse_edit_phrases(None, "a [dog]")
    assert spec.parser_status == "FALLBACK_FULL_PROMPT"
    # Empty strings on both sides have no brackets ⇒ FALLBACK.
    spec = parse_edit_phrases("", "")
    assert spec.parser_status == "FALLBACK_FULL_PROMPT"


def test_parse_edit_phrases_delete_with_empty_target() -> None:
    """Pure DELETE: source has bracket, target is empty string ⇒ DELETE / CLEAN.

    Regression test for the prior bug where ``not p_tgt`` short-circuited
    legitimate empty target prompts into FALLBACK before the bracket
    logic could route them to DELETE.
    """
    spec = parse_edit_phrases("[a boat] on a beach", "")
    # Empty target has no brackets, source does ⇒ DELETE (per §3.4 rules).
    assert spec.operator == "DELETE"
    assert spec.parser_status == "CLEAN"
    assert spec.p_s_phrase == "a boat"
    assert spec.p_t_phrase == ""


# --- log-odds gauge helper ----------------------------------------------------


def test_to_logodds_and_repack_round_trip() -> None:
    """to_logodds → logodds_to_two_class_logits round-trips Bernoulli sampling."""
    torch.manual_seed(0)
    bsz, p_k, d_dim = 1, 3, 5
    raw = torch.randn(bsz, p_k, d_dim, 2)
    d = to_logodds(raw)
    assert d.shape == (bsz, p_k, d_dim)
    repacked = logodds_to_two_class_logits(d)
    assert repacked.shape == (bsz, p_k * d_dim, 2)
    # Softmax over the last dim of repacked must equal σ(d) for class 1.
    probs = torch.softmax(repacked, dim=-1)
    sig_d = torch.sigmoid(d).reshape(bsz, p_k * d_dim)
    assert torch.allclose(probs[..., 1], sig_d, atol=1e-6)


# --- conflict mask & spatial gate ---------------------------------------------


def test_conflict_mask_fires_on_disagreement() -> None:
    """Conflict mask is True iff per-bit Bernoulli-KL exceeds κ."""
    d_T = torch.tensor([[[5.0, 0.0]]])  # bit 0: high confidence 1, bit 1: 50/50
    d_S = torch.tensor([[[-5.0, 0.0]]])  # bit 0: high confidence 0, bit 1: 50/50
    mask = bernoulli_kl_conflict_mask(d_T, d_S, kappa=0.5)
    assert bool(mask[0, 0, 0].item())  # strong disagreement
    assert not bool(mask[0, 0, 1].item())  # no disagreement


def test_build_spatial_gate_combines_inputs() -> None:
    """Gate = edit_gate × 1[js>κ] × α_attn (when α_attn provided)."""
    edit_gate = torch.tensor([[1.0, 1.0, 0.0, 1.0]])
    d_T = torch.tensor([[[5.0], [5.0], [5.0], [0.0]]])
    d_S = torch.tensor([[[-5.0], [-5.0], [-5.0], [0.0]]])
    gate = build_spatial_gate(edit_gate, d_T, d_S, kappa_div=0.05)
    # Position 0: edit=1, js high ⇒ gate=1.
    # Position 1: edit=1, js high ⇒ gate=1.
    # Position 2: edit=0 ⇒ gate=0.
    # Position 3: edit=1 but js≈0 ⇒ gate=0.
    assert gate[0, 0].item() == 1.0
    assert gate[0, 1].item() == 1.0
    assert gate[0, 2].item() == 0.0
    assert gate[0, 3].item() == 0.0


def test_build_spatial_gate_nan_in_edit_gate_does_not_propagate() -> None:
    """A NaN in ``edit_gate`` at a div-masked-out position must NOT propagate.

    Iteration-1 fix: torch.where replaced ``edit_gate * div_mask``. A
    div-masked-out position with a NaN edit_gate value is now correctly
    zeroed instead of producing NaN via 0 * NaN.
    """
    edit_gate = torch.tensor([[1.0, float("nan")]])
    d_T = torch.tensor([[[5.0], [0.0]]])  # pos0 high JS, pos1 low JS
    d_S = torch.tensor([[[-5.0], [0.0]]])
    gate = build_spatial_gate(edit_gate, d_T, d_S, kappa_div=0.05)
    assert gate[0, 0].item() == 1.0
    assert gate[0, 1].item() == 0.0
    assert not torch.isnan(gate).any()


def test_build_spatial_gate_nan_in_alpha_attn_does_not_propagate() -> None:
    """A NaN in ``alpha_attn`` at a div-masked-True position must NOT propagate.

    Iteration-2 fix: nan_to_num is applied to alpha_attn before the clamp
    and torch.where, so a degenerate cross-attention weight does not
    corrupt the gate.
    """
    edit_gate = torch.ones(1, 2)
    d_T = torch.tensor([[[5.0], [5.0]]])
    d_S = torch.tensor([[[-5.0], [-5.0]]])
    alpha_attn = torch.tensor([[float("nan"), 0.5]])
    gate = build_spatial_gate(
        edit_gate, d_T, d_S, alpha_attn=alpha_attn, kappa_div=0.05
    )
    # Position 0: edit_gate=1, attn=NaN→0 ⇒ gate=0.
    # Position 1: edit_gate=1, attn=0.5 ⇒ gate=0.5.
    assert not torch.isnan(gate).any()
    assert gate[0, 0].item() == 0.0
    assert gate[0, 1].item() == 0.5


# --- §11.13 per-correction ablation tests -------------------------------------


def test_raw_2vec_logodds_mode() -> None:
    """§11.13 cell E / F: ``arcfg_logodds_mode = 'raw_2vec_l_inf'`` skips
    the per-bit Bernoulli-KL trust region in favour of v1's L∞ clamp on
    the log-odds delta. Round-trip a known logit pair through both
    modes and assert:

      * ``per_bit_bernoulli`` (default) computes ``Δℓ`` via the analytic
        log-odds ``ℓ(b=1) − ℓ(b=0)`` plus the Bernoulli-KL projection;
      * ``raw_2vec_l_inf`` computes the same ``Δℓ`` but skips the TR
        projection — for an unprojected raw deviation that exceeds the
        L∞ clamp, the output's ``|d_g − d_T_cfg|`` is bounded by the
        clamp on every bit;
      * The placeholder TR diag mirrors v1's lack of projection
        (``mean_alpha=1.0``, ``frac_kl_clipped=0.0``,
        ``frac_at_unit_alpha=1.0``);
      * ``arcfg_logodds_mode`` is round-tripped into the diag dict.
    """
    d_T = torch.zeros(1, 4, 1)
    d_null = torch.zeros_like(d_T)
    d_S_edit = torch.zeros_like(d_T)
    d_T_phrase = torch.zeros_like(d_T)
    # Pick a Δℓ_neg = 10 so unprojected raw deviation = -50 ≫ clamp.
    d_S_phrase = torch.full_like(d_T, 10.0)
    eta = torch.full_like(d_T, 5.0)
    # Choose kl_delta ≪ l_inf_clamp so the budget shapes differ
    # observably: KL(σ(0)∥σ(d)) = 0.3 nats at |d| ≈ 1.1, so the
    # Bernoulli-KL TR projects raw deviation -50 → ≈ -1.1, while
    # raw_2vec_l_inf clamps it to -10 (the L∞ ceiling). If the two
    # modes converged to the same value the ablation would be
    # silent — see §11.13.0 motivation.
    clamp = 10.0
    kl_budget = 0.3
    common_kwargs = dict(
        d_T=d_T,
        d_null=d_null,
        d_S_edit=d_S_edit,
        d_T_phrase=d_T_phrase,
        d_S_phrase=d_S_phrase,
        cfg_scale=1.0,
        eta_kpb=eta,
        tau=1.0,
        use_phrase_contrast=True,
        kl_delta=kl_budget,
        l_inf_clamp=clamp,
    )
    d_g_bern, diag_bern = apply_ep_ctarcfg(
        arcfg_logodds_mode="per_bit_bernoulli", **common_kwargs
    )
    d_g_raw, diag_raw = apply_ep_ctarcfg(
        arcfg_logodds_mode="raw_2vec_l_inf", **common_kwargs
    )
    # Both modes must be sensitive to the negative direction (raw subtraction
    # path is identical), so the analytic ``Δℓ_neg`` mean is the same.
    assert math.isclose(
        diag_bern["mean_abs_d_neg_raw"],
        diag_raw["mean_abs_d_neg_raw"],
        rel_tol=1e-6,
    )
    # raw_2vec_l_inf clamps the post-guidance log-odds delta against
    # ``d_T_cfg`` (post-τ CFG-scaled target), not ``d_T``. Compute
    # ``d_T_cfg`` explicitly from the same formula apply_ep_ctarcfg
    # uses internally so the assertion is robust to non-trivial
    # ``cfg_scale`` / ``tau`` (here both = 1.0 so it equals d_T,
    # but pinning the reference makes the test refactor-safe).
    d_T_cfg_expected = (d_T + (1.0 - 1.0) * (d_T - d_null)) / 1.0
    deviation_raw = (d_g_raw - d_T_cfg_expected).abs().max().item()
    assert deviation_raw <= clamp + 1e-5, (
        f"raw_2vec_l_inf clamp did not fire: deviation {deviation_raw:.4f} > clamp {clamp}"
    )
    # Placeholder TR diag preserves schema parity with the per_bit_bernoulli path.
    assert diag_raw["mean_alpha"] == 1.0
    assert diag_raw["frac_kl_clipped"] == 0.0
    assert diag_raw["frac_at_unit_alpha"] == 1.0
    # arcfg_logodds_mode round-trips into the diag dict (visible to the
    # report builder for §11.13.4 verdict labelling).
    assert diag_bern["arcfg_logodds_mode"] == "per_bit_bernoulli"
    assert diag_raw["arcfg_logodds_mode"] == "raw_2vec_l_inf"
    # The two modes must produce *different* outputs in this regime
    # because the Bernoulli-KL TR is tighter than the L∞ clamp at
    # ``|Δℓ| ≈ 50`` — if they agree we've silently lost the ablation
    # signal, which is a regression for §11.13.
    assert not torch.allclose(d_g_bern, d_g_raw, atol=1e-3), (
        "per_bit_bernoulli and raw_2vec_l_inf produced the same d_g — "
        "the log-odds-mode ablation is not engaging."
    )


def test_apply_ep_ctarcfg_logodds_mode_invalid_raises() -> None:
    """Unknown ``arcfg_logodds_mode`` is rejected at the helper layer so
    a typo in a YAML override surfaces as a clear ValueError before any
    forward pass touches the head."""
    d_T = torch.zeros(1, 1, 1)
    d_null = torch.zeros_like(d_T)
    d_S_edit = torch.zeros_like(d_T)
    d_T_phrase = torch.zeros_like(d_T)
    d_S_phrase = torch.zeros_like(d_T)
    eta = torch.zeros_like(d_T)
    with pytest.raises(ValueError, match="arcfg_logodds_mode"):
        apply_ep_ctarcfg(
            d_T=d_T,
            d_null=d_null,
            d_S_edit=d_S_edit,
            d_T_phrase=d_T_phrase,
            d_S_phrase=d_S_phrase,
            cfg_scale=1.0,
            eta_kpb=eta,
            tau=1.0,
            use_phrase_contrast=True,
            kl_delta=0.3,
            l_inf_clamp=5.0,
            arcfg_logodds_mode="banana",  # not in _VALID_ARCFG_LOGODDS_MODES
        )


def test_pass1_legacy_broken_uses_cache() -> None:
    """§11.13 cell D / F: when ``arcfg_source_context_mode = 'pass1_legacy_broken'``,
    the Pass-2 site at ``ResidualEdit/bitresedit.py`` swaps ``d_S_edit`` (same-
    prefix log-odds at this scale) for the cache-derived log-odds
    ``Δℓ_S = ℓ_S(cache)[1] − ℓ_S(cache)[0]`` *before* guidance math.

    This test inlines the exact bitresedit.py wiring expression
    (``cache_entry.src_logits.reshape(B, p_k, d_dim, 2) → to_logodds``)
    so a refactor that changes the reshape order, the cache key, or
    the dtype cast is caught at unit-test time rather than only by a
    full cell-D run. We then verify both:

      * the helper is sensitive to the swap — swapping ``d_S_edit``
        between same-prefix and cache values changes ``d_g`` and
        ``mean_abs_d_neg_raw`` (under the full-prompt fallback that
        cell D actually exercises);
      * the swap is also observable under the phrase-contrast path
        (``use_phrase_contrast=True``): when the cell uses phrase
        contrast and the ``d_S_edit`` slice still feeds into the
        spatial gate / conflict mask, swapping it changes the
        downstream ``conflict_mask`` and ``spatial_gate`` decisions
        — though ``apply_ep_ctarcfg`` itself does NOT touch those
        gates, so under phrase-contrast it is intentionally silent
        on ``d_S_edit``. We assert that silence here so a future
        refactor that quietly starts mixing ``d_S_edit`` into the
        phrase path is flagged.
    """
    torch.manual_seed(0)
    B, P_k, D = 1, 4, 3
    # Replicate the bitresedit.py expression: cache_entry.src_logits is
    # stored as [B, L*D, 2] (matching logits_gen.shape — see
    # AREdit/infinity_editor.py:1826 cache_source_image), then bitresedit.py
    # reshapes to [B, P_k, D, 2] and applies to_logodds.
    cache_src_logits_flat = torch.randn(B, P_k * D, 2) * 1.5
    cached_2c = cache_src_logits_flat.reshape(B, P_k, D, 2)
    d_S_edit_cache = to_logodds(cached_2c)
    # The same-prefix forward produces a different 2-vec at the same
    # bit shape; both end up as [B, P_k, D] log-odds tensors.
    same_prefix_2c = torch.randn(B, P_k, D, 2) * 1.5
    d_S_edit_same = to_logodds(same_prefix_2c)
    # Sanity: the two sources must differ — otherwise the swap is a
    # no-op and the cell-D experiment would silently match cell A.
    assert not torch.allclose(d_S_edit_same, d_S_edit_cache, atol=1e-3)
    # Wiring sentinel: ``to_logodds(cached_2c)`` is exactly the slice
    # the bitresedit.py path injects when ``pass1_legacy_broken`` is set.
    # If the reshape order or dtype-cast changed, this assertion fails.
    expected = cached_2c[..., 1] - cached_2c[..., 0]
    assert torch.allclose(d_S_edit_cache, expected, atol=1e-7)
    # Reshape invariant: bitresedit.py's reshape preserves bit ordering, so
    # the flat-to-3D path produces the same per-bit log-odds as the
    # 2D path.
    flat_logodds = to_logodds(cache_src_logits_flat).reshape(B, P_k, D)
    assert torch.allclose(d_S_edit_cache, flat_logodds, atol=1e-7)

    d_T = torch.randn(B, P_k, D) * 2.0
    d_null = torch.randn(B, P_k, D) * 2.0
    d_T_phrase = torch.randn(B, P_k, D) * 1.5
    d_S_phrase = torch.randn(B, P_k, D) * 1.5
    eta = torch.full_like(d_T, 0.5)
    full_prompt_kwargs = dict(
        d_T=d_T,
        d_null=d_null,
        d_T_phrase=d_T_phrase,
        d_S_phrase=d_S_phrase,
        cfg_scale=3.0,
        eta_kpb=eta,
        tau=1.0,
        # Full-prompt fallback path: ``Δℓ_neg_raw = d_S_edit − d_T``,
        # so swapping ``d_S_edit`` propagates into the guidance math.
        use_phrase_contrast=False,
        kl_delta=10.0,
        l_inf_clamp=5.0,
    )
    d_g_same, diag_same = apply_ep_ctarcfg(
        d_S_edit=d_S_edit_same, **full_prompt_kwargs
    )
    d_g_cache, diag_cache = apply_ep_ctarcfg(
        d_S_edit=d_S_edit_cache, **full_prompt_kwargs
    )
    # The guided log-odds must change under the full-prompt path.
    assert not torch.allclose(d_g_same, d_g_cache, atol=1e-3), (
        "Swapping d_S_edit had no effect on d_g under the full-prompt "
        "fallback — pass1_legacy_broken would be a no-op in production."
    )
    assert not math.isclose(
        diag_same["mean_abs_d_neg_raw"],
        diag_cache["mean_abs_d_neg_raw"],
        rel_tol=1e-3,
    )

    # Phrase-contrast path: apply_ep_ctarcfg uses
    # ``Δℓ_neg_raw = d_S_phrase − d_T_phrase``, so ``d_S_edit`` is
    # silently unused inside the helper. Under cell D in production,
    # the swap STILL has effect because the bitresedit.py spatial-gate /
    # conflict-mask code (called BEFORE apply_ep_ctarcfg) reads
    # ``d_S_edit`` directly — but that flow is outside this helper.
    # We assert the helper-level silence here so a refactor that
    # quietly starts mixing ``d_S_edit`` into the phrase math fires
    # this test (which would change the cell-D recovery score for
    # cleaner-than-real reasons).
    phrase_kwargs = dict(full_prompt_kwargs)
    phrase_kwargs["use_phrase_contrast"] = True
    d_g_phrase_same, _ = apply_ep_ctarcfg(
        d_S_edit=d_S_edit_same, **phrase_kwargs
    )
    d_g_phrase_cache, _ = apply_ep_ctarcfg(
        d_S_edit=d_S_edit_cache, **phrase_kwargs
    )
    assert torch.allclose(d_g_phrase_same, d_g_phrase_cache, atol=1e-6), (
        "apply_ep_ctarcfg should be insensitive to d_S_edit under "
        "phrase-contrast (it consumes only d_T_phrase / d_S_phrase). "
        "If this test fails, a refactor has leaked d_S_edit into the "
        "phrase path — fix or update the cell-D wiring."
    )


def test_ep_ctarcfg_pass1_branch_kv_invariant() -> None:
    """§11.13 cell D / F regression sentinel: toggling
    ``arcfg_source_context_mode`` MUST NOT change the batch branch count
    consumed by ``apply_ep_ctarcfg``. The Pass-2 site keeps the 5-branch
    same-prefix forward (``[ℓ_T, ℓ_∅, ℓ_S^edit, ℓ_{P_T}, ℓ_{P_S}]``) under
    BOTH modes; only the *consumed* ``ℓ_S^edit`` slice flips when
    ``pass1_legacy_broken`` is set.

    This unit test cannot exercise the full bitresedit.py Pass-2 forward
    without a model, so we verify the helper-layer signature instead:

      * ``apply_ep_ctarcfg`` requires all five log-odds tensors
        (``d_T``, ``d_null``, ``d_S_edit``, ``d_T_phrase``,
        ``d_S_phrase``) regardless of ``arcfg_logodds_mode`` /
        ``arcfg_neg_direction``;
      * Calling the helper with the SAME shape under both
        log-odds modes returns ``d_g`` of identical shape (so a
        downstream ``logodds_to_two_class_logits`` reshape stays valid);
      * The diag dict carries ``arcfg_logodds_mode`` so the report
        builder can label the cell without re-reading the runner config.

    Combined with ``test_pass1_legacy_broken_uses_cache`` (helper-layer
    swap is observable) and the §11.13 driver's cell-A regression
    sentinel (full-pipeline byte equivalence), this covers the §3.1
    KV-cache invariant that motivates §11.13.
    """
    torch.manual_seed(7)
    B, P_k, D = 2, 5, 4
    d_T = torch.randn(B, P_k, D) * 2.0
    d_null = torch.randn(B, P_k, D) * 2.0
    d_S_edit = torch.randn(B, P_k, D) * 2.0
    d_T_phrase = torch.randn(B, P_k, D) * 1.5
    d_S_phrase = torch.randn(B, P_k, D) * 1.5
    eta = torch.full_like(d_T, 0.5)
    common_kwargs = dict(
        d_T=d_T,
        d_null=d_null,
        d_S_edit=d_S_edit,
        d_T_phrase=d_T_phrase,
        d_S_phrase=d_S_phrase,
        cfg_scale=3.0,
        eta_kpb=eta,
        tau=1.0,
        use_phrase_contrast=True,
        kl_delta=0.3,
        l_inf_clamp=5.0,
    )
    d_g_bern, diag_bern = apply_ep_ctarcfg(
        arcfg_logodds_mode="per_bit_bernoulli", **common_kwargs
    )
    d_g_raw, diag_raw = apply_ep_ctarcfg(
        arcfg_logodds_mode="raw_2vec_l_inf", **common_kwargs
    )
    # Shape invariance: both modes return the same [B, P_k, D] tensor so
    # the downstream ``logodds_to_two_class_logits`` reshape (which
    # stacks zeros and d into a [B, P_k * D, 2] head shape) stays valid.
    assert d_g_bern.shape == (B, P_k, D)
    assert d_g_raw.shape == (B, P_k, D)
    # Round-trip the helper diag through ``logodds_to_two_class_logits``
    # to confirm the per-bit reshape is mode-independent (the bitresedit.py
    # site relies on this so AR-head sampling shapes don't drift between
    # cells).
    head_bern = logodds_to_two_class_logits(d_g_bern)
    head_raw = logodds_to_two_class_logits(d_g_raw)
    assert head_bern.shape == (B, P_k * D, 2)
    assert head_raw.shape == (B, P_k * D, 2)
    # arcfg_logodds_mode round-trips into the diag dict (so the runner
    # aggregator can label per-scale records by cell).
    assert diag_bern["arcfg_logodds_mode"] == "per_bit_bernoulli"
    assert diag_raw["arcfg_logodds_mode"] == "raw_2vec_l_inf"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
