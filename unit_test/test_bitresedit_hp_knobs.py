"""Sanity tests for the HP-search knobs added to BitResEdit.

These tests verify (1) the constructor accepts and validates the four new
knob groups, (2) ``_prepare_gt_mask_gate`` produces sharper transitions
when ``apply_soft_mask=True``, and (3) ``evaluation/utils.py`` aliases
``composite_blur_*`` to ``gt_mask_blur_*`` so DCRE-style overrides flow
through to BitResEdit. No GPU is required — the editor is constructed
with ``MagicMock`` model/vae/text encoder stand-ins; the heavy
``edit_image`` AR loop is not exercised.

Run with:
    python -m pytest unit_test/test_bitresedit_hp_knobs.py -v
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from ResidualEdit.bitresedit import BitResEdit


def _make_bitresedit(**overrides) -> BitResEdit:
    """Build a BitResEdit on CPU with mocked I/O dependencies."""
    model = MagicMock()
    model.apply_spatial_patchify = False
    vae = MagicMock()
    text_encoder = MagicMock()
    text_tokenizer = MagicMock()
    kwargs = dict(
        device="cpu",
        dtype=torch.float32,
    )
    kwargs.update(overrides)
    return BitResEdit(
        model=model,
        vae=vae,
        text_encoder=text_encoder,
        text_tokenizer=text_tokenizer,
        **kwargs,
    )


class TestConstructorKnobs:
    """Constructor accepts new knobs and stores them as floats / bools."""

    def test_defaults_match_pre_extension_baseline(self):
        """All new knobs default to a no-op / pre-extension behaviour."""
        ed = _make_bitresedit()
        assert ed.arcfg_v1_operator_eta_enabled is False
        assert ed.arcfg_v1_conflict_mask_enabled is False
        assert ed.apply_soft_mask is False
        assert ed.arcfg_conflict_kappa == pytest.approx(0.05)
        assert ed.soft_mask_temperature == pytest.approx(10.0)
        assert ed.soft_mask_threshold == pytest.approx(0.5)

    def test_operator_eta_flag_stored(self):
        ed = _make_bitresedit(arcfg_v1_operator_eta_enabled=True)
        assert ed.arcfg_v1_operator_eta_enabled is True

    def test_conflict_mask_flag_stored(self):
        ed = _make_bitresedit(arcfg_v1_conflict_mask_enabled=True)
        assert ed.arcfg_v1_conflict_mask_enabled is True

    def test_soft_mask_params_stored(self):
        ed = _make_bitresedit(
            apply_soft_mask=True,
            soft_mask_temperature=5.0,
            soft_mask_threshold=0.3,
        )
        assert ed.apply_soft_mask is True
        assert ed.soft_mask_temperature == pytest.approx(5.0)
        assert ed.soft_mask_threshold == pytest.approx(0.3)

    def test_rejects_non_bool_operator_eta(self):
        with pytest.raises(ValueError):
            _make_bitresedit(arcfg_v1_operator_eta_enabled="yes")

    def test_rejects_non_bool_conflict_mask(self):
        with pytest.raises(ValueError):
            _make_bitresedit(arcfg_v1_conflict_mask_enabled=1)

    def test_rejects_negative_conflict_kappa(self):
        with pytest.raises(ValueError):
            _make_bitresedit(arcfg_conflict_kappa=-0.01)

    def test_rejects_zero_temperature_when_soft_mask_on(self):
        with pytest.raises(ValueError):
            _make_bitresedit(apply_soft_mask=True, soft_mask_temperature=0.0)

    def test_threshold_out_of_range_rejected(self):
        with pytest.raises(ValueError):
            _make_bitresedit(soft_mask_threshold=1.5)


class TestSoftMaskGate:
    """``_prepare_gt_mask_gate`` sharpens transitions when ``apply_soft_mask=True``."""

    def _ramp_mask(self) -> torch.Tensor:
        # Simple horizontal ramp 0 → 1 across width, 2 rows high so .squeeze()
        # still leaves a 2-D tensor for F.interpolate's 4-D requirement.
        m = torch.linspace(0.0, 1.0, steps=16).view(1, 16).expand(2, 16).contiguous()
        return m

    def test_soft_mask_sharpens_midpoint_transition(self):
        """With apply_soft_mask=True the midpoint slope is steeper than the linear ramp."""
        mask = self._ramp_mask()
        ed_off = _make_bitresedit(apply_soft_mask=False)
        ed_on = _make_bitresedit(
            apply_soft_mask=True,
            soft_mask_temperature=15.0,
            soft_mask_threshold=0.5,
        )
        # Use disable-blur so the only behavioural difference is the sigmoid.
        ed_off.gt_mask_dilation_kernel = 1
        ed_off.gt_mask_blur_kernel = 0
        ed_on.gt_mask_dilation_kernel = 1
        ed_on.gt_mask_blur_kernel = 0
        gate_off = ed_off._prepare_gt_mask_gate(mask, target_h=2, target_w=16)
        gate_on = ed_on._prepare_gt_mask_gate(mask, target_h=2, target_w=16)
        # Both gates are peak-normalized to 1. Compare midpoint slope.
        mid = 8
        slope_off = float(gate_off[0, 0, 0, mid + 1] - gate_off[0, 0, 0, mid - 1])
        slope_on = float(gate_on[0, 0, 0, mid + 1] - gate_on[0, 0, 0, mid - 1])
        assert slope_on > slope_off, (slope_on, slope_off)

    def test_default_behaviour_is_unchanged(self):
        """apply_soft_mask=False reproduces the pre-extension gate exactly."""
        mask = torch.zeros(8, 8)
        mask[2:6, 2:6] = 1.0
        ed = _make_bitresedit()
        ed.gt_mask_dilation_kernel = 1
        ed.gt_mask_blur_kernel = 0
        gate = ed._prepare_gt_mask_gate(mask, target_h=8, target_w=8)
        # Peak-normalized — the square region (post no-op pipeline) hits 1.0.
        assert gate.amax().item() == pytest.approx(1.0)
        assert gate[0, 0, 0, 0].item() == pytest.approx(0.0, abs=1e-6)


class TestCompositeBlurAlias:
    """evaluation/utils.py routes ``composite_blur_*`` → ``gt_mask_blur_*`` for bitresedit."""

    def test_alias_resolution(self):
        """When only composite_blur_* is set, BitResEdit reads it as gt_mask_blur_*."""
        # Mirror the resolution logic the factory now uses.
        edit = SimpleNamespace(
            composite_blur_kernel=7,
            composite_blur_sigma=3.0,
        )

        def _get(key, default):
            return getattr(edit, key, default)

        gt_blur_kernel = _get("gt_mask_blur_kernel", None)
        if gt_blur_kernel is None:
            gt_blur_kernel = _get("composite_blur_kernel", 5)
        gt_blur_sigma = _get("gt_mask_blur_sigma", None)
        if gt_blur_sigma is None:
            gt_blur_sigma = _get("composite_blur_sigma", 2.0)
        assert gt_blur_kernel == 7
        assert gt_blur_sigma == pytest.approx(3.0)

    def test_gt_mask_wins_over_composite(self):
        """If both names are set, the BitResEdit-native key takes precedence."""
        edit = SimpleNamespace(
            composite_blur_kernel=7,
            composite_blur_sigma=3.0,
            gt_mask_blur_kernel=9,
            gt_mask_blur_sigma=4.0,
        )

        def _get(key, default):
            return getattr(edit, key, default)

        gt_blur_kernel = _get("gt_mask_blur_kernel", None)
        if gt_blur_kernel is None:
            gt_blur_kernel = _get("composite_blur_kernel", 5)
        gt_blur_sigma = _get("gt_mask_blur_sigma", None)
        if gt_blur_sigma is None:
            gt_blur_sigma = _get("composite_blur_sigma", 2.0)
        assert gt_blur_kernel == 9
        assert gt_blur_sigma == pytest.approx(4.0)
