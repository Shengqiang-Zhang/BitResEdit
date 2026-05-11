"""BitResEdit: a self-contained, mask-only BitEdit + ResEdit editor.

BitResEdit is the canonical full BitEdit + ResEdit method (formerly
``v1_x1_x0_x3_forward``). For each generation scale ``k`` it runs a
3-branch encoder forward over the prompt triple ``(target, negative,
source)`` so the source slice ``ℓ_S`` is read from a same-prompt-prefix
forward at every scale (X0 ON), then it converts the per-bit logits to
log-odds and applies source-negative AR-CFG with the negative anchor
swapped to the target (X1 ON):

    Δℓ_neg = ℓ_S − ℓ_T   (X1 ON)
    ℓ_g    = closed-form per-bit Bernoulli-KL trust region applied to
             ℓ_T_cfg − η_k · Δℓ_neg / τ   (X3 ON)

The guided log-odds are sampled with top-k / top-p, decoded into target
codes, upsampled to the final resolution, and combined with the source
codes through the user-provided GT mask using the ResEdit per-scale
gated source-anchored residual:

    c_edit = c_src + g_GT · (c_tgt^k − c_src^k)

This class is intentionally mask-only — the GT mask is REQUIRED. Every
branch the ablation row table does not exercise (probability-divergence
gate, cross-attention mask constraint / composite blending / elastic
gating, MBT-Cluster cube-graph transport, "ResEdit-disabled" sibling,
ep_ctarcfg / ct_arcfg / off AR-CFG modes, X2 / X4a / X4b / X5
forward-ablation knobs, §11.x debug diagnostics, the no-mask code path)
is omitted so this file stays small and easy to read end-to-end. For
ablation rows or no-mask experiments use :class:`DCRE` instead.
"""

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from AREdit.utils import sample_from_logits

from .geocfg_cluster import (
    DEFAULT_OPERATOR_ETA_MULT,
    apply_ep_ctarcfg,
    bernoulli_kl_conflict_mask,
    build_arcfg_position_mask,
    compute_arcfg_eta,
    logodds_to_two_class_logits,
    parse_edit_phrases,
    to_logodds,
)
from .residual_editor import ResidualEditor

# Anneal schedules accepted by :func:`compute_arcfg_eta` — kept as a
# local constant so validation does not import private state from
# ``geocfg_cluster``.
_VALID_ANNEAL_SCHEDULES = ("none", "linear_decay", "cosine_decay")


class BitResEdit(ResidualEditor):
    """BitEdit + ResEdit editor — the canonical BitResEdit method.

    BitResEdit combines source-negative AR-CFG (BitEdit, in per-bit
    Bernoulli log-odds with a closed-form KL trust region) with the
    ResEdit per-scale gated source-anchored code-space residual. The
    spatial gate at every scale is the user-provided GT mask (after a
    fixed dilate → upsample → blur → peak-normalize pipeline), so this
    class refuses to run without a mask.

    The class subclasses :class:`ResidualEditor` to inherit
    :meth:`encode_prompts_to_conditioning` (the merged-batch 3-branch
    text-encoder shim). The model forward, head, KV caching, and source
    caching are inherited from the deeper :class:`InfinityEditor` base.

    Attributes:
        arcfg_eta: Source-negative AR-CFG strength η₀ at scale 0.
        arcfg_eta_anneal_schedule: Per-scale anneal schedule for η_k —
            one of ``"none"``, ``"linear_decay"`` (default), or
            ``"cosine_decay"``. ``linear_decay`` lands η = 0 at the last
            scale, matching the GeoCFG-A1 production setup.
        arcfg_eta_clamp: L∞ clamp on the post-τ guided log-odds delta
            ``|d_g − d_T_cfg|``. Forwarded to :func:`apply_ep_ctarcfg`.
        arcfg_kl_delta: KL trust-region radius for the closed-form
            per-bit Bernoulli-KL projection.
        arcfg_l_inf_clamp: Same as ``arcfg_eta_clamp``; passed through
            to ``apply_ep_ctarcfg`` as ``l_inf_clamp``.
        gt_mask_dilation_kernel: Max-pool dilation kernel for the GT
            mask (set to ≤ 1 to disable). Run BEFORE the upsample so
            small-mask edges grow at their native resolution.
        gt_mask_blur_kernel: Gaussian blur kernel for the GT mask gate.
        gt_mask_blur_sigma: Gaussian blur σ for the GT mask gate.
    """

    def __init__(
        self,
        model,
        vae,
        text_encoder,
        text_tokenizer,
        *,
        arcfg_eta: float = 3.0,
        arcfg_eta_anneal_schedule: str = "linear_decay",
        arcfg_eta_clamp: float = 7.0,
        arcfg_kl_delta: float = 1.0,
        arcfg_l_inf_clamp: float = 7.0,
        arcfg_conflict_kappa: float = 0.05,
        arcfg_v1_operator_eta_enabled: bool = False,
        arcfg_v1_conflict_mask_enabled: bool = False,
        gt_mask_dilation_kernel: int = 9,
        gt_mask_blur_kernel: int = 5,
        gt_mask_blur_sigma: float = 2.0,
        apply_soft_mask: bool = False,
        soft_mask_temperature: float = 10.0,
        soft_mask_threshold: float = 0.5,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        """Initialize BitResEdit.

        Args:
            arcfg_eta: η₀ for source-negative AR-CFG (X1+X3 path). Set
                to 0 to disable AR-CFG entirely; the editor then falls
                back to vanilla logit-level CFG ``ℓ_∅ + s·(ℓ_T − ℓ_∅)``
                for sampling, while the residual still uses the GT mask
                — a useful sanity-check setting.
            arcfg_conflict_kappa: KL threshold (nats) for the X4b
                Bernoulli-KL conflict mask. Only consumed when
                ``arcfg_v1_conflict_mask_enabled`` is True.
            arcfg_v1_operator_eta_enabled: If True, scale η_k by the
                per-operator multiplier from ``DEFAULT_OPERATOR_ETA_MULT``
                (parsed from ``original_prompt_raw`` / ``editing_prompt_raw``
                via :func:`parse_edit_phrases`). On ADD this zeroes η
                entirely (the queued cat-2 / cat-3 regression fix).
            arcfg_v1_conflict_mask_enabled: If True, multiply η at each
                position-bit by ``1[KL(Bern(p_T) ∥ Bern(p_S)) > κ]`` so
                only bits where source/target Bernoullis genuinely
                disagree see AR-CFG (X4b).
            apply_soft_mask: If True, run the post-blur GT-mask gate
                through ``sigmoid(soft_mask_temperature · (m − soft_mask_threshold))``
                before peak-normalization, giving steeper transitions
                than the raw blurred mask. Default False keeps the
                pre-extension behaviour.
            soft_mask_temperature: Sigmoid steepness for ``apply_soft_mask``.
                Must be > 0 when ``apply_soft_mask`` is True.
            soft_mask_threshold: Sigmoid midpoint in ``[0, 1]`` for
                ``apply_soft_mask``.
        """
        super().__init__(
            model=model,
            vae=vae,
            text_encoder=text_encoder,
            text_tokenizer=text_tokenizer,
            device=device,
            dtype=dtype,
        )
        if arcfg_eta < 0:
            raise ValueError(f"arcfg_eta must be non-negative, got {arcfg_eta}")
        if arcfg_eta_anneal_schedule not in _VALID_ANNEAL_SCHEDULES:
            raise ValueError(
                f"arcfg_eta_anneal_schedule must be one of {_VALID_ANNEAL_SCHEDULES}, "
                f"got {arcfg_eta_anneal_schedule!r}"
            )
        if arcfg_eta_clamp < 0:
            raise ValueError(f"arcfg_eta_clamp must be non-negative, got {arcfg_eta_clamp}")
        if arcfg_kl_delta <= 0:
            raise ValueError(f"arcfg_kl_delta must be positive, got {arcfg_kl_delta}")
        if arcfg_l_inf_clamp < 0:
            raise ValueError(f"arcfg_l_inf_clamp must be non-negative, got {arcfg_l_inf_clamp}")
        if arcfg_conflict_kappa < 0:
            raise ValueError(
                f"arcfg_conflict_kappa must be non-negative, got {arcfg_conflict_kappa}"
            )
        if not isinstance(arcfg_v1_operator_eta_enabled, bool):
            raise ValueError(
                "arcfg_v1_operator_eta_enabled must be bool, got "
                f"{type(arcfg_v1_operator_eta_enabled).__name__}"
            )
        if not isinstance(arcfg_v1_conflict_mask_enabled, bool):
            raise ValueError(
                "arcfg_v1_conflict_mask_enabled must be bool, got "
                f"{type(arcfg_v1_conflict_mask_enabled).__name__}"
            )
        if gt_mask_dilation_kernel < 0:
            raise ValueError(
                f"gt_mask_dilation_kernel must be non-negative, got {gt_mask_dilation_kernel}"
            )
        if gt_mask_blur_kernel < 0:
            raise ValueError(
                f"gt_mask_blur_kernel must be non-negative, got {gt_mask_blur_kernel}"
            )
        if gt_mask_blur_sigma < 0:
            raise ValueError(
                f"gt_mask_blur_sigma must be non-negative, got {gt_mask_blur_sigma}"
            )
        if not isinstance(apply_soft_mask, bool):
            raise ValueError(
                f"apply_soft_mask must be bool, got {type(apply_soft_mask).__name__}"
            )
        if apply_soft_mask and soft_mask_temperature <= 0:
            raise ValueError(
                f"soft_mask_temperature must be > 0 when apply_soft_mask=True, got {soft_mask_temperature}"
            )
        if not (0.0 <= soft_mask_threshold <= 1.0):
            raise ValueError(
                f"soft_mask_threshold must be in [0, 1], got {soft_mask_threshold}"
            )

        self.arcfg_eta = float(arcfg_eta)
        self.arcfg_eta_anneal_schedule = arcfg_eta_anneal_schedule
        self.arcfg_eta_clamp = float(arcfg_eta_clamp)
        self.arcfg_kl_delta = float(arcfg_kl_delta)
        self.arcfg_l_inf_clamp = float(arcfg_l_inf_clamp)
        self.arcfg_conflict_kappa = float(arcfg_conflict_kappa)
        self.arcfg_v1_operator_eta_enabled = bool(arcfg_v1_operator_eta_enabled)
        self.arcfg_v1_conflict_mask_enabled = bool(arcfg_v1_conflict_mask_enabled)
        self.gt_mask_dilation_kernel = int(gt_mask_dilation_kernel)
        self.gt_mask_blur_kernel = int(gt_mask_blur_kernel)
        self.gt_mask_blur_sigma = float(gt_mask_blur_sigma)
        self.apply_soft_mask = bool(apply_soft_mask)
        self.soft_mask_temperature = float(soft_mask_temperature)
        self.soft_mask_threshold = float(soft_mask_threshold)

    # ------------------------------------------------------------------
    # Mask helpers — inlined so the file is self-contained.
    # ------------------------------------------------------------------

    @staticmethod
    def _dilate_mask(mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
        """Dilate a binary or soft mask via max pooling (no-op if k ≤ 1)."""
        if kernel_size <= 1:
            return mask
        if kernel_size % 2 == 0:
            kernel_size += 1
        return F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

    @staticmethod
    def _gaussian_blur_mask(mask: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
        """Apply Gaussian blur to a ``[B, 1, H, W]`` mask via depthwise conv."""
        if kernel_size <= 0 or sigma <= 0:
            return mask
        if kernel_size % 2 == 0:
            kernel_size += 1
        coords = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
        gauss_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
        gauss_1d = gauss_1d / gauss_1d.sum()
        gauss_2d = (gauss_1d[:, None] * gauss_1d[None, :]).unsqueeze(0).unsqueeze(0)
        gauss_2d = gauss_2d.to(device=mask.device, dtype=mask.dtype)
        pad = kernel_size // 2
        return F.conv2d(mask, gauss_2d, padding=pad)

    def _prepare_gt_mask_gate(
        self,
        gt_mask: torch.Tensor,
        target_h: int,
        target_w: int,
    ) -> torch.Tensor:
        """Build the final-resolution GT-mask gate.

        Pipeline: cast to ``[1, 1, h, w]`` float → max-pool dilate at
        the input resolution → bilinear upsample to ``(target_h,
        target_w)`` → Gaussian blur → optional sigmoid sharpening
        (``apply_soft_mask``) → peak-normalize so the maximum is 1
        without shifting the floor. Returns a ``[1, 1, target_h,
        target_w]`` tensor in ``[0, 1]``.
        """
        m = gt_mask.squeeze().to(device=self.device, dtype=torch.float32)
        m = m.unsqueeze(0).unsqueeze(0)
        m = self._dilate_mask(m, self.gt_mask_dilation_kernel)
        m = F.interpolate(m, size=(target_h, target_w), mode="bilinear", align_corners=False)
        m = self._gaussian_blur_mask(m, self.gt_mask_blur_kernel, self.gt_mask_blur_sigma)
        if self.apply_soft_mask:
            # Sigmoid sharpening: steepens transitions around `threshold` with
            # slope `temperature`. Mirrors DCRE._build_sigmoid_attention_mask.
            m = torch.sigmoid(self.soft_mask_temperature * (m - self.soft_mask_threshold))
        max_val = m.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        return (m / max_val).clamp(0, 1)

    def _arcfg_edit_region_at_logit_grid(self, region_native: torch.Tensor) -> torch.Tensor:
        """Lift a model-grid edit region to the AR-logit (vae) grid.

        Under ``apply_spatial_patchify=1`` the AR head packs four
        ``bit_dim``-sized vae-token bit groups into each model-token's
        logit slots; nearest-neighbour 2× upsampling replicates each
        model-token gate value across all four vae sub-positions so the
        downstream reshape into ``[B, vae_spatial, D]`` aligns. Under
        ``apply_spatial_patchify=0`` model-token and vae-token grids
        coincide and this is the identity.
        """
        if self.model.apply_spatial_patchify:
            return F.interpolate(region_native, scale_factor=2, mode="nearest")
        return region_native

    # ------------------------------------------------------------------
    # Public entry point.
    # ------------------------------------------------------------------

    @torch.no_grad()
    def edit_image(
        self,
        image: torch.Tensor,
        source_prompt: str,
        target_prompt: str,
        gt_mask: torch.Tensor,
        *,
        cfg: float = 5.0,
        tau: float = 1.0,
        top_k: int = 900,
        top_p: float = 0.97,
        negative_prompt: str = "",
        seed: Optional[int] = None,
        scale_schedule: Optional[List[Tuple[int, int, int]]] = None,
        return_intermediates: bool = False,
        original_prompt_raw: Optional[str] = None,
        editing_prompt_raw: Optional[str] = None,
        blended_word: Optional[str] = None,
        editing_type_id: Optional[str] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
        """Run BitResEdit on a single ``[1, 3, H, W]`` image in ``[-1, 1]``.

        Args:
            image: Source image, ``[1, 3, H, W]`` in ``[-1, 1]``.
            source_prompt: Description of the source image.
            target_prompt: Description of the desired edit.
            gt_mask: REQUIRED ``[H, W]`` (or broadcast-compatible) edit
                mask in ``[0, 1]`` (1 = edit, 0 = preserve). Provided as
                a positional argument because BitResEdit cannot run
                without it.
            cfg: Classifier-free guidance scale ``s``. Forwarded to
                :func:`apply_ep_ctarcfg` so guidance is applied in
                post-τ log-odds space.
            tau: Sampling temperature.
            top_k, top_p: Standard top-k / nucleus filters for
                :func:`AREdit.utils.sample_from_logits`.
            negative_prompt: Optional CFG-negative prompt; default ``""``
                gives the unconditional prior.
            seed: Optional integer; sets a per-call CUDA RNG so
                ``sample_from_logits`` is deterministic.
            scale_schedule: Optional ``[(t, h, w), …]``; defaults to the
                Infinity schedule for the model's resolution template.
            return_intermediates: If ``True``, returns ``(edit_image,
                intermediates_dict)``; intermediates contain per-scale
                gate means and resolution metadata.
            original_prompt_raw: Bracket-preserving source prompt. Only
                consumed when ``arcfg_v1_operator_eta_enabled`` is True
                (parser maps the bracket diff to an operator label).
            editing_prompt_raw: Bracket-preserving target prompt — same
                constraint.
            blended_word: PIE-Bench blended-word hint forwarded to the
                phrase parser when operator-η is enabled.
            editing_type_id: PIE-Bench category id; recorded in the
                intermediates dict for offline slicing and never read by
                the AR loop.
        """
        # X5 (P0d): resolve the per-operator η multiplier once before the
        # AR loop. DIRTY parse → 1.0 (no behaviour change) so the unmasked
        # path is unaffected by missing prompt-raw inputs.
        operator_eta_mult = 1.0
        operator_label = "UNKNOWN"
        if self.arcfg_v1_operator_eta_enabled:
            phrase_spec = parse_edit_phrases(
                original_prompt_raw,
                editing_prompt_raw,
                blended_word=blended_word,
            )
            if phrase_spec.parser_status == "CLEAN":
                operator_label = phrase_spec.operator
                operator_eta_mult = float(
                    DEFAULT_OPERATOR_ETA_MULT.get(operator_label, 1.0)
                )
        if gt_mask is None:
            raise ValueError(
                "BitResEdit is mask-only — gt_mask is required (use DCRE for the no-mask path)."
            )
        if cfg <= 0:
            raise ValueError(f"cfg must be positive, got {cfg}")
        if tau <= 0:
            raise ValueError(f"tau must be positive, got {tau}")
        if not getattr(self.model, "use_bit_label", False):
            raise ValueError(
                "BitResEdit requires model.use_bit_label=True (the per-bit "
                "Bernoulli log-odds path is the only logit space the X3 "
                "trust-region projection is defined on)."
            )

        B = 1
        _, _, input_H, input_W = image.shape

        # Resolve the model's native resolution for this aspect ratio
        # (matches DCRE's template snap so images at non-native sizes
        # are rescaled before encoding).
        from infinity.utils.dynamic_resolution import (
            dynamic_resolution_h_w,
            h_div_w_templates,
        )

        model_pn = getattr(self.model, "pn", "1M") or "1M"
        h_div_w = float(input_H) / float(input_W)
        h_div_w_template = h_div_w_templates[
            np.argmin(np.abs(h_div_w - h_div_w_templates))
        ]
        model_H, model_W = dynamic_resolution_h_w[h_div_w_template][model_pn]["pixel"]
        if input_H != model_H or input_W != model_W:
            image = F.interpolate(
                image,
                size=(model_H, model_W),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )

        # Per-call deterministic RNG (only sampling consumes it).
        rng = (
            torch.Generator(device=self.device).manual_seed(int(seed))
            if seed is not None
            else None
        )

        # Default to the Infinity multi-scale schedule for this resolution.
        if scale_schedule is None:
            from AREdit.utils import get_scale_schedule_from_resolution

            raw_schedule = get_scale_schedule_from_resolution(model_H, model_W, pn=model_pn)
            scale_schedule = [(1, h, w) for _, h, w in raw_schedule]
        if self.model.apply_spatial_patchify:
            vae_scale_schedule = [(t, 2 * h, 2 * w) for t, h, w in scale_schedule]
        else:
            vae_scale_schedule = scale_schedule
        final_hw = (vae_scale_schedule[-1][-2], vae_scale_schedule[-1][-1])

        # Pass 1: cache source — we only need GT bit indices per scale
        # for the source-anchored residual. The cached src_probs /
        # src_logits are unused in this code path (X0 reads ℓ_S from the
        # per-scale 3-branch forward); we still call cache_source_image
        # because it also runs the source AR forward to align the model
        # state, mirroring how DCRE establishes the cache before Pass 2.
        cache = self.cache_source_image(image, source_prompt, scale_schedule, tau=tau)

        # Build per-scale source codes upsampled to the final resolution.
        # ``src_codes_per_scale[k]`` is ``up_{k→K}(c_src^k)`` and the
        # ResEdit residual at scale k accumulates as ``c_src^k +
        # g_GT · (c_tgt^k − c_src^k)``.
        src_codes_per_scale: List[torch.Tensor] = []
        for si, pn in enumerate(scale_schedule):
            gt_idx = cache[si].gt_indices
            idx_reshaped = gt_idx.reshape(B, pn[1], pn[2], -1)
            if self.model.apply_spatial_patchify:
                idx_reshaped = idx_reshaped.permute(0, 3, 1, 2)
                idx_reshaped = F.pixel_shuffle(idx_reshaped, 2)
                idx_reshaped = idx_reshaped.permute(0, 2, 3, 1)
            idx_reshaped = idx_reshaped.unsqueeze(1)
            codes = self.vae.quantizer.lfq.indices_to_codes(idx_reshaped, label_type="bit_label")
            src_codes_per_scale.append(
                F.interpolate(
                    codes,
                    size=vae_scale_schedule[-1],
                    mode=self.vae.quantizer.z_interplote_up,
                )
            )

        # GT-mask gate at the final spatial resolution. Used as the
        # multiplicative spatial gate for the residual at every scale.
        gt_mask_gate = self._prepare_gt_mask_gate(gt_mask, final_hw[0], final_hw[1])

        # Encode the (target, negative, source) prompt triple into one
        # batched conditioning. The 3-branch encoder is the X0 lever —
        # the source slice is read from this same-prefix forward at every
        # scale, never from the Pass-1 cache. Branch order is fixed:
        # 0 → target, 1 → negative, 2 → source.
        ep_cond = self.encode_prompts_to_conditioning(
            [target_prompt, negative_prompt or "", source_prompt],
            per_branch_B=B,
        )
        bs = ep_cond.bs  # = 3 · B
        batched_cond_BD = ep_cond.cond_BD
        batched_cond_BD_gss = ep_cond.cond_BD_gss
        batched_ca_kv = ep_cond.ca_kv

        sos = batched_cond_BD.unsqueeze(1).expand(bs, 1, -1) + self.model.pos_start.expand(
            bs, 1, -1
        )
        last_stage = sos.to(self.dtype)

        intermediates: dict = {
            "change_ratios": [],
            "gates": [],
            "scale_info": [],
        }

        edit_summed_codes: Union[int, torch.Tensor] = 0

        self._enable_kv_caching(True)
        try:
            for si, pn in enumerate(scale_schedule):
                # 3-branch forward (logit-level CFG; CFG is applied
                # later in log-odds space inside apply_ep_ctarcfg or via
                # the standard CFG fallback below).
                hidden = self._forward_blocks(
                    last_stage,
                    batched_cond_BD_gss,
                    batched_ca_kv,
                    scale_schedule,
                    si,
                    cfg_insertion_layers=None,
                    cfg_scale=1.0,
                    B=B,
                )
                logits = self._get_logits(hidden, batched_cond_BD)
                # Per-bit Bernoulli reshape: ``[3·B, L, D·2]`` →
                # ``[3·B, L·D, 2]``. Slice into the 3 prompt branches.
                logits_2c = logits.reshape(bs, -1, 2)
                tgt_logits = logits_2c[:B]
                neg_logits = logits_2c[B : 2 * B]
                src_logits = logits_2c[2 * B : 3 * B]

                bit_dim = cache[si].gt_indices.shape[-1]
                scale_h, scale_w = pn[1], pn[2]

                # Edit-region indicator at the model grid, taken
                # directly from the GT mask (mask-only path).
                edit_region_native = F.interpolate(
                    gt_mask_gate.float(),
                    size=(scale_h, scale_w),
                    mode="bilinear",
                    align_corners=False,
                ).clamp(0, 1)

                # Decide whether AR-CFG fires at this scale. With η₀ > 0
                # and ANY non-zero mask coverage at this scale, we run
                # the X3 + X1 + X0 path; otherwise we fall back to
                # standard logit-level CFG so the sampling distribution
                # is still target-conditional.
                ep_tau_already_applied = False
                if self.arcfg_eta > 0 and edit_region_native.amax().item() > 0:
                    eta_k = compute_arcfg_eta(
                        eta_0=self.arcfg_eta,
                        scale_idx=si,
                        num_scales=len(scale_schedule),
                        schedule=self.arcfg_eta_anneal_schedule,
                    )
                    # X5 / P0d: per-operator scaling. ADD → 0 (queued cat-2
                    # regression fix); STYLE → 0.3; ATTR → 0.5; DELETE /
                    # REPLACE → 1.0 (no-op).
                    eta_k = eta_k * operator_eta_mult
                else:
                    eta_k = 0.0

                if eta_k > 0:
                    # Patchify-aware position mask at the AR-logit grid.
                    # Shape: ``[B, P_k · D, 1]`` where ``P_k =
                    # vae_spatial`` under patchify=1.
                    edit_region_logit = self._arcfg_edit_region_at_logit_grid(edit_region_native)
                    position_mask = build_arcfg_position_mask(
                        gate_native=edit_region_logit,
                        bit_dim=bit_dim,
                        threshold=0.0,
                    ).to(tgt_logits.dtype)

                    # Per-bit Bernoulli log-odds for each branch.
                    d_T = to_logodds(tgt_logits.reshape(B, -1, bit_dim, 2))
                    d_null = to_logodds(neg_logits.reshape(B, -1, bit_dim, 2))
                    d_S = to_logodds(src_logits.reshape(B, -1, bit_dim, 2))

                    # X1 ON: negative anchor = target, so ``d_neg_raw =
                    # d_S − d_T`` (instead of the standard
                    # ``d_S − d_null``). We feed this as an explicit
                    # override so apply_ep_ctarcfg ignores its internal
                    # neg-direction switch and uses the X1-aware delta
                    # verbatim. ``d_null`` remains bound to its
                    # CFG-amplification role (it appears only inside
                    # ``d_T_cfg = d_T + (s − 1) · (d_T − d_null)``).
                    d_neg_raw_override = d_S - d_T

                    # Per-(p, b) η, zeroed outside the GT mask. Folding
                    # the position mask into η_kpb keeps non-mask bits
                    # at the un-guided post-τ d_T_cfg.
                    P_k = d_T.shape[1]
                    eta_kpb = torch.full_like(d_T, float(eta_k))
                    pm_kpb = position_mask.float().reshape(B, P_k, bit_dim)
                    eta_kpb = eta_kpb * pm_kpb
                    # X4b: Bernoulli-KL conflict mask. Zero η at bits where
                    # source/target Bernoullis already agree below κ nats,
                    # so AR-CFG only fires on bits with real disagreement.
                    if self.arcfg_v1_conflict_mask_enabled:
                        conflict_kpb = bernoulli_kl_conflict_mask(
                            d_T=d_T,
                            d_S=d_S,
                            kappa=self.arcfg_conflict_kappa,
                        ).to(eta_kpb.dtype)
                        eta_kpb = eta_kpb * conflict_kpb

                    d_g, _diag = apply_ep_ctarcfg(
                        d_T=d_T,
                        d_null=d_null,
                        d_S_edit=d_S,
                        d_T_phrase=d_T,    # ignored under override
                        d_S_phrase=d_S,    # ignored under override
                        cfg_scale=float(cfg),
                        eta_kpb=eta_kpb,
                        tau=float(tau),
                        use_phrase_contrast=False,
                        margin=0.0,
                        kl_delta=self.arcfg_kl_delta,
                        l_inf_clamp=self.arcfg_l_inf_clamp,
                        arcfg_neg_direction="full_prompt",  # ignored under override
                        arcfg_logodds_mode="per_bit_bernoulli",
                        arcfg_clamp_order="v2_post_tau_post_alpha",
                        d_neg_raw_override=d_neg_raw_override,
                    )
                    # Convert d_g [B, P_k, D] back to [B, L·D, 2] in the
                    # canonical (0, d) gauge so the sampler softmax
                    # matches σ(d). apply_ep_ctarcfg already includes
                    # both the τ divide and the CFG amplification, so
                    # we skip the standard ``/ tau`` step below.
                    logits_gen = logodds_to_two_class_logits(d_g).to(tgt_logits.dtype)
                    ep_tau_already_applied = True
                else:
                    # Vanilla logit-level CFG: ``ℓ_∅ + s · (ℓ_T − ℓ_∅)``.
                    # Hit when η₀ = 0 by config or when the GT mask is
                    # empty at this scale (e.g. coarse 1×1 scale with a
                    # small mask).
                    logits_gen = neg_logits + cfg * (tgt_logits - neg_logits)

                # Free large tensors before sampling (per-scale memory
                # peak; logits live on the device for the full forward).
                del tgt_logits, neg_logits, src_logits, logits_2c, logits, hidden

                if not ep_tau_already_applied:
                    logits_gen = logits_gen / tau

                # Sample target bits (top-k / top-p / nucleus).
                gen_indices = sample_from_logits(
                    logits_gen,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=1.0,
                    rng=rng,
                )
                gen_indices = gen_indices.reshape(B, -1, bit_dim)

                # Reshape sampled bits back to the spatial layout
                # required by the LFQ codebook lookup, then upsample
                # the resulting codes to the final resolution.
                gen_idx_reshaped = gen_indices.reshape(B, scale_h, scale_w, -1)
                if self.model.apply_spatial_patchify:
                    gen_idx_reshaped = gen_idx_reshaped.permute(0, 3, 1, 2)
                    gen_idx_reshaped = F.pixel_shuffle(gen_idx_reshaped, 2)
                    gen_idx_reshaped = gen_idx_reshaped.permute(0, 2, 3, 1)
                gen_idx_reshaped = gen_idx_reshaped.unsqueeze(1)
                tgt_codes = self.vae.quantizer.lfq.indices_to_codes(
                    gen_idx_reshaped, label_type="bit_label"
                )
                tgt_codes_upsampled = F.interpolate(
                    tgt_codes,
                    size=vae_scale_schedule[-1],
                    mode=self.vae.quantizer.z_interplote_up,
                )

                # ResEdit per-scale gated source-anchored residual.
                # ``edit_summed_codes += c_src^k + g_GT · (c_tgt^k −
                # c_src^k)`` — the gate is the (final-resolution)
                # GT-mask gate, identical at every scale.
                src_codes_k = src_codes_per_scale[si]
                residual = tgt_codes_upsampled - src_codes_k
                edit_summed_codes = edit_summed_codes + src_codes_k + gt_mask_gate * residual

                if return_intermediates:
                    intermediates["change_ratios"].append(float(gt_mask_gate.mean().item()))
                    intermediates["scale_info"].append(
                        {"resolution": f"{pn[1] * 16}x{pn[2] * 16}"}
                    )

                # Prepare next-scale input from the running edit codes
                # (mirrors the DCRE Pass-2 next-stage loop so the AR
                # context stays consistent with the residual we just
                # accumulated).
                if si < len(scale_schedule) - 1:
                    next_size = vae_scale_schedule[si + 1]
                    next_feat = F.interpolate(
                        edit_summed_codes,
                        size=next_size,
                        mode=self.vae.quantizer.z_interplote_up,
                    )
                    next_feat = next_feat.squeeze(-3)
                    if self.model.apply_spatial_patchify:
                        next_feat = F.pixel_unshuffle(next_feat, 2)
                    next_feat = next_feat.reshape(B, next_feat.shape[1], -1).permute(0, 2, 1)
                    last_stage = self.model.word_embed(self.model.norm0_ve(next_feat))
                    last_stage = last_stage.repeat(bs // B, 1, 1)
        finally:
            self._enable_kv_caching(False)

        # Decode through the VAE — continuous code-space, no
        # quantization at the final scale.
        img = self.vae.decode(edit_summed_codes.squeeze(-3))
        img = ((img + 1) / 2).clamp(0, 1)

        # Resize back to the caller's input resolution if the model
        # rescaled internally.
        _, _, output_H, output_W = img.shape
        if output_H != input_H or output_W != input_W:
            img = F.interpolate(
                img,
                size=(input_H, input_W),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).clamp(0, 1)

        if return_intermediates:
            intermediates["gt_mask_gate"] = gt_mask_gate.detach().cpu()
            intermediates["operator_label"] = operator_label
            intermediates["operator_eta_mult"] = operator_eta_mult
            intermediates["editing_type_id"] = editing_type_id
            return img, intermediates
        return img
