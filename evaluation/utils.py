"""Shared utilities for evaluation scripts.

Contains model loading, editor creation, and image editing dispatch functions
used by both run_pie_bench.py and run_full_eval.py.
"""

import json
import logging
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image

matplotlib.use("Agg")  # non-interactive backend

logger = logging.getLogger(__name__)


def load_models(cfg: DictConfig) -> Tuple[Any, Any, Any, Any]:
    """Load all required models."""
    import argparse

    from tools.run_infinity import (
        load_tokenizer,
        load_transformer,
        load_visual_tokenizer,
    )

    logger.info("[Loading models...]")
    start_time = time.time()

    # Resolve checkpoint_type from cfg.model with a torch fallback so
    # legacy configs that predate the field still load the 2B single-file
    # checkpoint exactly as before. ``OmegaConf.select`` is struct-mode
    # safe; plain ``getattr`` on a struct DictConfig raises rather than
    # returning the default.
    from omegaconf import OmegaConf

    checkpoint_type = OmegaConf.select(cfg.model, "checkpoint_type", default="torch")

    # Create args namespace for model loading
    model_args = argparse.Namespace(
        pn=cfg.runtime.pn,
        model_path=cfg.model.model_path,
        cfg_insertion_layer=cfg.model.cfg_insertion_layer,
        vae_type=cfg.model.vae_type,
        vae_path=cfg.model.vae_path,
        add_lvl_embeding_only_first_block=cfg.model.add_lvl_embeding_only_first_block,
        use_bit_label=cfg.model.use_bit_label,
        model_type=cfg.model.model_type,
        rope2d_each_sa_layer=cfg.model.rope2d_each_sa_layer,
        rope2d_normalized_by_hw=cfg.model.rope2d_normalized_by_hw,
        use_scale_schedule_embedding=cfg.model.use_scale_schedule_embedding,
        sampling_per_bits=cfg.model.sampling_per_bits,
        text_encoder_ckpt=cfg.model.t5_path,
        text_channels=cfg.model.text_channels,
        apply_spatial_patchify=cfg.model.apply_spatial_patchify,
        h_div_w_template=1.000,
        use_flex_attn=cfg.model.use_flex_attn,
        cache_dir=cfg.runtime.cache_dir,
        checkpoint_type=checkpoint_type,
        seed=cfg.runtime.seed,
        bf16=1 if cfg.runtime.bf16 else 0,
        enable_model_cache=True,
    )

    # Load text encoder
    logger.info("[Loading tokenizer and text encoder]")
    text_tokenizer, text_encoder = load_tokenizer(t5_path=cfg.model.t5_path)

    # Load VAE
    logger.info("[Loading VAE]")
    vae = load_visual_tokenizer(model_args)

    # Load Infinity transformer
    logger.info("[Loading Infinity transformer]")
    infinity = load_transformer(vae, model_args)

    load_time = time.time() - start_time
    logger.info(f"[Models loaded in {load_time:.2f}s]")

    return infinity, vae, text_encoder, text_tokenizer


def create_editor(
    method: str,
    infinity: Any,
    vae: Any,
    text_encoder: Any,
    text_tokenizer: Any,
    cfg: DictConfig,
) -> Any:
    """Create an editor instance based on the method name.

    Args:
        method: Name of the editing method; one of "aredit", "avsi_robust",
            "sfde", "csas", "dcre", "isrr", "pmc_mpt".
        infinity: The Infinity transformer model
        vae: The VAE model
        text_encoder: The text encoder
        text_tokenizer: The text tokenizer
        cfg: The Hydra configuration

    Returns:
        An editor instance

    Raises:
        ValueError: If the method is not supported
    """
    device = cfg.runtime.device
    dtype = torch.bfloat16 if cfg.runtime.bf16 else torch.float32

    if method == "aredit":
        from AREdit.aredit import AREdit

        return AREdit(
            model=infinity,
            vae=vae,
            text_encoder=text_encoder,
            text_tokenizer=text_tokenizer,
            device=device,
            dtype=dtype,
        )
    elif method == "avsi_robust":
        from AVSI_robust.avsi_robust_edit import AVSIRobustEdit

        # Get AVSI-specific constructor parameters from config
        avsi_cfg = cfg.get("avsi_robust", {})
        return AVSIRobustEdit(
            model=infinity,
            vae=vae,
            text_encoder=text_encoder,
            text_tokenizer=text_tokenizer,
            device=device,
            dtype=dtype,
            # Mask tracking params
            mask_alpha=avsi_cfg.get("mask_alpha", 0.7),
            mask_initial_weight=avsi_cfg.get("mask_initial_weight", 0.9),
            mask_final_weight=avsi_cfg.get("mask_final_weight", 0.1),
            mask_decay_type=avsi_cfg.get("mask_decay_type", "cosine"),
            mask_blur_sigma=avsi_cfg.get("mask_blur_sigma", 0.8),
            # Soft-DMA params
            dma_lambda_start=avsi_cfg.get("dma_lambda_start", 6.0),
            dma_lambda_end=avsi_cfg.get("dma_lambda_end", 2.0),
            dma_mu_start=avsi_cfg.get("dma_mu_start", 0.8),
            dma_mu_end=avsi_cfg.get("dma_mu_end", 0.2),
            dma_decay_type=avsi_cfg.get("dma_decay_type", "cosine"),
            # KVH params
            kvh_strength=avsi_cfg.get("kvh_strength", 1.0),
            kvh_style_start=avsi_cfg.get("kvh_style_start", 0.6),
            kvh_style_end=avsi_cfg.get("kvh_style_end", 0.9),
            # Head selection
            enable_head_selection=avsi_cfg.get("enable_head_selection", True),
        )
    elif method == "sfde":
        from ResidualEdit.sfde import SFDE

        return SFDE(
            model=infinity,
            vae=vae,
            text_encoder=text_encoder,
            text_tokenizer=text_tokenizer,
            device=device,
            dtype=dtype,
        )
    elif method == "csas":
        from AREdit.csas import CSAS

        return CSAS(
            model=infinity,
            vae=vae,
            text_encoder=text_encoder,
            text_tokenizer=text_tokenizer,
            device=device,
            dtype=dtype,
        )
    elif method == "dcre_scope":
        # Source-conditioned DCRE variant that uses SCOPE spatial gating
        # (replace/insert/delete masks) on top of the DCRE residual flow.
        from ResidualEdit.dcre_scope import DCREScope

        dcre_cfg = cfg.edit
        return DCREScope(
            model=infinity,
            vae=vae,
            text_encoder=text_encoder,
            text_tokenizer=text_tokenizer,
            device=device,
            dtype=dtype,
            # Core DCRE gating params shared with dcre
            gate_temperature=dcre_cfg.get("gate_temperature", 5.0),
            gate_bias=dcre_cfg.get("gate_bias", 0.0),
            residual_scale=dcre_cfg.get("residual_scale", 1.0),
            cross_attn_mask_quantile=dcre_cfg.get("cross_attn_mask_quantile", 0.75),
            cross_attn_mask_max_resolution=dcre_cfg.get("cross_attn_mask_max_resolution", 64),
            cross_attn_keep_components=dcre_cfg.get("cross_attn_keep_components", 1),
            cross_attn_mask_mode=dcre_cfg.get("cross_attn_mask_mode", "composite"),
            cross_attn_constraint_method=dcre_cfg.get("cross_attn_constraint_method", "quantile_lcc"),
            cross_attn_head_topk=dcre_cfg.get("cross_attn_head_topk", 4),
            cross_attn_layer_weight_power=dcre_cfg.get("cross_attn_layer_weight_power", 1.0),
            cross_attn_hysteresis_high_quantile=dcre_cfg.get("cross_attn_hysteresis_high_quantile", 0.85),
            cross_attn_hysteresis_low_quantile=dcre_cfg.get("cross_attn_hysteresis_low_quantile", 0.6),
            cross_attn_token_saliency_power=dcre_cfg.get("cross_attn_token_saliency_power", 1.0),
            cross_attn_scale_consistency_ema=dcre_cfg.get("cross_attn_scale_consistency_ema", 0.6),
            composite_blur_kernel=dcre_cfg.get("composite_blur_kernel", 5),
            composite_blur_sigma=dcre_cfg.get("composite_blur_sigma", 2.0),
            soft_mask_temperature=dcre_cfg.get("soft_mask_temperature", 10.0),
            soft_mask_threshold=dcre_cfg.get("soft_mask_threshold", 0.5),
            elastic_gating_alpha=dcre_cfg.get("elastic_gating_alpha", 1.0),
            elastic_gating_alpha_decay=dcre_cfg.get("elastic_gating_alpha_decay", False),
            elastic_gating_max_resolution=dcre_cfg.get("elastic_gating_max_resolution", 64),
            elastic_gating_src_suppression_beta=dcre_cfg.get("elastic_gating_src_suppression_beta", 0.0),
            elastic_gating_min_gate=dcre_cfg.get("elastic_gating_min_gate", 0.0),
            elastic_gating_min_gate_coarse=dcre_cfg.get("elastic_gating_min_gate_coarse", 0.0),
            elastic_gating_coarse_cutoff=dcre_cfg.get("elastic_gating_coarse_cutoff", 2),
            elastic_gating_partial_freeze_scale=dcre_cfg.get("elastic_gating_partial_freeze_scale", 0.0),
            elastic_tgt_mask_method=dcre_cfg.get("elastic_tgt_mask_method", "sigmoid"),
            elastic_tgt_mask_blur_kernel=dcre_cfg.get("elastic_tgt_mask_blur_kernel", 0),
            elastic_tgt_mask_blur_sigma=dcre_cfg.get("elastic_tgt_mask_blur_sigma", 0.0),
            elastic_tgt_mask_power=dcre_cfg.get("elastic_tgt_mask_power", 1.0),
            elastic_gate_aggregate_method=dcre_cfg.get("elastic_gate_aggregate_method", "max"),
            elastic_gate_scale_topk=dcre_cfg.get("elastic_gate_scale_topk", 0),
            elastic_gate_consensus_threshold=dcre_cfg.get("elastic_gate_consensus_threshold", 0.5),
            elastic_gate_tgt_blend=dcre_cfg.get("elastic_gate_tgt_blend", 0.0),
            # SCOPE-specific hyperparameters
            scope_enabled=dcre_cfg.get("scope_enabled", True),
            scope_feature_blend=dcre_cfg.get("scope_feature_blend", 0.5),
            scope_preserve_strength=dcre_cfg.get("scope_preserve_strength", 1.0),
            scope_support_dilation_kernel=dcre_cfg.get("scope_support_dilation_kernel", 9),
            scope_grounding_enabled=dcre_cfg.get("scope_grounding_enabled", True),
            scope_grounding_model_name=dcre_cfg.get("scope_grounding_model_name", "google/owlvit-base-patch32"),
            scope_grounding_threshold=dcre_cfg.get("scope_grounding_threshold", 0.01),
            scope_grounding_blend=dcre_cfg.get("scope_grounding_blend", 0.65),
        )
    elif method == "dcre":
        from ResidualEdit.dcre import DCRE

        dcre_cfg = cfg.edit
        return DCRE(
            model=infinity,
            vae=vae,
            text_encoder=text_encoder,
            text_tokenizer=text_tokenizer,
            device=device,
            dtype=dtype,
            gate_temperature=dcre_cfg.get("gate_temperature", 5.0),
            gate_bias=dcre_cfg.get("gate_bias", 0.0),
            residual_scale=dcre_cfg.get("residual_scale", 1.0),
            cross_attn_mask_quantile=dcre_cfg.get("cross_attn_mask_quantile", 0.75),
            cross_attn_mask_max_resolution=dcre_cfg.get("cross_attn_mask_max_resolution", 64),
            cross_attn_keep_components=dcre_cfg.get("cross_attn_keep_components", 1),
            cross_attn_mask_mode=dcre_cfg.get("cross_attn_mask_mode", "per_scale"),
            cross_attn_constraint_method=dcre_cfg.get("cross_attn_constraint_method", "quantile_lcc"),
            cross_attn_head_topk=dcre_cfg.get("cross_attn_head_topk", 4),
            cross_attn_layer_weight_power=dcre_cfg.get("cross_attn_layer_weight_power", 1.0),
            cross_attn_hysteresis_high_quantile=dcre_cfg.get("cross_attn_hysteresis_high_quantile", 0.85),
            cross_attn_hysteresis_low_quantile=dcre_cfg.get("cross_attn_hysteresis_low_quantile", 0.6),
            cross_attn_token_saliency_power=dcre_cfg.get("cross_attn_token_saliency_power", 1.0),
            cross_attn_scale_consistency_ema=dcre_cfg.get("cross_attn_scale_consistency_ema", 0.6),
            composite_blur_kernel=dcre_cfg.get("composite_blur_kernel", 5),
            composite_blur_sigma=dcre_cfg.get("composite_blur_sigma", 2.0),
            soft_mask_temperature=dcre_cfg.get("soft_mask_temperature", 10.0),
            soft_mask_threshold=dcre_cfg.get("soft_mask_threshold", 0.5),
            elastic_gating_alpha=dcre_cfg.get("elastic_gating_alpha", 1.0),
            elastic_gating_alpha_decay=dcre_cfg.get("elastic_gating_alpha_decay", False),
            elastic_gating_max_resolution=dcre_cfg.get("elastic_gating_max_resolution", 64),
            elastic_gating_src_suppression_beta=dcre_cfg.get("elastic_gating_src_suppression_beta", 0.0),
            elastic_gating_min_gate=dcre_cfg.get("elastic_gating_min_gate", 0.0),
            elastic_gating_min_gate_coarse=dcre_cfg.get("elastic_gating_min_gate_coarse", 0.0),
            elastic_gating_coarse_cutoff=dcre_cfg.get("elastic_gating_coarse_cutoff", 2),
            elastic_gating_partial_freeze_scale=dcre_cfg.get("elastic_gating_partial_freeze_scale", 0.0),
            elastic_tgt_mask_method=dcre_cfg.get("elastic_tgt_mask_method", "sigmoid"),
            elastic_tgt_mask_blur_kernel=dcre_cfg.get("elastic_tgt_mask_blur_kernel", 0),
            elastic_tgt_mask_blur_sigma=dcre_cfg.get("elastic_tgt_mask_blur_sigma", 0.0),
            elastic_tgt_mask_power=dcre_cfg.get("elastic_tgt_mask_power", 1.0),
            elastic_gate_aggregate_method=dcre_cfg.get("elastic_gate_aggregate_method", "max"),
            elastic_gate_scale_topk=dcre_cfg.get("elastic_gate_scale_topk", 0),
            elastic_gate_consensus_threshold=dcre_cfg.get("elastic_gate_consensus_threshold", 0.5),
            elastic_gate_tgt_blend=dcre_cfg.get("elastic_gate_tgt_blend", 0.0),
            # GeoCFG-Cluster Component A
            arcfg_eta=dcre_cfg.get("arcfg_eta", 0.0),
            arcfg_eta_anneal_schedule=dcre_cfg.get("arcfg_eta_anneal_schedule", "linear_decay"),
            arcfg_eta_clamp=dcre_cfg.get("arcfg_eta_clamp", 5.0),
            arcfg_neutral_prefix_source_forward=dcre_cfg.get(
                "arcfg_neutral_prefix_source_forward", True
            ),
            arcfg_non_shared_tokens_only=dcre_cfg.get("arcfg_non_shared_tokens_only", True),
            arcfg_position_threshold=dcre_cfg.get("arcfg_position_threshold", 0.0),
            # GeoCFG-A2 (ep_ctarcfg) Component A
            arcfg_mode=dcre_cfg.get("arcfg_mode", "off"),
            arcfg_source_context_mode=dcre_cfg.get("arcfg_source_context_mode", "same_prefix"),
            arcfg_logodds_mode=dcre_cfg.get("arcfg_logodds_mode", "per_bit_bernoulli"),
            arcfg_negative_direction=dcre_cfg.get("arcfg_negative_direction", "phrase_with_fallback"),
            arcfg_conflict_signal=dcre_cfg.get("arcfg_conflict_signal", "bernoulli_kl"),
            arcfg_spatial_gate=dcre_cfg.get("arcfg_spatial_gate", "divergence_only"),
            arcfg_operator_policy=dcre_cfg.get("arcfg_operator_policy", "prompt_diff_rules"),
            arcfg_eta0=dcre_cfg.get("arcfg_eta0", 1.0),
            arcfg_conflict_kappa=dcre_cfg.get("arcfg_conflict_kappa", 0.05),
            arcfg_div_kappa=dcre_cfg.get("arcfg_div_kappa", 0.05),
            arcfg_div_aggregate=dcre_cfg.get("arcfg_div_aggregate", "mean"),
            arcfg_margin=dcre_cfg.get("arcfg_margin", 0.0),
            arcfg_kl_delta=dcre_cfg.get("arcfg_kl_delta", 0.3),
            arcfg_l_inf_clamp=dcre_cfg.get("arcfg_l_inf_clamp", 5.0),
            arcfg_marginal_entropy_match=dcre_cfg.get("arcfg_marginal_entropy_match", False),
            arcfg_use_attn=dcre_cfg.get("arcfg_use_attn", False),
            arcfg_attn_entropy_max_ratio=dcre_cfg.get("arcfg_attn_entropy_max_ratio", 0.85),
            arcfg_attn_min_tokens=dcre_cfg.get("arcfg_attn_min_tokens", 64),
            arcfg_log_diagnostics=dcre_cfg.get("arcfg_log_diagnostics", True),
            arcfg_log_drift_k=dcre_cfg.get("arcfg_log_drift_k", True),
            arcfg_log_attn_entropy=dcre_cfg.get("arcfg_log_attn_entropy", True),
            arcfg_log_pass1_kl_drift=dcre_cfg.get("arcfg_log_pass1_kl_drift", True),
            arcfg_strict_parser_fallback_threshold=dcre_cfg.get(
                "arcfg_strict_parser_fallback_threshold", 0.05
            ),
            # §11.9 head-diagnostic knobs (DEBUG-ONLY).
            arcfg_neg_direction_debug=dcre_cfg.get(
                "arcfg_neg_direction_debug", None
            ),
            arcfg_sign_inject_magnitude=dcre_cfg.get(
                "arcfg_sign_inject_magnitude", 2.0
            ),
            # §11.16 v1 → v2 code-archaeology knob (DEBUG-ONLY).
            arcfg_spatial_gate_mode=dcre_cfg.get(
                "arcfg_spatial_gate_mode", "v2_js_continuous"
            ),
            # §11.16 / §11.17 cell-K clamp-ordering knob (DEBUG-ONLY).
            arcfg_clamp_order=dcre_cfg.get(
                "arcfg_clamp_order", "v2_post_tau_post_alpha"
            ),
            # GeoCFG-A1 forward-ablation knobs (plan/improve_geocfg_a1.md).
            # Each defaults to the byte-identical A1 baseline so omitting
            # them from the YAML reproduces the pre-knob behaviour.
            arcfg_v1_source_prefix_mode=dcre_cfg.get(
                "arcfg_v1_source_prefix_mode", "pass1_cache"
            ),
            arcfg_v1_negative_anchor=dcre_cfg.get(
                "arcfg_v1_negative_anchor", "unconditional"
            ),
            arcfg_v1_negative_phrase_mode=dcre_cfg.get(
                "arcfg_v1_negative_phrase_mode", "full_prompt"
            ),
            arcfg_v1_logit_space=dcre_cfg.get(
                "arcfg_v1_logit_space", "raw_2class_l_inf"
            ),
            arcfg_v1_spatial_gate_mode=dcre_cfg.get(
                "arcfg_v1_spatial_gate_mode", "binary"
            ),
            arcfg_v1_conflict_mask_enabled=dcre_cfg.get(
                "arcfg_v1_conflict_mask_enabled", False
            ),
            arcfg_v1_operator_eta_enabled=dcre_cfg.get(
                "arcfg_v1_operator_eta_enabled", False
            ),
            arcfg_v1_force_5branch=dcre_cfg.get(
                "arcfg_v1_force_5branch", False
            ),
            # GeoCFG-Cluster Component B
            mbt_cluster_enabled=dcre_cfg.get("mbt_cluster_enabled", False),
            mbt_cluster_block_size=dcre_cfg.get("mbt_cluster_block_size", 4),
            mbt_density_table_path=dcre_cfg.get("mbt_density_table_path", ""),
            mbt_density_top_frac=dcre_cfg.get("mbt_density_top_frac", 1.0),
            mbt_antithetic_pairing=dcre_cfg.get("mbt_antithetic_pairing", False),
            mbt_boundary_eps=dcre_cfg.get("mbt_boundary_eps", 0.0),
            # Ablation knob: bypass ResEdit's per-scale gated residual.
            disable_resedit=dcre_cfg.get("disable_resedit", False),
        )
    elif method == "bitresedit":
        # Self-contained, mask-only BitEdit + ResEdit editor — the
        # canonical full-method row of the BitResEdit ablation table
        # (formerly v1_x1_x0_x3_forward). Reads only the few knobs it
        # actually consumes; defaults match evaluation/conf/edit/bitresedit.yaml.
        from ResidualEdit.bitresedit import BitResEdit

        edit = cfg.edit
        # composite_blur_* in bitresedit.yaml is the DCRE-style alias for
        # gt_mask_blur_*; honour it when present so hp-search overrides via
        # the public DCRE knob name still reach BitResEdit.
        gt_blur_kernel = edit.get("gt_mask_blur_kernel", None)
        if gt_blur_kernel is None:
            gt_blur_kernel = edit.get("composite_blur_kernel", 5)
        gt_blur_sigma = edit.get("gt_mask_blur_sigma", None)
        if gt_blur_sigma is None:
            gt_blur_sigma = edit.get("composite_blur_sigma", 2.0)
        return BitResEdit(
            model=infinity,
            vae=vae,
            text_encoder=text_encoder,
            text_tokenizer=text_tokenizer,
            device=device,
            dtype=dtype,
            arcfg_eta=edit.get("arcfg_eta", 3.0),
            arcfg_eta_anneal_schedule=edit.get("arcfg_eta_anneal_schedule", "linear_decay"),
            arcfg_eta_clamp=edit.get("arcfg_eta_clamp", 7.0),
            arcfg_kl_delta=edit.get("arcfg_kl_delta", 1.0),
            arcfg_l_inf_clamp=edit.get("arcfg_l_inf_clamp", 7.0),
            arcfg_conflict_kappa=edit.get("arcfg_conflict_kappa", 0.05),
            arcfg_v1_operator_eta_enabled=edit.get(
                "arcfg_v1_operator_eta_enabled", False
            ),
            arcfg_v1_conflict_mask_enabled=edit.get(
                "arcfg_v1_conflict_mask_enabled", False
            ),
            gt_mask_dilation_kernel=edit.get("gt_mask_dilation_kernel", 9),
            gt_mask_blur_kernel=gt_blur_kernel,
            gt_mask_blur_sigma=gt_blur_sigma,
            apply_soft_mask=edit.get("apply_soft_mask", False),
            soft_mask_temperature=edit.get("soft_mask_temperature", 10.0),
            soft_mask_threshold=edit.get("soft_mask_threshold", 0.5),
        )
    elif method == "isrr":
        from AREdit.isrr import ISRR

        return ISRR(
            model=infinity,
            vae=vae,
            text_encoder=text_encoder,
            text_tokenizer=text_tokenizer,
            device=device,
            dtype=dtype,
        )
    elif method == "pmc_mpt":
        from AREdit.pmc_mpt import PMC_MPT

        return PMC_MPT(
            model=infinity,
            vae=vae,
            text_encoder=text_encoder,
            text_tokenizer=text_tokenizer,
            device=device,
            dtype=dtype,
        )
    elif method == "rl_editor":
        # Plan §3185-3189 / Task 1.7: Stage-1 (and later Stage-2/3) editor
        # wrapped for the PIE-Bench eval harness. Stage 1 evals leave
        # ``controller=None`` so edit_image reduces to a deterministic
        # commit-only AR decode under the trained LoRA + source-cross-
        # attn adapter loaded from ``adapter_ckpt``.
        from pathlib import Path

        from var_editing_with_rl.rl_editor import RLEditor

        edit_cfg = cfg.edit
        adapter_ckpt = edit_cfg.get("adapter_ckpt", None)
        if adapter_ckpt is None:
            raise ValueError(
                "method=rl_editor requires edit.adapter_ckpt (path to a "
                "Stage-1 / Stage-1.5 adapter checkpoint)."
            )
        return RLEditor(
            model=infinity,
            vae=vae,
            text_encoder=text_encoder,
            text_tokenizer=text_tokenizer,
            adapter_ckpt=Path(adapter_ckpt),
            controller=None,
            device=device,
            dtype=dtype,
        )
    else:
        raise ValueError(
            f"Unknown editing method: {method}. Supported: aredit, avsi_robust, sfde, csas, dcre, dcre_scope, bitresedit, isrr, pmc_mpt, rl_editor"
        )


def call_edit_image(
    editor: Any,
    method: str,
    image: torch.Tensor,
    source_prompt: str,
    target_prompt: str,
    cfg: DictConfig,
    scale_schedule: list,
    gt_mask: Optional[torch.Tensor] = None,
    return_intermediates: bool = False,
    *,
    original_prompt_raw: Optional[str] = None,
    editing_prompt_raw: Optional[str] = None,
    blended_word: Optional[str] = None,
    editing_type_id: Optional[str] = None,
    editing_instruction: Optional[str] = None,
):
    """Call the edit_image method with method-specific parameters.

    Args:
        editor: The editor instance
        method: Name of the editing method
        image: Input image tensor
        source_prompt: The source prompt (bracket-stripped — text-encoder safe)
        target_prompt: The target prompt (bracket-stripped — text-encoder safe)
        cfg: The Hydra configuration
        scale_schedule: The scale schedule for generation
        gt_mask: Optional ground-truth mask tensor [H, W] for AREdit (1=edit, 0=preserve)
        return_intermediates: If True, return (edited_image, intermediates_dict)
        original_prompt_raw: Bracket-preserving source prompt for the
            GeoCFG-A2 (``arcfg_mode=ep_ctarcfg``) edit-phrase parser.
            Consumed only by ``method == "dcre"``; ignored otherwise.
        editing_prompt_raw: Bracket-preserving target prompt — same
            constraint as above.
        blended_word: PIE-Bench-style blended-word annotation (optional).
            Forwarded as a hint to the parser.
        editing_type_id: PIE-Bench category id (string). Recorded for
            offline slicing only — never consumed by the algorithm
            (plan §3.4 / §4.6).

    Returns:
        The edited image tensor, or (edited_image, intermediates) if return_intermediates
    """
    edit_cfg = cfg.edit

    if method == "aredit":
        return editor.edit_image(
            image=image,
            source_prompt=source_prompt,
            target_prompt=target_prompt,
            cfg=edit_cfg.cfg,
            tau=edit_cfg.tau,
            top_k=edit_cfg.top_k,
            top_p=edit_cfg.top_p,
            gamma=edit_cfg.gamma,
            threshold=edit_cfg.threshold,
            mask_mode=edit_cfg.mask_mode,
            seed=cfg.runtime.seed,
            scale_schedule=scale_schedule,
            gt_mask=gt_mask,
            return_intermediates=return_intermediates,
            reassemble_cutoff=edit_cfg.get("reassemble_cutoff", None),
        )
    elif method == "avsi_robust":
        return editor.edit_image(
            image=image,
            source_prompt=source_prompt,
            target_prompt=target_prompt,
            cfg=edit_cfg.cfg,
            tau=edit_cfg.tau,
            top_k=edit_cfg.top_k,
            top_p=edit_cfg.top_p,
            enable_mask_tracking=edit_cfg.get("enable_mask_tracking", True),
            enable_dma=edit_cfg.get("enable_dma", True),
            enable_kvh=edit_cfg.get("enable_kvh", True),
            enable_head_selection=edit_cfg.get("enable_head_selection", True),
            mask_threshold=edit_cfg.get("mask_threshold", 0.5),
            min_mask_ratio=edit_cfg.get("min_mask_ratio", 0.01),
            negative_prompt=edit_cfg.get("negative_prompt", ""),
            seed=cfg.runtime.seed,
            scale_schedule=scale_schedule,
            freeze_background_until=edit_cfg.get("freeze_background_until", None),
        )
    elif method == "dcre":
        # GeoCFG-A2 (plan §3.1) requires cfg_insertion_layer == 0 so the
        # per-prompt log-odds are cleanly recoverable from the head. Use
        # dot-notation (matches load_models at line 44) so a missing key in
        # the model config fails fast at startup instead of silently
        # defaulting to 0 and masking a misconfiguration. The value is
        # then forwarded into ``edit_image`` so its precondition check can
        # raise on a non-zero override.
        cfg_insertion_layer = int(cfg.model.cfg_insertion_layer)
        return editor.edit_image(
            image=image,
            source_prompt=source_prompt,
            target_prompt=target_prompt,
            cfg=edit_cfg.cfg,
            tau=edit_cfg.tau,
            top_k=edit_cfg.top_k,
            top_p=edit_cfg.top_p,
            gamma=edit_cfg.gamma,
            negative_prompt=edit_cfg.get("negative_prompt", ""),
            seed=cfg.runtime.seed,
            scale_schedule=scale_schedule,
            cfg_insertion_layer=cfg_insertion_layer,
            gt_mask=gt_mask,
            use_gt_mask_for_editing=edit_cfg.get("use_gt_mask", False),
            return_intermediates=return_intermediates,
            gt_mask_dilation_kernel=edit_cfg.get("gt_mask_dilation_kernel", 9),
            gt_mask_blur_kernel=edit_cfg.get("gt_mask_blur_kernel", None),
            gt_mask_blur_sigma=edit_cfg.get("gt_mask_blur_sigma", None),
            # GeoCFG-A2 parser inputs — consumed only when arcfg_mode='ep_ctarcfg'.
            original_prompt_raw=original_prompt_raw,
            editing_prompt_raw=editing_prompt_raw,
            blended_word=blended_word,
            editing_type_id=editing_type_id,
        )
    elif method == "dcre_scope":
        # DCREScope signature matches DCRE with additional SCOPE state kept on
        # the editor instance (already set in create_editor). Always request
        # intermediates when the caller wants them so we can persist the
        # final replacement gate.
        return editor.edit_image(
            image=image,
            source_prompt=source_prompt,
            target_prompt=target_prompt,
            cfg=edit_cfg.cfg,
            tau=edit_cfg.tau,
            top_k=edit_cfg.top_k,
            top_p=edit_cfg.top_p,
            gamma=edit_cfg.gamma,
            negative_prompt=edit_cfg.get("negative_prompt", ""),
            seed=cfg.runtime.seed,
            scale_schedule=scale_schedule,
            gt_mask=gt_mask,
            use_gt_mask_for_editing=edit_cfg.get("use_gt_mask", False),
            return_intermediates=return_intermediates,
            gt_mask_dilation_kernel=edit_cfg.get("gt_mask_dilation_kernel", 9),
            gt_mask_blur_kernel=edit_cfg.get("gt_mask_blur_kernel", None),
            gt_mask_blur_sigma=edit_cfg.get("gt_mask_blur_sigma", None),
        )
    elif method == "bitresedit":
        # BitResEdit is mask-only; refuse to call it without gt_mask so
        # the failure mode is clear (instead of letting edit_image raise
        # deep inside the AR loop).
        if gt_mask is None:
            raise ValueError(
                "method='bitresedit' is mask-only — gt_mask is required."
            )
        return editor.edit_image(
            image=image,
            source_prompt=source_prompt,
            target_prompt=target_prompt,
            gt_mask=gt_mask,
            cfg=edit_cfg.cfg,
            tau=edit_cfg.tau,
            top_k=edit_cfg.top_k,
            top_p=edit_cfg.top_p,
            negative_prompt=edit_cfg.get("negative_prompt", ""),
            seed=cfg.runtime.seed,
            scale_schedule=scale_schedule,
            return_intermediates=return_intermediates,
            # Bracket-preserving prompts feed parse_edit_phrases when
            # arcfg_v1_operator_eta_enabled is True; harmless otherwise.
            original_prompt_raw=original_prompt_raw,
            editing_prompt_raw=editing_prompt_raw,
            blended_word=blended_word,
            editing_type_id=editing_type_id,
        )
    elif method in ("sfde", "csas", "isrr", "pmc_mpt"):
        return editor.edit_image(
            image=image,
            source_prompt=source_prompt,
            target_prompt=target_prompt,
            cfg=edit_cfg.cfg,
            tau=edit_cfg.tau,
            top_k=edit_cfg.top_k,
            top_p=edit_cfg.top_p,
            gamma=edit_cfg.gamma,
            negative_prompt=edit_cfg.get("negative_prompt", ""),
            # threshold=edit_cfg.threshold,
            # mask_mode=edit_cfg.mask_mode,
            seed=cfg.runtime.seed,
            scale_schedule=scale_schedule,
            gt_mask=gt_mask,
            return_intermediates=return_intermediates,
        )
    elif method == "rl_editor":
        # RLEditor.edit_image takes (source_image, editing_prompt, mask=None,
        # seed=...) and derives its own scale schedule from the source shape;
        # ignore the caller's pre-built schedule. gt_mask comes in as
        # [H, W] from run_pie_bench.py; expand to [B=1, 1, H, W].
        #
        # IMPORTANT — train/test prompt convention. Stage 1 training feeds
        # the imperative ``instruction`` from each row's JSONL
        # (var_editing_with_rl.trainer_stage1:132). The PIE-Bench harness
        # default ``target_prompt`` is the bracket-stripped *editing_prompt*
        # (full target caption like "a slanted rusty mountain bicycle...")
        # — a different text distribution than instructions
        # ("Make the frame rusty"). Prefer ``editing_instruction`` when
        # supplied; fall back to ``target_prompt`` only when the caller
        # cannot provide the instruction.
        text_input = editing_instruction or target_prompt
        mask = None
        if gt_mask is not None:
            m = gt_mask
            while m.dim() < 4:
                m = m.unsqueeze(0)
            mask = m
        return editor.edit_image(
            source_image=image,
            editing_prompt=text_input,
            mask=mask,
            seed=cfg.runtime.seed,
            cfg=edit_cfg.cfg,
            max_resamples=edit_cfg.get("max_resamples", 2),
            max_total_resamples=edit_cfg.get("max_total_resamples", 6),
            max_rollbacks=edit_cfg.get("max_rollbacks", 1),
        )
    else:
        raise ValueError(f"Unknown editing method: {method}")


# ---------------------------------------------------------------------------
# Metric names (shared with run_full_eval.py for HTML report generation)
# ---------------------------------------------------------------------------
PIE_BENCH_METRICS = [
    "structure_distance",
    "psnr_unedit_part",
    "lpips_unedit_part",
    "mse_unedit_part",
    "ssim_unedit_part",
    "clip_similarity_source_image",
    "clip_similarity_target_image",
    "clip_similarity_target_image_edit_part",
]

BLUR_METRICS = [
    "vol",  # variance of Laplacian
    "tenengrad",
    "brenner",
    "cpbd",
]

ARTIFACT_COMPONENT_METRICS = [
    "niqe",
    "brisque",
    "lpips_bg",
    "gmsd_bg",
    "musiq",
]

ARTIFACT_METRICS = ARTIFACT_COMPONENT_METRICS + ["artifact_score"]

# PIE-Bench category names
CATEGORY_NAMES = {
    "0": "Random",
    "1": "Change Object",
    "2": "Add Object",
    "3": "Delete Object",
    "4": "Alter Parts",
    "5": "Change Pose",
    "6": "Change Color",
    "7": "Change Material",
    "8": "Change Background",
    "9": "Change Style",
}


def generate_html_report(
    rows: List[Dict[str, Any]],
    summary: Dict[str, Dict[str, float]],
    items: Dict[str, Any],
    data_path: Path,
    output_images_dir: Path,
    output_dir: Path,
    max_examples_per_category: int = 10,
) -> None:
    """Generate an HTML webpage summarizing the evaluation results.

    The webpage contains three sections:
    1. Evaluation metrics summary table (overall + per-category)
    2. Worst editing examples per category (sorted by clip_similarity_target_image ascending)
    3. Best editing examples per category (sorted by clip_similarity_target_image descending)

    Each example shows: source/target prompts, source/edited images, and three metrics.
    """
    import base64
    import html as html_module
    from io import BytesIO

    html_path = output_dir / "evaluation_report.html"
    src_folder = data_path / "annotation_images"

    # Group rows by category
    rows_by_category: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        cat = str(r.get("category", "unknown"))
        rows_by_category.setdefault(cat, []).append(r)

    def _format_val(val: float) -> str:
        return f"{val:.4f}" if np.isfinite(val) else "N/A"

    def _image_to_base64(img_path: Path, max_size: int = 256) -> str:
        """Load image, resize, and convert to base64 data URI."""
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                # Resize maintaining aspect ratio
                img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                buffer = BytesIO()
                img.save(buffer, format="JPEG", quality=85)
                b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
                return f"data:image/jpeg;base64,{b64}"
        except Exception:
            return ""

    def _render_example_card(row: Dict[str, Any], rank: int, is_best: bool) -> str:
        """Render HTML for a single example card."""
        file_id = row["file_id"]
        item = items.get(file_id, {})
        image_path = item.get("image_path", "")
        src_prompt = html_module.escape(item.get("original_prompt", "").replace("[", "").replace("]", ""))
        tgt_prompt = html_module.escape(item.get("editing_prompt", "").replace("[", "").replace("]", ""))

        # Get image paths
        src_img_path = src_folder / image_path
        edited_img_path = output_images_dir / image_path

        src_b64 = _image_to_base64(src_img_path) if src_img_path.exists() else ""
        edited_b64 = _image_to_base64(edited_img_path) if edited_img_path.exists() else ""

        # Extract the three metrics
        clip_src = row.get("clip_similarity_source_image", float("nan"))
        clip_tgt = row.get("clip_similarity_target_image", float("nan"))
        clip_tgt_edit = row.get("clip_similarity_target_image_edit_part", float("nan"))

        rank_label = "Best" if is_best else "Worst"
        card_class = "best-card" if is_best else "worst-card"

        return f"""
        <div class="example-card {card_class}">
            <div class="card-header">
                <span class="rank">#{rank} {rank_label}</span>
                <span class="file-id">ID: {html_module.escape(file_id)}</span>
            </div>
            <div class="prompts">
                <div class="prompt"><strong>Source:</strong> {src_prompt}</div>
                <div class="prompt"><strong>Target:</strong> {tgt_prompt}</div>
            </div>
            <div class="images">
                <div class="image-container">
                    <img src="{src_b64}" alt="Source Image" onerror="this.style.display='none'">
                    <div class="image-label">Source</div>
                </div>
                <div class="image-container">
                    <img src="{edited_b64}" alt="Edited Image" onerror="this.style.display='none'">
                    <div class="image-label">Edited</div>
                </div>
            </div>
            <div class="metrics">
                <div class="metric">
                    <span class="metric-name">CLIP (src)</span>
                    <span class="metric-value">{_format_val(clip_src)}</span>
                </div>
                <div class="metric">
                    <span class="metric-name">CLIP (tgt)</span>
                    <span class="metric-value highlight">{_format_val(clip_tgt)}</span>
                </div>
                <div class="metric">
                    <span class="metric-name">CLIP (tgt edit)</span>
                    <span class="metric-value">{_format_val(clip_tgt_edit)}</span>
                </div>
            </div>
        </div>
        """

    def _render_category_section(cat: str, cat_rows: List[Dict[str, Any]], section_type: str) -> str:
        """Render HTML for worst or best examples in a category."""
        # Sort by clip_similarity_target_image
        valid_rows = [
            r
            for r in cat_rows
            if "clip_similarity_target_image" in r
            and np.isfinite(float(r.get("clip_similarity_target_image", float("nan"))))
        ]

        if not valid_rows:
            return ""

        is_best = section_type == "best"
        sorted_rows = sorted(
            valid_rows,
            key=lambda r: float(r.get("clip_similarity_target_image", 0)),
            reverse=is_best,
        )

        # Determine number of examples to show: min(available, max_examples_per_category)
        n_examples = min(len(sorted_rows), max_examples_per_category)
        selected_rows = sorted_rows[:n_examples]

        cards_html = ""
        for i, row in enumerate(selected_rows, 1):
            cards_html += _render_example_card(row, i, is_best)

        section_title = "Best" if is_best else "Worst"
        section_class = "best-section" if is_best else "worst-section"
        cat_name = CATEGORY_NAMES.get(cat, "Unknown")

        return f"""
        <div class="category-section {section_class}">
            <h3>Category {html_module.escape(cat)} ({html_module.escape(cat_name)}): {section_title} {n_examples} Examples</h3>
            <div class="examples-grid">
                {cards_html}
            </div>
        </div>
        """

    # Build the metrics summary table
    def _build_metrics_table() -> str:
        table_rows = ""
        cats = sorted(k for k in summary if k != "overall")

        # Header row with metric names
        header_cells = "<th>Category</th>"
        for m in PIE_BENCH_METRICS:
            header_cells += f"<th>{html_module.escape(m)}</th>"

        # Data rows for each category
        for cat in cats:
            cat_name = CATEGORY_NAMES.get(cat, "Unknown")
            row_cells = f"<td class='cat-cell'>Cat {html_module.escape(cat)} ({html_module.escape(cat_name)})</td>"
            for m in PIE_BENCH_METRICS:
                val = summary.get(cat, {}).get(m, float("nan"))
                row_cells += f"<td>{_format_val(val)}</td>"
            table_rows += f"<tr>{row_cells}</tr>"

        # Overall row
        overall_cells = "<td class='cat-cell overall-cell'><strong>Overall</strong></td>"
        for m in PIE_BENCH_METRICS:
            val = summary.get("overall", {}).get(m, float("nan"))
            overall_cells += f"<td class='overall-cell'><strong>{_format_val(val)}</strong></td>"
        table_rows += f"<tr class='overall-row'>{overall_cells}</tr>"

        return f"""
        <table class="metrics-table">
            <thead><tr>{header_cells}</tr></thead>
            <tbody>{table_rows}</tbody>
        </table>
        """

    def _build_blur_artifact_table() -> str:
        table_rows = ""
        cats = sorted(k for k in summary if k != "overall")
        metrics = BLUR_METRICS + ARTIFACT_METRICS

        header_cells = "<th>Category</th>"
        for m in metrics:
            header_cells += f"<th>{html_module.escape(m)}</th>"

        for cat in cats:
            cat_name = CATEGORY_NAMES.get(cat, "Unknown")
            row_cells = f"<td class='cat-cell'>Cat {html_module.escape(cat)} ({html_module.escape(cat_name)})</td>"
            for m in metrics:
                val = summary.get(cat, {}).get(m, float("nan"))
                row_cells += f"<td>{_format_val(val)}</td>"
            table_rows += f"<tr>{row_cells}</tr>"

        overall_cells = "<td class='cat-cell overall-cell'><strong>Overall</strong></td>"
        for m in metrics:
            val = summary.get("overall", {}).get(m, float("nan"))
            overall_cells += f"<td class='overall-cell'><strong>{_format_val(val)}</strong></td>"
        table_rows += f"<tr class='overall-row'>{overall_cells}</tr>"

        return f"""
        <table class="metrics-table">
            <thead><tr>{header_cells}</tr></thead>
            <tbody>{table_rows}</tbody>
        </table>
        """

    # Build worst examples section for all categories
    worst_sections = ""
    for cat in sorted(rows_by_category.keys()):
        worst_sections += _render_category_section(cat, rows_by_category[cat], "worst")

    # Build best examples section for all categories
    best_sections = ""
    for cat in sorted(rows_by_category.keys()):
        best_sections += _render_category_section(cat, rows_by_category[cat], "best")

    # Assemble the full HTML
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Evaluation Report - PIE-Bench</title>
    <style>
        * {{
            box-sizing: border-box;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
            color: #333;
        }}
        h1, h2, h3 {{
            color: #2c3e50;
        }}
        h1 {{
            text-align: center;
            border-bottom: 2px solid #3498db;
            padding-bottom: 10px;
        }}
        .section {{
            background: white;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .metrics-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 12px;
            overflow-x: auto;
            display: block;
        }}
        .metrics-table th, .metrics-table td {{
            padding: 8px 12px;
            text-align: right;
            border: 1px solid #ddd;
        }}
        .metrics-table th {{
            background-color: #3498db;
            color: white;
            font-weight: 600;
        }}
        .metrics-table tr:nth-child(even) {{
            background-color: #f8f9fa;
        }}
        .metrics-table tr:hover {{
            background-color: #e8f4fc;
        }}
        .cat-cell {{
            text-align: left !important;
            font-weight: 500;
        }}
        .overall-row {{
            background-color: #fff3cd !important;
        }}
        .overall-cell {{
            background-color: #fff3cd;
        }}
        .category-section {{
            margin-top: 20px;
        }}
        .category-section h3 {{
            margin-bottom: 15px;
            padding: 10px;
            border-radius: 4px;
        }}
        .worst-section h3 {{
            background-color: #f8d7da;
            color: #721c24;
        }}
        .best-section h3 {{
            background-color: #d4edda;
            color: #155724;
        }}
        .examples-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(400px, 1fr));
            gap: 20px;
        }}
        .example-card {{
            background: white;
            border-radius: 8px;
            padding: 15px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            border-left: 4px solid;
        }}
        .worst-card {{
            border-left-color: #dc3545;
        }}
        .best-card {{
            border-left-color: #28a745;
        }}
        .card-header {{
            display: flex;
            justify-content: space-between;
            margin-bottom: 10px;
            font-size: 14px;
        }}
        .rank {{
            font-weight: bold;
        }}
        .worst-card .rank {{
            color: #dc3545;
        }}
        .best-card .rank {{
            color: #28a745;
        }}
        .file-id {{
            color: #6c757d;
            font-family: monospace;
        }}
        .prompts {{
            margin-bottom: 10px;
            font-size: 13px;
        }}
        .prompt {{
            margin-bottom: 5px;
            line-height: 1.4;
        }}
        .images {{
            display: flex;
            gap: 10px;
            margin-bottom: 10px;
        }}
        .image-container {{
            flex: 1;
            text-align: center;
        }}
        .image-container img {{
            max-width: 100%;
            max-height: 200px;
            border-radius: 4px;
            border: 1px solid #ddd;
        }}
        .image-label {{
            font-size: 12px;
            color: #6c757d;
            margin-top: 5px;
        }}
        .metrics {{
            display: flex;
            gap: 15px;
            justify-content: center;
            flex-wrap: wrap;
        }}
        .metric {{
            text-align: center;
            padding: 8px 12px;
            background: #f8f9fa;
            border-radius: 4px;
        }}
        .metric-name {{
            display: block;
            font-size: 11px;
            color: #6c757d;
        }}
        .metric-value {{
            display: block;
            font-size: 14px;
            font-weight: 600;
            font-family: monospace;
        }}
        .metric-value.highlight {{
            color: #3498db;
        }}
        .summary-info {{
            text-align: center;
            color: #6c757d;
            margin-bottom: 20px;
        }}
    </style>
</head>
<body>
    <h1>PIE-Bench Evaluation Report</h1>
    <div class="summary-info">
        Total evaluated examples: {len(rows)} | Categories: {len(rows_by_category)}
    </div>

    <div class="section">
        <h2>1. Evaluation Metrics Summary</h2>
        <h3>PIE-Bench Metrics</h3>
        {_build_metrics_table()}
        <h3 style="margin-top: 20px;">Blur & Artifact Metrics</h3>
        {_build_blur_artifact_table()}
    </div>

    <div class="section">
        <h2>2. Worst Editing Examples (by CLIP Target Image Similarity)</h2>
        <p style="color: #6c757d;">Examples with the lowest clip_similarity_target_image scores per category.</p>
        {worst_sections if worst_sections else "<p>No examples available.</p>"}
    </div>

    <div class="section">
        <h2>3. Best Editing Examples (by CLIP Target Image Similarity)</h2>
        <p style="color: #6c757d;">Examples with the highest clip_similarity_target_image scores per category.</p>
        {best_sections if best_sections else "<p>No examples available.</p>"}
    </div>

    <footer style="text-align: center; color: #6c757d; margin-top: 40px; padding: 20px;">
        Generated by PIE-Bench Evaluation Script
    </footer>
</body>
</html>
"""

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    logger.info(f"[Results] HTML evaluation report saved to {html_path}")


# ---------------------------------------------------------------------------
# Comparison figure generation
# ---------------------------------------------------------------------------


def create_comparison_figure(
    src_scale_images: List[Image.Image],
    edit_scale_images: List[Image.Image],
    key: str,
    source_prompt: str,
    target_prompt: str,
    save_path: Path,
    change_ratios: Optional[List[float]] = None,
    row_metrics: Optional[Dict[str, Any]] = None,
    scale_info: Optional[List[dict]] = None,
) -> None:
    """Create and save a scale-by-scale comparison figure.

    Layout: N rows (one per scale) × 2 columns (original | edited).
    Source images are reconstructed from cache at each scale.
    Edited images are reconstructed from intermediates at each scale.
    """
    import textwrap

    n_scales = len(src_scale_images)
    fig, axes = plt.subplots(n_scales, 2, figsize=(8, 3.5 * n_scales))

    # Handle single-scale edge case
    if n_scales == 1:
        axes = axes.reshape(1, 2)

    for row in range(n_scales):
        src_img = src_scale_images[row]
        edit_img = edit_scale_images[row]
        # Use actual pixel dimensions from the PIL image
        sw, sh = src_img.size  # PIL returns (width, height)

        # Build resolution string from scale_info if available, else from image
        if scale_info is not None and row < len(scale_info):
            res_str = scale_info[row].get("resolution", f"{sh}×{sw}")
        else:
            res_str = f"{sh}×{sw}"

        axes[row, 0].imshow(src_img)
        axes[row, 0].set_title(f"Original — Scale {row} ({res_str})", fontsize=9)
        axes[row, 0].axis("off")

        # Build edited title with change ratio and method-specific info
        edit_title = f"Edited — Scale {row} ({res_str})"
        if change_ratios is not None and row < len(change_ratios):
            edit_title += f", Δ={change_ratios[row] * 100:.1f}%"

        # Append method-specific extras from scale_info
        if scale_info is not None and row < len(scale_info):
            info = scale_info[row]
            extras = []
            if "band" in info:
                extras.append(f"band={info['band']}")
            if "gate_mean" in info:
                extras.append(f"gate={info['gate_mean'] * 100:.1f}%")
            if "tag" in info:
                extras.append(info["tag"])
            if "consensus_edit_ratio" in info:
                extras.append(f"consensus Δ={info['consensus_edit_ratio'] * 100:.1f}%")
            if "avg_consensus" in info:
                extras.append(f"avg_cons={info['avg_consensus']:.3f}")
            if extras:
                edit_title += f" [{', '.join(extras)}]"

        axes[row, 1].imshow(edit_img)
        axes[row, 1].set_title(edit_title, fontsize=9)
        axes[row, 1].axis("off")

    # Title — wrap long prompts so they are fully visible
    wrap_width = 100  # characters per line for prompt wrapping
    src_wrapped = textwrap.fill(f"Src: {source_prompt}", width=wrap_width)
    tgt_wrapped = textwrap.fill(f"Tgt: {target_prompt}", width=wrap_width)

    title_lines = [f"Key: {key}", src_wrapped, tgt_wrapped]

    if row_metrics:
        # Short display names so the metrics line fits in one row
        short_names = {
            "clip_similarity_target_image": "CLIP_tgt",
            "clip_similarity_target_image_edit_part": "CLIP_tgt_edit",
            "artifact_score": "artifact",
        }
        metric_strs = []
        for m in [
            "clip_similarity_target_image",
            "clip_similarity_target_image_edit_part",
            "artifact_score",
        ]:
            v = row_metrics.get(m)
            if v is not None and v != "nan":
                label = short_names.get(m, m)
                metric_strs.append(f"{label}: {float(v):.4f}")
        if metric_strs:
            title_lines.append(" | ".join(metric_strs))

    title_text = "\n".join(title_lines)
    n_title_lines = title_text.count("\n") + 1
    # Reserve more top space when the title has many lines
    top_margin = max(0.88, 1.0 - 0.02 * n_title_lines)

    fig.suptitle(title_text, fontsize=8, y=0.99, va="top")
    fig.tight_layout(rect=[0, 0, 1, top_margin])

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _generate_one_figure(args: Tuple) -> Optional[str]:
    """Worker function to generate a single comparison figure.

    Returns the key on success, or None on failure.
    """
    (
        key,
        image_path,
        original_prompt,
        editing_prompt,
        output_images_dir_str,
        comparisons_dir_str,
        row_metrics,
    ) = args

    output_images_dir = Path(output_images_dir_str)
    comparisons_dir = Path(comparisons_dir_str)

    # Load per-scale images from saved directory
    scale_dir = output_images_dir / "scale_images" / Path(image_path).parent / Path(image_path).stem

    # Auto-detect number of scales from saved files
    src_scale_images = []
    edit_scale_images = []
    si = 0
    while True:
        src_scale_path = scale_dir / f"src_scale_{si}.png"
        edit_scale_path = scale_dir / f"edit_scale_{si}.png"
        if not src_scale_path.exists() or not edit_scale_path.exists():
            break
        src_scale_images.append(Image.open(src_scale_path).convert("RGB"))
        edit_scale_images.append(Image.open(edit_scale_path).convert("RGB"))
        si += 1

    if si == 0:
        has_any_src = any(scale_dir.glob("src_scale_*.png"))
        has_any_edit = any(scale_dir.glob("edit_scale_*.png"))
        missing_desc = "edited" if has_any_src and not has_any_edit else "source and edited"
        raise RuntimeError(
            f"Missing per-scale images for key {key} in {scale_dir}. "
            f"Could not find the required {missing_desc} per-scale PNGs. "
            "Please delete existing edited images and re-run inference "
            "to generate per-scale reconstructions."
        )

    # Load change ratios if available
    change_ratios = None
    ratios_path = scale_dir / "change_ratios.json"
    if ratios_path.exists():
        with open(ratios_path) as f:
            change_ratios = json.load(f)

    # Load scale info if available
    scale_info = None
    info_path = scale_dir / "scale_info.json"
    if info_path.exists():
        with open(info_path) as f:
            scale_info = json.load(f)

    # Mirror directory structure in comparisons
    save_path = comparisons_dir / Path(image_path).with_suffix(".png")

    create_comparison_figure(
        src_scale_images=src_scale_images,
        edit_scale_images=edit_scale_images,
        key=key,
        source_prompt=original_prompt,
        target_prompt=editing_prompt,
        save_path=save_path,
        change_ratios=change_ratios,
        row_metrics=row_metrics,
        scale_info=scale_info,
    )
    return key


def save_comparison_figures(
    items: Dict[str, Any],
    output_images_dir: Path,
    comparisons_dir: Path,
    metrics_rows: List[Dict[str, Any]],
) -> None:
    """Generate comparison figures using per-scale reconstructed images (parallel)."""
    logger.info("\n[Comparisons] Generating scale-by-scale comparison figures...")

    # Build lookup for metric rows
    metrics_by_key = {r["file_id"]: r for r in metrics_rows}

    # Prepare tasks
    tasks = []
    for key, item in items.items():
        image_path = item["image_path"]
        tgt_path = output_images_dir / image_path
        if not tgt_path.exists():
            continue

        original_prompt = item["original_prompt"].replace("[", "").replace("]", "")
        editing_prompt = item["editing_prompt"].replace("[", "").replace("]", "")

        tasks.append(
            (
                key,
                image_path,
                original_prompt,
                editing_prompt,
                str(output_images_dir),
                str(comparisons_dir),
                metrics_by_key.get(key),
            )
        )

    if not tasks:
        logger.info("[Comparisons] No figures to generate.")
        return

    n_workers = max(1, min(mp.cpu_count() // 5 * 4, len(tasks)))
    logger.info(f"[Comparisons] Generating {len(tasks)} figures with {n_workers}/{mp.cpu_count()} workers...")

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    with mp.Pool(n_workers) as pool:
        results = pool.map(_generate_one_figure, tasks)

    count = sum(1 for r in results if r is not None)
    logger.info(f"[Comparisons] Saved {count} comparison figures to {comparisons_dir}")
