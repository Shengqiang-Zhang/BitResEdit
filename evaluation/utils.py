"""Shared utilities for evaluation scripts.

Contains model loading, editor creation, and image editing dispatch functions
used by both run_pie_bench.py and run_full_eval.py.
"""

import time
from typing import Any, Optional, Tuple

import torch
from omegaconf import DictConfig


def load_models(cfg: DictConfig) -> Tuple[Any, Any, Any, Any]:
    """Load all required models."""
    import argparse

    from tools.run_infinity import (
        load_tokenizer,
        load_transformer,
        load_visual_tokenizer,
    )

    print("[Loading models...]")
    start_time = time.time()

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
        checkpoint_type="torch",
        seed=cfg.runtime.seed,
        bf16=1 if cfg.runtime.bf16 else 0,
        enable_model_cache=True,
    )

    # Load text encoder
    print("[Loading tokenizer and text encoder]")
    text_tokenizer, text_encoder = load_tokenizer(t5_path=cfg.model.t5_path)

    # Load VAE
    print("[Loading VAE]")
    vae = load_visual_tokenizer(model_args)

    # Load Infinity transformer
    print("[Loading Infinity transformer]")
    infinity = load_transformer(vae, model_args)

    load_time = time.time() - start_time
    print(f"[Models loaded in {load_time:.2f}s]")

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
            # Forward DCRE-specific config so CLI edit overrides affect
            # attention-guided elastic gating and mask behavior.
            gate_temperature=dcre_cfg.get("gate_temperature", 5.0),
            gate_bias=dcre_cfg.get("gate_bias", 0.0),
            residual_scale=dcre_cfg.get("residual_scale", 1.0),
            enable_cross_attn_mask_constraint=dcre_cfg.get(
                "enable_cross_attn_mask_constraint", True
            ),
            cross_attn_mask_quantile=dcre_cfg.get(
                "cross_attn_mask_quantile", 0.75
            ),
            cross_attn_mask_max_resolution=dcre_cfg.get(
                "cross_attn_mask_max_resolution", 64
            ),
            cross_attn_keep_components=dcre_cfg.get(
                "cross_attn_keep_components", 1
            ),
            cross_attn_mask_mode=dcre_cfg.get("cross_attn_mask_mode", None),
            composite_blur_kernel=dcre_cfg.get("composite_blur_kernel", 5),
            composite_blur_sigma=dcre_cfg.get("composite_blur_sigma", 2.0),
            soft_mask_temperature=dcre_cfg.get("soft_mask_temperature", 10.0),
            soft_mask_threshold=dcre_cfg.get("soft_mask_threshold", 0.5),
            elastic_gating_alpha=dcre_cfg.get("elastic_gating_alpha", 1.0),
            elastic_gating_alpha_decay=dcre_cfg.get(
                "elastic_gating_alpha_decay", False
            ),
            elastic_gating_max_resolution=dcre_cfg.get(
                "elastic_gating_max_resolution", 64
            ),
            elastic_gating_src_suppression_beta=dcre_cfg.get(
                "elastic_gating_src_suppression_beta", 0.0
            ),
            elastic_gating_min_gate=dcre_cfg.get("elastic_gating_min_gate", 0.0),
            elastic_gating_min_gate_coarse=dcre_cfg.get(
                "elastic_gating_min_gate_coarse", 0.0
            ),
            elastic_gating_coarse_cutoff=dcre_cfg.get(
                "elastic_gating_coarse_cutoff", 2
            ),
            elastic_gating_partial_freeze_scale=dcre_cfg.get(
                "elastic_gating_partial_freeze_scale", 0.0
            ),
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
    else:
        raise ValueError(
            f"Unknown editing method: {method}. "
            "Supported: aredit, avsi_robust, sfde, csas, dcre, isrr, pmc_mpt"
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
):
    """Call the edit_image method with method-specific parameters.

    Args:
        editor: The editor instance
        method: Name of the editing method
        image: Input image tensor
        source_prompt: The source prompt
        target_prompt: The target prompt
        cfg: The Hydra configuration
        scale_schedule: The scale schedule for generation
        gt_mask: Optional ground-truth mask tensor [H, W] for AREdit (1=edit, 0=preserve)
        return_intermediates: If True, return (edited_image, intermediates_dict)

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
            return_intermediates=return_intermediates,
            gt_mask_dilation_kernel=edit_cfg.get("gt_mask_dilation_kernel", 9),
            gt_mask_blur_kernel=edit_cfg.get("gt_mask_blur_kernel", None),
            gt_mask_blur_sigma=edit_cfg.get("gt_mask_blur_sigma", None),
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
    else:
        raise ValueError(f"Unknown editing method: {method}")
