"""
AREdit: Training-Free Text-Guided Image Editing with Visual Autoregressive Model

This module implements the core AREdit algorithm based on the paper:
"Training-Free Text-Guided Image Editing with Visual Autoregressive Model"
(https://arxiv.org/abs/2503.23897)

Key Components:
1. Caching Mechanism: Store token indices and probability distributions from source image
2. Adaptive Fine-Grained Masking: Identify edit regions via probability divergence
3. Token Re-assembling: Combine cached and newly generated tokens
"""

import logging
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Import shared base class and data structures from infinity_editor
from .infinity_editor import CacheEntry, EditCache, InfinityEditor
from .utils import compute_tv_distance, sample_from_logits


class AREdit(InfinityEditor):
    """
    Training-Free Text-Guided Image Editing using Visual Autoregressive Model.

    This class implements the AREdit method which enables text-guided image
    editing without any fine-tuning. It works by:
    1. Caching probability distributions from the source image with source prompt
    2. Computing adaptive masks based on divergence between source/target prompts
    3. Re-assembling tokens from cached and newly generated sources

    Example:
        >>> from AREdit import AREdit, load_image
        >>> editor = AREdit(model, vae, text_encoder, tokenizer)
        >>> image = load_image("dog.jpg")
        >>> result = editor.edit_image(
        ...     image,
        ...     source_prompt="a photo of a dog",
        ...     target_prompt="a photo of a cat",
        ... )
    """

    @torch.no_grad()
    def check_edited_images(
        self,
        intermediates: dict,
        scale_schedule: List[Tuple[int, int, int]],
    ) -> List[torch.Tensor]:
        """
        Reconstruct edited images at each scheduled scale from intermediates.

        This decodes the final (reassembled) indices at each scale, returning
        intermediate images that show the multi-scale editing process.

        Args:
            intermediates: Dictionary from edit() with return_intermediates=True,
                containing 'final_indices' list of token indices at each scale.
            scale_schedule: List of (t, h, w) tuples for multi-scale generation.

        Returns:
            List of image tensors [1, 3, H, W] in [0, 1], one per scale.
            Each image represents the accumulated edited reconstruction up to that scale.
        """
        B = 1

        # Get VAE scale schedule
        if self.model.apply_spatial_patchify:
            vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
        else:
            vae_scale_schedule = scale_schedule

        if "final_indices" not in intermediates:
            raise ValueError(
                "check_edited_images requires 'final_indices' in intermediates, "
                "which is only produced by token-reassembly-based editors (not DCRE)."
            )
        final_indices_list = intermediates["final_indices"]
        summed_codes = 0
        reconstructed_images = []

        for si, (pn, final_indices) in enumerate(
            zip(scale_schedule, final_indices_list)
        ):
            # Reshape indices for VAE: [B, L, D] -> [B, H, W, D]
            idx_reshaped = final_indices.reshape(B, pn[1], pn[2], -1)
            if self.model.apply_spatial_patchify:
                idx_reshaped = idx_reshaped.permute(0, 3, 1, 2)
                idx_reshaped = F.pixel_shuffle(idx_reshaped, 2)
                idx_reshaped = idx_reshaped.permute(0, 2, 3, 1)
            idx_reshaped = idx_reshaped.unsqueeze(1)  # [B, 1, H, W, D]

            # Convert bit indices to codes
            codes = self.vae.quantizer.lfq.indices_to_codes(
                idx_reshaped, label_type="bit_label"
            )

            # Accumulate codes with multi-scale upsampling (Consistent with Infinity)
            # Always interpolate to the final scale for accumulation
            if si == 0:
                summed_codes = F.interpolate(
                    codes,
                    size=vae_scale_schedule[-1],
                    mode=self.vae.quantizer.z_interplote_up,
                )
            else:
                summed_codes = summed_codes + F.interpolate(
                    codes,
                    size=vae_scale_schedule[-1],
                    mode=self.vae.quantizer.z_interplote_up,
                )

            # For visualization: Downsample accumulated codes to current scale
            # This allows seeing the image at its "native" resolution for this step
            current_codes = F.interpolate(
                summed_codes,
                size=vae_scale_schedule[si],
                mode=self.vae.quantizer.z_interplote_up,
            )
            img = self.vae.decode(current_codes.squeeze(-3))  # [B, 3, H, W]
            img = (img + 1) / 2  # [-1, 1] -> [0, 1]
            img = img.clamp(0, 1)

            reconstructed_images.append(img)

        return reconstructed_images

    def compute_adaptive_mask(
        self,
        src_probs: torch.Tensor,
        tgt_probs: torch.Tensor,
        gt_indices: torch.Tensor,
        threshold: float = 0.2,
        mode: str = "prob_diff",
    ) -> torch.Tensor:
        """
        Compute adaptive mask based on probability difference at the original token.

        Following the AREdit paper (Eq. 4):
            Mk = (Pk[..., Rk] - Ptgt_k[..., Rk]) > τ

        This masks positions where the target prompt assigns significantly lower
        probability to the original token than the source prompt does.

        Args:
            src_probs: Source probability distribution [B, L*D, 2] for bit labels
            tgt_probs: Target probability distribution [B, L*D, 2] for bit labels
            gt_indices: Ground truth bit indices from original image [B, L, D]
            threshold: Probability difference threshold (default 0.2 per paper)
            mode: "prob_diff" (paper's method) or "tv" (total variation fallback)

        Returns:
            Binary mask [B, L*D] where 1 = edit, 0 = preserve
        """
        B = src_probs.shape[0]

        if mode == "prob_diff":
            # Paper's method (Eq. 4): Mk = (Pk[..., Rk] - Ptgt_k[..., Rk]) > τ
            # Gather probability of original token from both distributions

            # Flatten gt_indices to [B, L*D] to match probs shape
            gt_flat = gt_indices.reshape(B, -1)  # [B, L*D]

            # For bit labels, probs are [B, L*D, 2] and indices are 0 or 1
            # Gather the probability of the original bit value
            gt_flat_expanded = gt_flat.unsqueeze(-1).long()  # [B, L*D, 1]
            src_prob_at_gt = torch.gather(
                src_probs, dim=-1, index=gt_flat_expanded
            ).squeeze(
                -1
            )  # [B, L*D]
            tgt_prob_at_gt = torch.gather(
                tgt_probs, dim=-1, index=gt_flat_expanded
            ).squeeze(
                -1
            )  # [B, L*D]

            # Compute probability difference: if src assigns higher prob to original
            # token than target does, we should edit this position
            prob_diff = src_prob_at_gt - tgt_prob_at_gt  # [B, L*D]

            # Threshold to get binary mask
            mask = (prob_diff > threshold).float()
        elif mode == "tv":
            # Fallback: Total Variation distance between full distributions
            divergence = compute_tv_distance(src_probs, tgt_probs, dim=-1)
            mask = (divergence > threshold).float()
        else:
            raise ValueError(f"Unknown mode: {mode}")

        return mask

    def reassemble_tokens(
        self,
        cached_tokens: torch.Tensor,
        generated_tokens: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Combine cached tokens with newly generated tokens based on mask.

        Args:
            cached_tokens: Cached token indices from source image [B, L, D] or [B, L]
            generated_tokens: Newly sampled token indices [B, L, D] or [B, L]
            mask: Binary mask [B, L] where 1 = use generated, 0 = use cached

        Returns:
            Combined token indices
        """
        # Expand mask to match token dimensions
        if cached_tokens.dim() > mask.dim():
            mask = mask.unsqueeze(-1).expand_as(cached_tokens)

        # Reassemble: cached where mask=0, generated where mask=1
        return mask * generated_tokens + (1 - mask) * cached_tokens

    @torch.no_grad()
    def edit_image(
        self,
        image: torch.Tensor,
        source_prompt: str,
        target_prompt: str,
        cfg: float = 3.0,
        tau: float = 1.0,
        top_k: int = 900,
        top_p: float = 0.97,
        gamma: int = 3,
        threshold: float = 0.2,
        mask_mode: str = "prob_diff",
        reassemble_mode: str = "bit",
        negative_prompt: str = "",
        seed: Optional[int] = None,
        scale_schedule: Optional[List[Tuple[int, int, int]]] = None,
        enable_attention_refinement: bool = True,
        attention_refine_max_resolution: int = 16,
        capture_cross_attn: bool = False,
        cross_attn_layers: Optional[List[int]] = None,
        return_intermediates: bool = False,
        gt_mask: Optional[torch.Tensor] = None,
        cfg_insertion_layer: int = 0,
        reassemble_cutoff: Optional[int] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
        """
        Main editing method.

        Performs text-guided image editing by:
        1. Caching source image tokens and probability distributions
        2. For each scale, computing adaptive mask from probability divergence
        3. Sampling new tokens from target distribution with CFG
        4. Reassembling cached and new tokens based on mask
        5. Decoding the final image

        Args:
            image: Input image tensor [1, 3, H, W] in [-1, 1]
            source_prompt: Description of the source image
            target_prompt: Description of the desired edited image
            cfg: Classifier-free guidance scale
            tau: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Nucleus sampling parameter
            gamma: Number of initial scales to preserve (forces mask=0, default 3 per paper)
            threshold: Probability difference threshold (default 0.2 per paper τ)
            mask_mode: Mask computation mode ("prob_diff" per paper, or "tv" for fallback)
            reassemble_mode: Reassembling granularity ("bit" for bit-level per AREdit paper,
                "token" for token-level with averaging over bits)
            negative_prompt: Negative prompt for CFG (empty string for unconditional)
            seed: Random seed for reproducibility
            scale_schedule: Optional custom scale schedule
            enable_attention_refinement: Whether to apply paper's attention refinement
            attention_refine_max_resolution: Max latent resolution for refinement (default 16)
            return_intermediates: Whether to return intermediate results
            gt_mask: Optional ground-truth mask tensor [H, W] or [1, H, W] where 1=edit, 0=preserve.
                When provided, this mask is resized to each scale and used instead of computing
                the adaptive probability-based mask. This allows using segmentation masks or
                user-provided edit regions.
            cfg_insertion_layer: Controls where CFG is applied (matching Infinity's convention).
                0 = apply CFG on logits (default, current behavior).
                Negative int (e.g. -5) = apply CFG at the Nth-to-last transformer layer's
                hidden states, skipping logits-level CFG.
            reassemble_cutoff: Optional scale index cutoff for token reassembling.
                When set, scales si >= reassemble_cutoff use purely generated tokens
                (mask forced to 1) instead of reassembling source and generated tokens.
                This can reduce blurriness caused by mixing tokens at fine scales.
                None = reassemble at all scales (default, original AREdit behavior).

        Returns:
            Edited image tensor [1, 3, H, W] in [0, 1]
            If return_intermediates=True, also returns dict with masks and indices
        """
        # Run the multi-scale edit pass with optional attention capture for viz.
        B = 1  # Only support batch size 1

        # Store original input size for output resizing
        _, _, input_H, input_W = image.shape

        # Determine the model's native resolution for this aspect ratio
        from infinity.utils.dynamic_resolution import (
            dynamic_resolution_h_w,
            h_div_w_templates,
        )

        model_pn = getattr(self.model, "pn", "1M") or "1M"
        h_div_w = input_H / input_W
        h_div_w_template = h_div_w_templates[
            np.argmin(np.abs(float(h_div_w) - h_div_w_templates))
        ]
        model_H, model_W = dynamic_resolution_h_w[h_div_w_template][model_pn]["pixel"]

        # Resize source image to model resolution if different (bicubic with
        # antialiasing provides the best quality for arbitrary rescaling among
        # PyTorch-native interpolation modes, closely matching Lanczos)
        if input_H != model_H or input_W != model_W:
            logger.info(
                "Resizing source image from %dx%d to %dx%d "
                "(model resolution for pn=%s)",
                input_H,
                input_W,
                model_H,
                model_W,
                model_pn,
            )
            image = F.interpolate(
                image,
                size=(model_H, model_W),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )

        # Set random seed if provided
        rng = None
        if seed is not None:
            rng = torch.Generator(device=self.device)
            rng.manual_seed(seed)

        # Get scale schedule from model if not provided
        if scale_schedule is None:
            scale_schedule = getattr(self.model, "raw_scale_schedule", None)

        # If still None, compute from model's native resolution
        if scale_schedule is None:
            from .utils import get_scale_schedule_from_resolution

            raw_schedule = get_scale_schedule_from_resolution(
                model_H, model_W, pn=model_pn
            )
            # Transform to (1, h, w) format expected by rope2d_freqs_grid
            self.scale_schedule = scale_schedule = [
                (1, h, w) for _, h, w in raw_schedule
            ]

        # print("scale_schedule", scale_schedule)

        # Note: The source image is always resized to the model's native
        # resolution (model_H × model_W) above, so every scale's pixel
        # resolution is within the source resolution.  Auto-setting
        # reassemble_cutoff based on resolution mismatch is therefore
        # unnecessary — the caller should set it explicitly if desired.

        # Validate reassemble_cutoff
        if reassemble_cutoff is not None:
            if reassemble_cutoff < gamma:
                raise ValueError(
                    f"reassemble_cutoff ({reassemble_cutoff}) must be >= gamma "
                    f"({gamma}). Scales < gamma are always preserved."
                )
            if reassemble_cutoff > len(scale_schedule):
                raise ValueError(
                    f"reassemble_cutoff ({reassemble_cutoff}) exceeds the number of "
                    f"scales ({len(scale_schedule)})."
                )

        # Get VAE scale schedule
        if self.model.apply_spatial_patchify:
            vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
        else:
            vae_scale_schedule = scale_schedule

        (
            src_edit_indices,
            tgt_edit_indices,
            source_tokens,
            target_tokens,
        ) = self._compute_edit_indices(source_prompt, target_prompt)

        if enable_attention_refinement:
            # Capture source attention maps for refinement.
            self._prepare_attention_refinement_cache(scale_schedule)
        else:
            # Disable any stale refinement state left by a previous call
            # so the source caching pass is not corrupted.
            self._disable_attention_refinement()

        # Cache source image
        cache = self.cache_source_image(
            image,
            source_prompt,
            scale_schedule,
            tau,
            capture_cross_attn=capture_cross_attn,
            cross_attn_layers=cross_attn_layers,
        )
        cache.src_edit_indices = src_edit_indices
        cache.tgt_edit_indices = tgt_edit_indices
        cache.source_tokens = source_tokens
        cache.target_tokens = target_tokens
        self.cache = cache

        if enable_attention_refinement:
            # Finalize cached attention maps and enable refinement for editing.
            self._finalize_attention_refinement_cache()
            self._configure_attention_refinement_for_edit(
                cache,
                source_prompt,
                target_prompt,
                scale_schedule,
                attention_refine_max_resolution,
                apply_batch_indices=[0],
            )

        # Encode target and negative prompts
        tgt_text_cond = self.encode_text(target_prompt)
        tgt_cond_BD, tgt_cond_BD_gss, tgt_ca_kv = self._prepare_text_conditioning(
            tgt_text_cond
        )

        # Parse cfg_insertion_layer following Infinity's convention (L681-695)
        add_cfg_on_logits = False
        abs_cfg_insertion_layers: List[int] = []
        if cfg_insertion_layer == 0:
            add_cfg_on_logits = True
        elif cfg_insertion_layer < 0:
            num_layers = len(self.model.unregistered_blocks)
            abs_layer = num_layers + cfg_insertion_layer
            assert abs_layer > 0, (
                f"cfg_insertion_layer={cfg_insertion_layer} is invalid "
                f"(model has {num_layers} layers)"
            )
            abs_cfg_insertion_layers.append(abs_layer)
        else:
            raise ValueError(
                f"cfg_insertion_layer={cfg_insertion_layer} is not valid. "
                "Use 0 for logits-level CFG or a negative int for layer-level CFG."
            )

        # Prepare batched conditioning for CFG (following Infinity's autoregressive_infer_cfg)
        # When CFG is enabled, we batch positive and negative together to share KV cache
        use_cfg = cfg != 1.0
        if use_cfg:
            neg_text_cond = self.encode_text(negative_prompt if negative_prompt else "")
            neg_cond_BD, neg_cond_BD_gss, neg_ca_kv = self._prepare_text_conditioning(
                neg_text_cond
            )

            # Batch positive and negative conditioning together
            # This ensures they share the same KV cache during forward pass
            bs = 2 * B  # batch size for CFG (positive + negative)

            # Batch cond_BD_gss: [B, ...] -> [2B, ...]
            batched_cond_BD_gss = torch.cat([tgt_cond_BD_gss, neg_cond_BD_gss], dim=0)
            batched_cond_BD = torch.cat([tgt_cond_BD, neg_cond_BD], dim=0)

            # Batch cross-attention KV
            # ca_kv is (kv_compact, cu_seqlens, max_seqlen)
            tgt_kv_compact, tgt_cu_seqlens, tgt_max_seqlen = tgt_ca_kv
            neg_kv_compact, neg_cu_seqlens, neg_max_seqlen = neg_ca_kv

            # Concatenate kv_compact and adjust cu_seqlens
            batched_kv_compact = torch.cat([tgt_kv_compact, neg_kv_compact], dim=0)
            batched_cu_seqlens = torch.cat(
                [tgt_cu_seqlens, neg_cu_seqlens[1:] + tgt_cu_seqlens[-1]], dim=0
            )
            batched_max_seqlen = max(tgt_max_seqlen, neg_max_seqlen)
            batched_ca_kv = (batched_kv_compact, batched_cu_seqlens, batched_max_seqlen)
        else:
            bs = B
            batched_cond_BD_gss = tgt_cond_BD_gss
            batched_cond_BD = tgt_cond_BD
            batched_ca_kv = tgt_ca_kv

        # Initialize generation with batched SOS
        sos = batched_cond_BD.unsqueeze(1).expand(
            bs, 1, -1
        ) + self.model.pos_start.expand(bs, 1, -1)
        last_stage = sos.to(self.dtype)  # Cast to model dtype

        # Track intermediates if requested
        intermediates = {
            "masks": [],
            "change_ratios": [],
            "generated_indices": [],
            "final_indices": [],
        }

        cross_attn_extractor = None
        if capture_cross_attn:
            from AVSI_robust.hooks import CrossAttentionExtractor

            cross_attn_extractor = CrossAttentionExtractor(
                self.model, target_layers=cross_attn_layers
            )
            cross_attn_extractor.register_hooks()

        # Enable KV caching
        self._enable_kv_caching(True)

        summed_codes = 0

        try:
            for si, pn in enumerate(scale_schedule):
                # Get cached entry
                cache_entry = cache[si]

                if cross_attn_extractor is not None:
                    cross_attn_extractor.set_scale_idx(si)

                # Forward through blocks with batched conditioning
                # Both positive and negative are processed together, sharing the KV cache
                hidden = self._forward_blocks(
                    last_stage,
                    batched_cond_BD_gss,
                    batched_ca_kv,
                    scale_schedule,
                    si,
                    cfg_insertion_layers=abs_cfg_insertion_layers if use_cfg else None,
                    cfg_scale=cfg,
                    B=B,
                )

                # Compute logits: dispatch based on CFG mode
                if use_cfg and add_cfg_on_logits:
                    # Logits-level CFG: compute logits for both branches, then merge
                    logits = self._get_logits(hidden, batched_cond_BD)
                    tgt_logits = logits[:B]
                    neg_logits = logits[B:]
                    # CFG: logits = cfg * tgt + (1 - cfg) * neg
                    logits_gen = neg_logits + cfg * (tgt_logits - neg_logits)
                    mask_logits = tgt_logits
                elif use_cfg:
                    # Intermediate-layer CFG: guidance already merged in hidden states,
                    # compute logits from positive branch only (matching Infinity L744)
                    logits_gen = self._get_logits(hidden[:B], batched_cond_BD[:B])
                    mask_logits = logits_gen
                else:
                    logits_gen = self._get_logits(hidden, batched_cond_BD)
                    mask_logits = logits_gen

                if cross_attn_extractor is not None:
                    cross_attn_maps = cross_attn_extractor.get_attention_maps(
                        scale_idx=si, aggregate_layers=False
                    ).get(si, {})
                    if cross_attn_maps:
                        cache_entry.tgt_cross_attn_maps = {
                            layer_idx: attn.detach().clone()
                            for layer_idx, attn in cross_attn_maps.items()
                            if attn is not None
                        }
                    else:
                        cache_entry.tgt_cross_attn_maps = {}

                # Handle bit labels
                if self.model.use_bit_label:
                    logits_gen = logits_gen.reshape(B, -1, 2)
                    mask_logits = mask_logits.reshape(B, -1, 2)

                # Apply temperature
                logits_gen = logits_gen / tau
                mask_logits = mask_logits / tau

                # Compute target probabilities for mask
                tgt_probs = F.softmax(mask_logits, dim=-1)

                # Compute mask: either from gt_mask or adaptive method
                if gt_mask is not None:
                    # Use provided ground-truth mask, resized to current scale
                    # gt_mask is [H, W] or [1, H, W] with values in [0, 1]
                    gt_mask_input = gt_mask.squeeze().to(self.device)  # [H, W]
                    if gt_mask_input.dim() != 2:
                        raise ValueError(
                            f"gt_mask should be 2D [H, W], got shape {gt_mask.shape}"
                        )
                    # Resize to current scale (h, w)
                    # Use bilinear + threshold to avoid boundary artifacts from nearest sampling
                    gt_mask_resized = F.interpolate(
                        gt_mask_input.unsqueeze(0).unsqueeze(0).float(),
                        size=(pn[1], pn[2]),
                        mode="bilinear",
                        align_corners=False,
                    )[
                        0, 0
                    ]  # Remove batch and channel dims: [1, 1, h, w] -> [h, w]
                    gt_mask_resized = (gt_mask_resized > 0.5).float()  # Re-binarize
                    # Expand to [L*D] to match bit-level mask shape
                    L = pn[1] * pn[2]
                    D = cache_entry.gt_indices.shape[-1]  # Number of bits per token
                    # Flatten spatial dims and repeat for each bit
                    mask = (
                        gt_mask_resized.flatten().unsqueeze(-1).expand(L, D).reshape(-1)
                    )  # [L*D]
                    mask = mask.unsqueeze(0)  # [1, L*D]
                    # Force preserve for first gamma scales (same as adaptive)
                    if si < gamma:
                        mask = torch.zeros_like(mask)
                    # Force fully generated for scales >= reassemble_cutoff
                    elif reassemble_cutoff is not None and si >= reassemble_cutoff:
                        mask = torch.ones_like(mask)
                else:
                    # Compute adaptive mask following AREdit paper Eq. 4
                    src_probs = cache_entry.src_probs
                    # Compute mask: (P_src[Rk] - P_tgt[Rk]) > τ
                    mask = self.compute_adaptive_mask(
                        src_probs,
                        tgt_probs,
                        cache_entry.gt_indices,
                        threshold=threshold,
                        mode=mask_mode,
                    )
                    # Force preserve for first gamma scales
                    if si < gamma:
                        mask = torch.zeros_like(mask)
                    # Force fully generated for scales >= reassemble_cutoff
                    elif reassemble_cutoff is not None and si >= reassemble_cutoff:
                        mask = torch.ones_like(mask)

                # Sample new tokens from target distribution
                gen_indices = sample_from_logits(
                    logits_gen, top_k=top_k, top_p=top_p, temperature=1.0, rng=rng
                )

                # Reshape for bit labels
                if self.model.use_bit_label:
                    gen_indices = gen_indices.reshape(
                        B, -1, cache_entry.gt_indices.shape[-1]
                    )  # [B, L*D] -> [B, L, D]

                # Flatten GT indices to match generated shape
                gt_flat = cache_entry.gt_indices.reshape(
                    B, -1, cache_entry.gt_indices.shape[-1]
                )

                # Handle mask shape based on reassemble_mode
                seq_len = gt_flat.shape[1]
                num_bits = gt_flat.shape[-1]
                if self.model.use_bit_label:
                    if reassemble_mode == "bit":
                        # Bit-level reassembling (per AREdit paper)
                        # Keep mask at [B, L, D] for per-bit decisions
                        mask = mask.reshape(
                            B, seq_len, num_bits
                        )  # [B, L*D] -> [B, L, D]
                    elif reassemble_mode == "token":
                        # Token-level reassembling (alternative approach)
                        # Average over bits and re-threshold for token-level decision
                        mask = mask.reshape(B, seq_len, -1).mean(
                            dim=-1
                        )  # [B, L*D] -> [B, L]
                        mask = (mask > 0.5).float()  # Re-threshold
                    else:
                        raise ValueError(f"Unknown reassemble_mode: {reassemble_mode}")

                # Reassemble tokens
                final_indices = self.reassemble_tokens(gt_flat, gen_indices, mask)

                # Track intermediates
                change_ratio = mask.float().mean().item()
                intermediates["masks"].append(mask)
                intermediates["change_ratios"].append(change_ratio)
                intermediates["generated_indices"].append(gen_indices)
                intermediates["final_indices"].append(final_indices)

                # print(
                #     f"Scale {si}: image resolution = {pn[1] * 16}x{pn[2] * 16}, Change"
                #     f" ratio = {change_ratio * 100:.2f}%"
                # )

                # Prepare next stage input
                if si < len(scale_schedule) - 1:
                    # Reshape for VAE
                    idx_reshaped = final_indices.reshape(B, pn[1], pn[2], -1)
                    if self.model.apply_spatial_patchify:
                        idx_reshaped = idx_reshaped.permute(0, 3, 1, 2)
                        idx_reshaped = F.pixel_shuffle(idx_reshaped, 2)
                        idx_reshaped = idx_reshaped.permute(0, 2, 3, 1)
                    idx_reshaped = idx_reshaped.unsqueeze(1)

                    # Convert to codes
                    codes = self.vae.quantizer.lfq.indices_to_codes(
                        idx_reshaped, label_type="bit_label"
                    )

                    # Always interpolate to final size before accumulation (matching Infinity's pattern)
                    summed_codes = summed_codes + F.interpolate(
                        codes,
                        size=vae_scale_schedule[-1],
                        mode=self.vae.quantizer.z_interplote_up,
                    )

                    # Interpolate to next scale
                    next_size = vae_scale_schedule[si + 1]
                    next_feat = F.interpolate(
                        summed_codes,
                        size=next_size,
                        mode=self.vae.quantizer.z_interplote_up,
                    )
                    next_feat = next_feat.squeeze(-3)

                    if self.model.apply_spatial_patchify:
                        next_feat = F.pixel_unshuffle(next_feat, 2)

                    next_feat = next_feat.reshape(B, next_feat.shape[1], -1).permute(
                        0, 2, 1
                    )
                    last_stage = self.model.word_embed(self.model.norm0_ve(next_feat))
                    # Repeat for both positive and negative branches when using CFG
                    last_stage = last_stage.repeat(bs // B, 1, 1)
                else:
                    # Last scale - add final codes (must also interpolate to final size)
                    idx_reshaped = final_indices.reshape(B, pn[1], pn[2], -1)
                    if self.model.apply_spatial_patchify:
                        idx_reshaped = idx_reshaped.permute(0, 3, 1, 2)
                        idx_reshaped = F.pixel_shuffle(idx_reshaped, 2)
                        idx_reshaped = idx_reshaped.permute(0, 2, 3, 1)
                    idx_reshaped = idx_reshaped.unsqueeze(1)

                    codes = self.vae.quantizer.lfq.indices_to_codes(
                        idx_reshaped, label_type="bit_label"
                    )
                    # No interpolation needed - last scale codes are already at final size
                    summed_codes = summed_codes + codes

        finally:
            # Disable KV caching and attention refinement state
            self._enable_kv_caching(False)
            self._disable_attention_refinement()
            if cross_attn_extractor is not None:
                cross_attn_extractor.clear()

        # Decode final image
        img = self.vae.decode(summed_codes.squeeze(-3))
        img = (img + 1) / 2  # [-1, 1] -> [0, 1]
        img = img.clamp(0, 1)

        # Resize to match original input resolution if different
        _, _, output_H, output_W = img.shape
        if output_H != input_H or output_W != input_W:
            logger.info(
                "Output: Resizing image from %dx%d to %dx%d",
                output_H,
                output_W,
                input_H,
                input_W,
            )
            img = F.interpolate(
                img,
                size=(input_H, input_W),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            img = img.clamp(0, 1)

        if return_intermediates:
            return img, intermediates
        return img
