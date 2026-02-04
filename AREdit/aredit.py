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

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from .utils import compute_tv_distance, sample_from_logits


@dataclass
class CacheEntry:
    """Cache entry for a single scale."""
    # Store per-scale cached tensors and optional attention maps for visualization.

    scale_idx: int
    gt_indices: torch.Tensor  # Ground truth token indices from original image
    src_probs: torch.Tensor  # Probability distribution with source prompt
    src_logits: torch.Tensor  # Logits with source prompt
    src_cross_attn_maps: Optional[Dict[int, torch.Tensor]] = None
    tgt_cross_attn_maps: Optional[Dict[int, torch.Tensor]] = None
    scale_h: int = 0
    scale_w: int = 0


@dataclass
class EditCache:
    """Complete cache for source image."""
    # Track cached entries and prompt alignment metadata for visualization.

    entries: List[CacheEntry]
    scale_schedule: List[Tuple[int, int, int]]
    src_edit_indices: List[int] = field(default_factory=list)
    tgt_edit_indices: List[int] = field(default_factory=list)
    source_tokens: List[str] = field(default_factory=list)
    target_tokens: List[str] = field(default_factory=list)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        return self.entries[idx]


class AREdit:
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
    # Provide the main AREdit editing pipeline and helpers.

    def __init__(
        self,
        model,
        vae,
        text_encoder,
        text_tokenizer,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        """
        Initialize AREdit with pre-loaded models.

        Args:
            model: Infinity transformer model
            vae: Visual tokenizer (VAE) model
            text_encoder: T5 text encoder
            text_tokenizer: T5 tokenizer
            device: Device for computation
            dtype: Data type for computation
        """
        self.model = model
        self.vae = vae
        self.text_encoder = text_encoder
        self.text_tokenizer = text_tokenizer
        self.device = device
        self.dtype = dtype

        # Put models in eval mode
        self.model.eval()
        self.vae.eval()
        self.text_encoder.eval()

    def encode_text(self, prompts: Union[str, List[str]]) -> Tuple:
        """
        Encode text prompts into text condition tuples.

        Args:
            prompts: Single prompt or list of prompts

        Returns:
            Tuple of (kv_compact, lens, cu_seqlens, max_seqlen)
        """
        if isinstance(prompts, str):
            prompts = [prompts]

        tokens = self.text_tokenizer(
            text=prompts,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = tokens.input_ids.to(self.device)
        mask = tokens.attention_mask.to(self.device)

        with torch.no_grad():
            text_features = self.text_encoder(input_ids=input_ids, attention_mask=mask)[
                "last_hidden_state"
            ].float()

        lens: List[int] = mask.sum(dim=-1).tolist()
        cu_seqlens = F.pad(mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
        max_seqlen = max(lens)

        # Compact the features
        kv_compact = []
        for len_i, feat_i in zip(lens, text_features.unbind(0)):
            kv_compact.append(feat_i[:len_i])
        kv_compact = torch.cat(kv_compact, dim=0)

        return (kv_compact, lens, cu_seqlens, max_seqlen)

    @staticmethod
    def _normalize_token(token: str) -> str:
        """Normalize a token for diff-based alignment."""
        # Strip sentence-piece markers and lowercase for stable comparison.
        token = token.lstrip("▁").lstrip("Ġ")
        return token.lower()

    @staticmethod
    def _is_special_token(token: str) -> bool:
        """Check whether a token should be excluded from edit indices."""
        # Filter out special tokens like <pad>, </s>, and extra-id tokens.
        norm = AREdit._normalize_token(token)
        return norm in {"</s>", "<s>", "<pad>"} or norm.startswith("<")

    def _tokenize_prompt(self, prompt: str) -> List[str]:
        """Tokenize a prompt into model tokens (excluding padding)."""
        # Use the text tokenizer to obtain the non-padded token list.
        encoding = self.text_tokenizer(
            prompt,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=512,
        )
        token_ids = encoding.input_ids[0]
        if hasattr(encoding, "attention_mask"):
            length = int(encoding.attention_mask[0].sum().item())
            token_ids = token_ids[:length]
        return self.text_tokenizer.convert_ids_to_tokens(token_ids)

    def _compute_edit_indices(
        self, source_prompt: str, target_prompt: str
    ) -> Tuple[List[int], List[int], List[str], List[str]]:
        """Compute diff-based edit indices for source and target prompts."""
        # Align token sequences with a diff to identify edited positions.
        import difflib

        src_tokens = self._tokenize_prompt(source_prompt)
        tgt_tokens = self._tokenize_prompt(target_prompt)

        src_norm = [self._normalize_token(t) for t in src_tokens]
        tgt_norm = [self._normalize_token(t) for t in tgt_tokens]

        matcher = difflib.SequenceMatcher(a=src_norm, b=tgt_norm)
        src_edit: Set[int] = set()
        tgt_edit: Set[int] = set()
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            src_edit.update(range(i1, i2))
            tgt_edit.update(range(j1, j2))

        src_edit_indices = [
            i for i in sorted(src_edit) if not self._is_special_token(src_tokens[i])
        ]
        tgt_edit_indices = [
            i for i in sorted(tgt_edit) if not self._is_special_token(tgt_tokens[i])
        ]

        if not src_edit_indices:
            src_edit_indices = [
                i
                for i, token in enumerate(src_tokens)
                if not self._is_special_token(token)
            ]
        if not tgt_edit_indices:
            tgt_edit_indices = [
                i
                for i, token in enumerate(tgt_tokens)
                if not self._is_special_token(token)
            ]

        return src_edit_indices, tgt_edit_indices, src_tokens, tgt_tokens

    def _prepare_text_conditioning(
        self,
        text_cond: Tuple,
    ) -> Tuple[torch.Tensor, Tuple]:
        """
        Prepare text conditioning for the model.

        Args:
            text_cond: Text condition tuple from encode_text

        Returns:
            Tuple of (cond_BD, ca_kv) for the model
        """
        kv_compact, lens, cu_seqlens, max_seqlen = text_cond

        # Normalize and project
        kv_compact_norm = self.model.text_norm(kv_compact)
        cond_BD = self.model.text_proj_for_sos(
            (kv_compact_norm, cu_seqlens, max_seqlen)
        )
        kv_compact_proj = self.model.text_proj_for_ca(kv_compact_norm)
        ca_kv = (kv_compact_proj, cu_seqlens, max_seqlen)

        # Get adaptive layer norm conditioning
        with torch.amp.autocast("cuda", enabled=False):
            cond_BD_gss = self.model.shared_ada_lin(cond_BD.float()).float()

        return cond_BD, cond_BD_gss, ca_kv

    def _get_gt_indices(
        self,
        image: torch.Tensor,
        scale_schedule: List[Tuple[int, int, int]],
    ) -> List[torch.Tensor]:
        """
        Get ground truth token indices from the original image.

        Args:
            image: Input image tensor [B, 3, H, W] in [-1, 1]
            scale_schedule: List of (t, h, w) tuples

        Returns:
            List of token indices for each scale
        """
        # Adjust scale schedule for spatial patchify if needed
        if self.model.apply_spatial_patchify:
            vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
        else:
            vae_scale_schedule = scale_schedule

        # Encode image to get raw features
        with torch.amp.autocast("cuda", dtype=self.dtype):
            h, hs, hs_mid = self.vae.encode_for_raw_features(image)

        # Quantize to get indices at each scale
        # Using the VAE's multi-scale quantizer
        B, C, H, W = h.shape

        # Project and quantize
        quantized_out, all_indices, all_bit_indices, _, _, _ = self.vae.quantizer(
            h,
            scale_schedule=vae_scale_schedule,
        )

        if self.model.apply_spatial_patchify:
            # Re-arrange indices to match transformer's patchified layout
            new_indices = []
            for idx in all_bit_indices:
                # idx: [B, 2H, 2W, D]
                # Check if dimensions match expected spatial patchify
                if idx.shape[1] % 2 != 0 or idx.shape[2] % 2 != 0:
                    # Skip if not divisible (e.g. 1x1 scale)
                    new_indices.append(idx)
                    continue
                    
                idx = idx.permute(0, 3, 1, 2)  # [B, D, 2H, 2W]
                idx = F.pixel_unshuffle(idx, 2)  # [B, 4D, H, W]
                idx = idx.permute(0, 2, 3, 1)  # [B, H, W, 4D]
                new_indices.append(idx)
            return new_indices

        return all_bit_indices  # Returns bit indices for each scale

    def _forward_blocks(
        self,
        x: torch.Tensor,
        cond_BD_gss: torch.Tensor,
        ca_kv: Tuple,
        scale_schedule: List[Tuple[int, int, int]],
        scale_idx: int,
    ) -> torch.Tensor:
        """
        Run forward pass through transformer blocks for a single scale.

        Args:
            x: Input hidden states [B, L, C]
            cond_BD_gss: Conditioning tensor
            ca_kv: Cross-attention key-value tuple
            scale_schedule: Full scale schedule
            scale_idx: Current scale index

        Returns:
            Output hidden states [B, L, C]
        """
        # Get attention function if using flex attention
        attn_fn = None
        if self.model.use_flex_attn:
            attn_fn = self.model.attn_fn_compile_dict.get(
                tuple(scale_schedule[: (scale_idx + 1)]), None
            )

        # Run through blocks
        # Handle both cases: num_block_chunks == 1 (uses self.blocks) and > 1 (uses self.block_chunks)
        feat = x
        with torch.amp.autocast("cuda", dtype=self.dtype):
            if self.model.num_block_chunks == 1:
                # When num_block_chunks == 1, model uses self.blocks (flat ModuleList)
                for block_idx, block in enumerate(self.model.blocks):
                    # Add level embedding
                    if self.model.add_lvl_embeding_only_first_block and block_idx == 0:
                        feat = self.model.add_lvl_embeding(
                            feat, scale_idx, scale_schedule
                        )
                    if not self.model.add_lvl_embeding_only_first_block:
                        feat = self.model.add_lvl_embeding(
                            feat, scale_idx, scale_schedule
                        )

                    feat = block(
                        x=feat,
                        cond_BD=cond_BD_gss,
                        ca_kv=ca_kv,
                        attn_bias_or_two_vector=None,
                        attn_fn=attn_fn,
                        scale_schedule=scale_schedule,
                        rope2d_freqs_grid=self.model.rope2d_freqs_grid,
                        scale_ind=scale_idx,
                    )
            else:
                # When num_block_chunks > 1, model uses self.block_chunks (MultipleLayers wrappers)
                for block_idx, block_chunk in enumerate(self.model.block_chunks):
                    # Add level embedding
                    if self.model.add_lvl_embeding_only_first_block and block_idx == 0:
                        feat = self.model.add_lvl_embeding(
                            feat, scale_idx, scale_schedule
                        )
                    if not self.model.add_lvl_embeding_only_first_block:
                        feat = self.model.add_lvl_embeding(
                            feat, scale_idx, scale_schedule
                        )

                    # Run through each module in the chunk
                    for module in block_chunk.module:
                        feat = module(
                            x=feat,
                            cond_BD=cond_BD_gss,
                            ca_kv=ca_kv,
                            attn_bias_or_two_vector=None,
                            attn_fn=attn_fn,
                            scale_schedule=scale_schedule,
                            rope2d_freqs_grid=self.model.rope2d_freqs_grid,
                            scale_ind=scale_idx,
                        )

        return feat

    def _get_logits(
        self,
        hidden: torch.Tensor,
        cond_BD: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get logits from hidden states.

        Args:
            hidden: Hidden states [B, L, C]
            cond_BD: Conditioning tensor

        Returns:
            Logits [B, L, V] or [B, L, D, 2] for bit labels
        """
        return self.model.get_logits(hidden, cond_BD)

    def _enable_kv_caching(self, enable: bool = True):
        """Enable or disable KV caching in attention blocks."""
        for b in self.model.unregistered_blocks:
            from infinity.models.basic import CrossAttnBlock

            attn = b.sa if isinstance(b, CrossAttnBlock) else b.attn
            attn.kv_caching(enable)

    @torch.no_grad()
    def cache_source_image(
        self,
        image: torch.Tensor,
        source_prompt: str,
        scale_schedule: List[Tuple[int, int, int]],
        tau: float = 1.0,
        capture_cross_attn: bool = False,
        cross_attn_layers: Optional[List[int]] = None,
    ) -> EditCache:
        """
        Cache probability distributions and token indices from source image.

        This runs a forward pass with the source prompt to capture:
        - Probability distributions at each scale P(x | source_text, x_<k)
        - Ground truth token indices from the original image

        Args:
            image: Input image tensor [1, 3, H, W] in [-1, 1]
            source_prompt: Description of the source image
            scale_schedule: List of (t, h, w) tuples for multi-scale generation
            tau: Temperature for probability computation

        Returns:
            EditCache containing cached probabilities and indices
        """
        # Run the source forward pass and optionally capture cross-attention maps.
        B = 1  # Only support batch size 1 for now

        # Encode source text
        src_text_cond = self.encode_text(source_prompt)
        src_cond_BD, src_cond_BD_gss, src_ca_kv = self._prepare_text_conditioning(
            src_text_cond
        )

        # Get ground truth indices from image
        gt_bit_indices = self._get_gt_indices(image, scale_schedule)

        # Initialize cache
        cache_entries = []

        # Get VAE scale schedule
        if self.model.apply_spatial_patchify:
            vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
        else:
            vae_scale_schedule = scale_schedule

        # Initialize hidden state with SOS token
        sos = src_cond_BD.unsqueeze(1).expand(B, 1, -1) + self.model.pos_start.expand(
            B, 1, -1
        )
        last_stage = sos.to(self.dtype)  # Cast to model dtype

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
                if cross_attn_extractor is not None:
                    cross_attn_extractor.set_scale_idx(si)

                # Forward through blocks
                hidden = self._forward_blocks(
                    last_stage, src_cond_BD_gss, src_ca_kv, scale_schedule, si
                )

                # Get logits and probabilities
                logits = self._get_logits(hidden, src_cond_BD)

                # Handle bit labels
                if self.model.use_bit_label:
                    logits = logits.reshape(B, -1, 2)  # [B, L*D, 2]

                # Compute probabilities
                probs = F.softmax(logits / tau, dim=-1)

                # Get GT indices for this scale
                gt_idx = gt_bit_indices[si]  # [B, H, W, D] or similar

                src_cross_attn_maps = None
                if cross_attn_extractor is not None:
                    src_cross_attn_maps = cross_attn_extractor.get_attention_maps(
                        scale_idx=si, aggregate_layers=False
                    ).get(si, {})

                # Cache entry
                cache_entries.append(
                    CacheEntry(
                        scale_idx=si,
                        gt_indices=gt_idx,
                        src_probs=probs.clone(),
                        src_logits=logits.clone(),
                        src_cross_attn_maps=src_cross_attn_maps,
                        scale_h=pn[1],
                        scale_w=pn[2],
                    )
                )

                # Prepare next stage input using GT indices
                if si < len(scale_schedule) - 1:
                    # Reshape indices for VAE
                    idx_reshaped = gt_idx.reshape(B, pn[1], pn[2], -1)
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

        finally:
            # Disable KV caching
            self._enable_kv_caching(False)
            if cross_attn_extractor is not None:
                cross_attn_extractor.clear()

        return EditCache(
            entries=cache_entries,
            scale_schedule=scale_schedule,
        )

    @torch.no_grad()
    def reconstruct_from_source_cache(
        self,
        cache,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Reconstruct the original image from the source cache.

        This decodes the cached ground truth indices from all scales to
        reconstruct the original source image that was cached.

        Works with any cache type that has:
        - scale_schedule: List[Tuple[int, int, int]]
        - entries: List with .gt_indices attribute

        Args:
            cache: Cache object (EditCache, AVSICache, RobustCache, etc.)
                   containing GT indices from source image caching

        Returns:
            Tuple of:
            - final_image: Reconstructed image tensor [1, 3, H, W] in [0, 1]
            - scale_images: List of images at each scale [1, 3, H_s, W_s] in [0, 1]
        """
        B = 1
        scale_schedule = cache.scale_schedule

        # Get VAE scale schedule
        if self.model.apply_spatial_patchify:
            vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
        else:
            vae_scale_schedule = scale_schedule

        summed_codes = 0
        scale_images = []

        for si, (pn, entry) in enumerate(zip(scale_schedule, cache.entries)):
            gt_idx = entry.gt_indices

            # Reshape indices for VAE: [B, H*W, D] -> [B, H, W, D]
            idx_reshaped = gt_idx.reshape(B, pn[1], pn[2], -1)
            if self.model.apply_spatial_patchify:
                idx_reshaped = idx_reshaped.permute(0, 3, 1, 2)
                idx_reshaped = F.pixel_shuffle(idx_reshaped, 2)
                idx_reshaped = idx_reshaped.permute(0, 2, 3, 1)
            idx_reshaped = idx_reshaped.unsqueeze(1)  # [B, 1, H, W, D]

            # Convert bit indices to codes
            codes = self.vae.quantizer.lfq.indices_to_codes(
                idx_reshaped, label_type="bit_label"
            )

            # Accumulate codes with multi-scale upsampling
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

            # Decode image at current scale
            current_codes = F.interpolate(
                summed_codes,
                size=vae_scale_schedule[si],
                mode=self.vae.quantizer.z_interplote_up,
            )
            scale_img = self.vae.decode(current_codes.squeeze(-3))
            scale_img = (scale_img + 1) / 2
            scale_img = scale_img.clamp(0, 1)
            scale_images.append(scale_img)

        # Decode final full-resolution image
        final_img = self.vae.decode(summed_codes.squeeze(-3))  # [B, 3, H, W]
        final_img = (final_img + 1) / 2  # [-1, 1] -> [0, 1]
        final_img = final_img.clamp(0, 1)

        return final_img, scale_images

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
            src_prob_at_gt = torch.gather(src_probs, dim=-1, index=gt_flat_expanded).squeeze(-1)  # [B, L*D]
            tgt_prob_at_gt = torch.gather(tgt_probs, dim=-1, index=gt_flat_expanded).squeeze(-1)  # [B, L*D]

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
        capture_cross_attn: bool = False,
        cross_attn_layers: Optional[List[int]] = None,
        return_intermediates: bool = False,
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
            return_intermediates: Whether to return intermediate results

        Returns:
            Edited image tensor [1, 3, H, W] in [0, 1]
            If return_intermediates=True, also returns dict with masks and indices
        """
        # Run the multi-scale edit pass with optional attention capture for viz.
        B = 1  # Only support batch size 1

        # Store original input size for output resizing
        _, _, input_H, input_W = image.shape

        # Set random seed if provided
        rng = None
        if seed is not None:
            rng = torch.Generator(device=self.device)
            rng.manual_seed(seed)

        # Get scale schedule from model if not provided
        if scale_schedule is None:
            scale_schedule = getattr(self.model, "raw_scale_schedule", None)

        # If still None, compute from image resolution
        if scale_schedule is None:
            from .utils import get_scale_schedule_from_resolution

            _, _, H, W = image.shape
            raw_schedule = get_scale_schedule_from_resolution(H, W)
            # Transform to (1, h, w) format expected by rope2d_freqs_grid
            scale_schedule = [(1, h, w) for _, h, w in raw_schedule]

        print("scale_schedule", scale_schedule)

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

        # Encode target and negative prompts
        tgt_text_cond = self.encode_text(target_prompt)
        tgt_cond_BD, tgt_cond_BD_gss, tgt_ca_kv = self._prepare_text_conditioning(
            tgt_text_cond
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
                    last_stage, batched_cond_BD_gss, batched_ca_kv, scale_schedule, si
                )
                logits = self._get_logits(hidden, batched_cond_BD)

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

                # Apply CFG at the logits level (not with separate forward passes)
                if use_cfg:
                    # Split logits back to positive and negative
                    tgt_logits = logits[:B]
                    neg_logits = logits[B:]

                    # CFG: logits = neg + cfg * (tgt - neg)
                    logits_gen = neg_logits + cfg * (tgt_logits - neg_logits)
                else:
                    logits_gen = logits

                # Handle bit labels
                if self.model.use_bit_label:
                    logits_gen = logits_gen.reshape(B, -1, 2)

                # Apply temperature
                logits_gen = logits_gen / tau

                # Compute target probabilities for mask
                tgt_probs = F.softmax(logits_gen, dim=-1)

                # Compute adaptive mask following AREdit paper Eq. 4
                src_probs = cache_entry.src_probs

                # Compute mask: (P_src[Rk] - P_tgt[Rk]) > τ
                mask = self.compute_adaptive_mask(
                    src_probs, tgt_probs, cache_entry.gt_indices,
                    threshold=threshold, mode=mask_mode
                )

                # Force preserve for first gamma scales
                if si < gamma:
                    mask = torch.zeros_like(mask)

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

                print(
                    f"Scale {si}: image resolution = {pn[1] * 16}x{pn[2] * 16}, Change"
                    f" ratio = {change_ratio * 100:.2f}%"
                )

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
                    # Interpolate to final size before accumulation (consistent with other scales)
                    summed_codes = summed_codes + F.interpolate(
                        codes,
                        size=vae_scale_schedule[-1],
                        mode=self.vae.quantizer.z_interplote_up,
                    )

        finally:
            # Disable KV caching
            self._enable_kv_caching(False)
            if cross_attn_extractor is not None:
                cross_attn_extractor.clear()

        # Decode final image
        img = self.vae.decode(summed_codes.squeeze(-3))
        img = (img + 1) / 2  # [-1, 1] -> [0, 1]
        img = img.clamp(0, 1)

        # Resize to match original input resolution if different
        _, _, output_H, output_W = img.shape
        if output_H != input_H or output_W != input_W:
            print(
                f"Output: Resizing image from {output_H}x{output_W} to"
                f" {input_H}x{input_W}"
            )
            img = F.interpolate(
                img, size=(input_H, input_W), mode="bilinear", align_corners=False
            )

        if return_intermediates:
            return img, intermediates
        return img
