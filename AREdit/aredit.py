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
from torch import nn

from .utils import compute_tv_distance, sample_from_logits


@dataclass
class CacheEntry:
    """Cache entry for a single scale."""

    # Store per-scale cached tensors and optional attention maps for visualization.

    scale_idx: int
    gt_indices: torch.Tensor  # Ground truth token indices from original image
    src_probs: torch.Tensor  # Probability distribution with source prompt
    src_logits: torch.Tensor  # Logits with source prompt
    src_attn_map: Optional[torch.Tensor] = None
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
        # Return number of cached scales.
        return len(self.entries)

    def __getitem__(self, idx):
        # Index into cached entries by scale index.
        return self.entries[idx]


@dataclass
class _AttentionRefineState:
    """Runtime state for attention refinement."""

    # Carry per-scale caches and alignment used by refined cross-attention.

    enabled: bool = False
    capture: bool = False
    scale_idx: int = 0
    scale_schedule: Optional[List[Tuple[int, int, int]]] = None
    apply_scales: Optional[List[bool]] = None
    max_resolution: int = 16
    token_map: Optional[List[int]] = None
    apply_batch_indices: Optional[List[int]] = None
    cached_attn: Optional[List[Optional[torch.Tensor]]] = None
    attn_sum: Optional[List[Optional[torch.Tensor]]] = None
    attn_count: Optional[List[int]] = None


class _RefinedCrossAttention(nn.Module):
    """Cross-attention wrapper that captures and refines attention maps."""

    # Wrap CrossAttention to optionally override attention weights per the paper.

    def __init__(self, base: nn.Module, state: _AttentionRefineState):
        # Initialize the wrapper with a base attention module and shared state.
        super().__init__()
        self.base = base
        self.ca = base
        self.state = state

    def _should_use_manual_attention(self) -> bool:
        # Decide when to bypass flash attention for capture/refinement.
        if self.state.capture:
            return True
        if not self.state.enabled:
            return False
        if self.state.apply_scales is None:
            return True
        if self.state.scale_idx >= len(self.state.apply_scales):
            return False
        return self.state.apply_scales[self.state.scale_idx]

    def _accumulate_attention(self, attn_mean: torch.Tensor) -> None:
        # Aggregate head-averaged attention maps across layers per scale.
        if self.state.attn_sum is None or self.state.attn_count is None:
            return
        scale_idx = self.state.scale_idx
        if scale_idx >= len(self.state.attn_sum):
            return
        if self.state.attn_sum[scale_idx] is None:
            self.state.attn_sum[scale_idx] = attn_mean.detach().clone()
            self.state.attn_count[scale_idx] = 1
        else:
            self.state.attn_sum[scale_idx] = (
                self.state.attn_sum[scale_idx] + attn_mean.detach()
            )
            self.state.attn_count[scale_idx] += 1

    def _apply_attention_refinement(
        self, attn_weights: torch.Tensor, seq_lens: List[int]
    ) -> torch.Tensor:
        # Replace target attention columns with cached source columns.
        if not self.state.enabled:
            return attn_weights
        if self.state.apply_scales is not None:
            if self.state.scale_idx >= len(self.state.apply_scales):
                return attn_weights
            if not self.state.apply_scales[self.state.scale_idx]:
                return attn_weights
        if self.state.cached_attn is None or self.state.token_map is None:
            return attn_weights
        if self.state.scale_idx >= len(self.state.cached_attn):
            return attn_weights

        cached = self.state.cached_attn[self.state.scale_idx]
        if cached is None:
            return attn_weights

        if cached.dim() == 2:
            cached = cached.unsqueeze(0)
        cached = cached.to(device=attn_weights.device, dtype=attn_weights.dtype)

        token_map = self.state.token_map
        batch_indices = self.state.apply_batch_indices or [0]

        _, _, Lq, _ = attn_weights.shape
        if cached.shape[1] != Lq:
            return attn_weights

        for b in batch_indices:
            if b >= attn_weights.shape[0]:
                continue
            tgt_len = seq_lens[b]
            for tgt_idx, src_idx in enumerate(token_map):
                if tgt_idx >= tgt_len:
                    break
                if src_idx is None or src_idx < 0:
                    continue
                if src_idx >= cached.shape[-1]:
                    continue
                src_col = cached[0, :, src_idx]  # [Lq]
                attn_weights[b, :, :, tgt_idx] = src_col.unsqueeze(0).expand(
                    attn_weights.shape[1], -1
                )

        # Renormalize rows so each still sums to 1 after column replacement
        for b in batch_indices:
            if b >= attn_weights.shape[0]:
                continue
            tgt_len = seq_lens[b]
            row_sums = attn_weights[b, :, :, :tgt_len].sum(dim=-1, keepdim=True)
            row_sums = row_sums.clamp(min=1e-8)
            attn_weights[b, :, :, :tgt_len] = attn_weights[b, :, :, :tgt_len] / row_sums

        return attn_weights

    def _compute_attention_weights(
        self,
        q: torch.Tensor,
        kv_compact: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        kv_proj: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, List[int]]:
        # Compute attention weights with padding for variable-length KVs.
        B, Lq = q.shape[:2]
        num_heads = self.base.num_heads
        head_dim = self.base.head_dim

        if kv_proj is None:
            kv = F.linear(
                kv_compact,
                weight=self.base.mat_kv.weight,
                bias=torch.cat([self.base.zero_k_bias, self.base.v_bias]),
            )
            kv = kv.view(-1, 2, num_heads, head_dim)
        else:
            kv = kv_proj
        k_compact = kv[:, 0]

        if self.base.for_attn_pool:
            q_proj = self.base.mat_q.repeat(B, 1, 1).to(dtype=kv_compact.dtype)
            q_proj = q_proj.view(B, 1, num_heads, head_dim)
        else:
            q_proj = self.base.mat_q(q).view(B, Lq, num_heads, head_dim)

        q_proj = q_proj.permute(0, 2, 1, 3)
        seq_lens = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).tolist()
        max_len = max(seq_lens) if seq_lens else 0

        k_padded = torch.zeros(
            B,
            max_len,
            num_heads,
            head_dim,
            device=q.device,
            dtype=q_proj.dtype,
        )
        for b, length in enumerate(seq_lens):
            if length == 0:
                continue
            start = int(cu_seqlens_k[b].item())
            end = int(cu_seqlens_k[b + 1].item())
            k_padded[b, :length] = k_compact[start:end]

        k_padded = k_padded.permute(0, 2, 1, 3)
        attn_scores = torch.matmul(
            q_proj.float(), k_padded.float().transpose(-2, -1)
        ) * float(self.base.scale)

        padding_mask = torch.zeros(
            B,
            1,
            1,
            max_len,
            device=attn_scores.device,
            dtype=attn_scores.dtype,
        )
        for b, length in enumerate(seq_lens):
            if length < max_len:
                padding_mask[b, :, :, length:] = float("-inf")
        attn_scores = attn_scores + padding_mask
        attn_weights = F.softmax(attn_scores, dim=-1)
        return attn_weights, seq_lens

    def forward(self, q: torch.Tensor, ca_kv: Tuple) -> torch.Tensor:
        # Run cross-attention with optional capture/refinement of weights.
        if not self._should_use_manual_attention():
            return self.base(q, ca_kv)

        if isinstance(ca_kv, tuple) and len(ca_kv) == 4:
            kv_compact, cu_seqlens_k, max_seqlen_k, kv_proj = ca_kv
        else:
            kv_compact, cu_seqlens_k, max_seqlen_k = ca_kv
            kv_proj = None

        attn_weights, seq_lens = self._compute_attention_weights(
            q, kv_compact, cu_seqlens_k, kv_proj
        )

        if self.state.capture:
            attn_mean = attn_weights.mean(dim=1)
            self._accumulate_attention(attn_mean)

        attn_weights = self._apply_attention_refinement(attn_weights, seq_lens)

        if kv_proj is None:
            kv_proj = F.linear(
                kv_compact,
                weight=self.base.mat_kv.weight,
                bias=torch.cat([self.base.zero_k_bias, self.base.v_bias]),
            ).view(-1, 2, self.base.num_heads, self.base.head_dim)

        v_compact = kv_proj[:, 1]
        B, H, Lq, _ = attn_weights.shape
        outputs = []
        for b in range(B):
            start = int(cu_seqlens_k[b].item())
            end = int(cu_seqlens_k[b + 1].item())
            length = end - start
            if length == 0:
                outputs.append(
                    torch.zeros(
                        Lq,
                        H * self.base.head_dim,
                        device=v_compact.device,
                        dtype=v_compact.dtype,
                    )
                )
                continue
            v_b = v_compact[start:end]  # [Lk, H, D]
            attn_b = attn_weights[b, :, :, :length].to(dtype=v_b.dtype)
            out_b = torch.einsum("hql,lhd->qhd", attn_b, v_b)
            outputs.append(out_b.reshape(Lq, -1))

        output = torch.stack(outputs, dim=0)
        return self.base.proj_drop(self.base.proj(output))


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
        # Store model handles and basic runtime settings.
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
        # Tokenize prompts and build compact text features.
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

    def _build_token_alignment(
        self, source_prompt: str, target_prompt: str
    ) -> List[int]:
        """Build target-to-source token alignment for attention refinement."""
        # Map aligned target tokens to source token indices using difflib.
        import difflib

        src_tokens = self._tokenize_prompt(source_prompt)
        tgt_tokens = self._tokenize_prompt(target_prompt)
        src_norm = [self._normalize_token(t) for t in src_tokens]
        tgt_norm = [self._normalize_token(t) for t in tgt_tokens]

        matcher = difflib.SequenceMatcher(a=src_norm, b=tgt_norm)
        tgt_to_src = [-1 for _ in tgt_tokens]
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "equal":
                continue
            for offset, j in enumerate(range(j1, j2)):
                src_idx = i1 + offset
                if src_idx >= len(src_tokens):
                    continue
                if self._is_special_token(src_tokens[src_idx]):
                    continue
                if self._is_special_token(tgt_tokens[j]):
                    continue
                tgt_to_src[j] = src_idx

        return tgt_to_src

    def _ensure_attention_refinement_wrapped(self) -> None:
        """Ensure cross-attention modules are wrapped for refinement."""
        # Install refined attention wrappers once and keep a shared state.
        if not hasattr(self, "_attn_refine_state") or self._attn_refine_state is None:
            self._attn_refine_state = _AttentionRefineState()

        from infinity.models.basic import CrossAttnBlock

        for block in self.model.unregistered_blocks:
            if not isinstance(block, CrossAttnBlock):
                continue
            if isinstance(block.ca, _RefinedCrossAttention):
                continue
            block.ca = _RefinedCrossAttention(block.ca, self._attn_refine_state)

    def _prepare_attention_refinement_cache(
        self, scale_schedule: List[Tuple[int, int, int]]
    ) -> None:
        """Initialize attention capture buffers for the source pass."""
        # Reset the state to collect per-layer attention maps.
        self._ensure_attention_refinement_wrapped()
        self._attn_refine_state.capture = True
        self._attn_refine_state.enabled = False
        self._attn_refine_state.scale_schedule = scale_schedule
        self._attn_refine_state.apply_scales = None
        self._attn_refine_state.token_map = None
        self._attn_refine_state.apply_batch_indices = None
        self._attn_refine_state.attn_sum = [None for _ in scale_schedule]
        self._attn_refine_state.attn_count = [0 for _ in scale_schedule]

    def _finalize_attention_refinement_cache(
        self,
    ) -> List[Optional[torch.Tensor]]:
        """Finalize cached attention maps after the source pass."""
        # Average accumulated attention maps across layers.
        if not hasattr(self, "_attn_refine_state") or self._attn_refine_state is None:
            return []
        state = self._attn_refine_state
        cached: List[Optional[torch.Tensor]] = []
        if state.attn_sum is None or state.attn_count is None:
            return cached
        for attn_sum, count in zip(state.attn_sum, state.attn_count):
            if attn_sum is None or count == 0:
                cached.append(None)
            else:
                cached.append(attn_sum / float(count))
        state.cached_attn = cached
        state.capture = False
        return cached

    def _configure_attention_refinement_for_edit(
        self,
        cache: EditCache,
        source_prompt: str,
        target_prompt: str,
        scale_schedule: List[Tuple[int, int, int]],
        max_resolution: int,
        apply_batch_indices: List[int],
    ) -> None:
        """Configure attention refinement for the target editing pass."""
        # Populate alignment and cached maps for refinement.
        self._ensure_attention_refinement_wrapped()
        state = self._attn_refine_state
        state.enabled = True
        state.capture = False
        state.token_map = self._build_token_alignment(source_prompt, target_prompt)
        state.cached_attn = [entry.src_attn_map for entry in cache.entries]
        state.apply_batch_indices = apply_batch_indices
        state.apply_scales = [
            max(pn[1], pn[2]) <= max_resolution for pn in scale_schedule
        ]
        state.max_resolution = max_resolution

    def _disable_attention_refinement(self) -> None:
        """Disable attention refinement for subsequent calls."""
        # Reset refinement state to avoid affecting other runs.
        if not hasattr(self, "_attn_refine_state") or self._attn_refine_state is None:
            return
        state = self._attn_refine_state
        state.enabled = False
        state.capture = False
        state.token_map = None
        state.apply_batch_indices = None
        state.apply_scales = None

    @staticmethod
    def _compute_max_reassemble_scale(
        input_h: int,
        input_w: int,
        scale_schedule: List[Tuple[int, int, int]],
        apply_spatial_patchify: bool = False,
    ) -> int:
        """Compute the maximum scale index at which reassembly is valid.

        Returns the first scale index whose pixel resolution exceeds the
        source image's native resolution in *either* dimension.  Scales at
        or beyond this index encode upsampling artifacts rather than real
        image detail, so reassembling source tokens there would inject blur.

        Returns ``len(scale_schedule)`` when the source image covers all
        scales (i.e. no cutoff is needed).
        """
        vae_stride = 16
        for si, (_t, h, w) in enumerate(scale_schedule):
            if apply_spatial_patchify:
                pixel_h = 2 * h * vae_stride
                pixel_w = 2 * w * vae_stride
            else:
                pixel_h = h * vae_stride
                pixel_w = w * vae_stride

            if pixel_h > input_h or pixel_w > input_w:
                return si

        return len(scale_schedule)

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
        # Project text features into conditioning tensors for the transformer.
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
        cfg_insertion_layers: Optional[List[int]] = None,
        cfg_scale: float = 1.0,
        B: int = 1,
    ) -> torch.Tensor:
        """
        Run forward pass through transformer blocks for a single scale.

        Args:
            x: Input hidden states [B, L, C] (or [2B, L, C] when using CFG)
            cond_BD_gss: Conditioning tensor
            ca_kv: Cross-attention key-value tuple
            scale_schedule: Full scale schedule
            scale_idx: Current scale index
            cfg_insertion_layers: Optional list of absolute layer indices at which
                to apply intermediate CFG merging (matching Infinity's pattern).
                When provided, at each specified layer the hidden states are merged:
                ``feat = cfg * feat[:B] + (1-cfg) * feat[B:]`` then re-duplicated.
            cfg_scale: CFG guidance scale, used only with cfg_insertion_layers.
            B: Real batch size (without CFG duplication), used to split pos/neg.

        Returns:
            Output hidden states [B, L, C] (or [2B, L, C])
        """
        # Update attention refinement state with the current scale index.
        if hasattr(self, "_attn_refine_state") and self._attn_refine_state is not None:
            self._attn_refine_state.scale_idx = scale_idx

        # Get attention function if using flex attention
        attn_fn = None
        if self.model.use_flex_attn:
            attn_fn = self.model.attn_fn_compile_dict.get(
                tuple(scale_schedule[: (scale_idx + 1)]), None
            )

        if cfg_insertion_layers is None:
            cfg_insertion_layers = []

        # Run through blocks
        # Handle both cases: num_block_chunks == 1 (uses self.blocks) and > 1 (uses self.block_chunks)
        feat = x
        layer_idx = 0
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

                    # Intermediate-layer CFG (matching Infinity L733-736)
                    if cfg_scale != 1.0 and layer_idx in cfg_insertion_layers:
                        feat = cfg_scale * feat[:B] + (1 - cfg_scale) * feat[B:]
                        feat = torch.cat((feat, feat), dim=0)
                    layer_idx += 1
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

                        # Intermediate-layer CFG (matching Infinity L733-736)
                        if cfg_scale != 1.0 and layer_idx in cfg_insertion_layers:
                            feat = cfg_scale * feat[:B] + (1 - cfg_scale) * feat[B:]
                            feat = torch.cat((feat, feat), dim=0)
                        layer_idx += 1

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
        # Delegate logits computation to the model head.
        return self.model.get_logits(hidden, cond_BD)

    def _enable_kv_caching(self, enable: bool = True):
        """Enable or disable KV caching in attention blocks."""
        # Toggle KV caching for inference speedups.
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

                src_attn_map = None
                if (
                    hasattr(self, "_attn_refine_state")
                    and self._attn_refine_state is not None
                    and self._attn_refine_state.capture
                    and self._attn_refine_state.attn_sum is not None
                    and self._attn_refine_state.attn_count is not None
                    and si < len(self._attn_refine_state.attn_sum)
                ):
                    attn_sum = self._attn_refine_state.attn_sum[si]
                    attn_count = self._attn_refine_state.attn_count[si]
                    if attn_sum is not None and attn_count > 0:
                        src_attn_map = (attn_sum / float(attn_count)).detach().clone()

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
                        src_attn_map=src_attn_map,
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
        # Decode cached indices to reconstruct the source image.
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
            print(
                f"Resizing source image from {input_H}x{input_W} to "
                f"{model_H}x{model_W} (model resolution for pn={model_pn})..."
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

        # Auto-set / clamp reassemble_cutoff based on source image resolution.
        # Scales whose pixel resolution exceeds the source image inject
        # upsampling blur when their source GT tokens are reassembled.
        max_reassemble = self._compute_max_reassemble_scale(
            model_H, model_W, scale_schedule, self.model.apply_spatial_patchify
        )
        if max_reassemble < len(scale_schedule):
            if max_reassemble < gamma:
                # Source image is so small that the blur boundary falls within
                # the always-preserved gamma range — no cutoff needed.
                print(
                    f"Note: source image {input_H}x{input_W} is lower-res "
                    f"than scale {max_reassemble}, but gamma={gamma} already "
                    "preserves those scales. No reassemble_cutoff auto-set."
                )
            elif reassemble_cutoff is None:
                reassemble_cutoff = max_reassemble
                print(
                    f"Auto-setting reassemble_cutoff={reassemble_cutoff} "
                    f"(source image {input_H}x{input_W} is lower-res than "
                    "the model's native resolution)"
                )
            elif reassemble_cutoff > max_reassemble:
                print(
                    f"Clamping reassemble_cutoff from {reassemble_cutoff} to "
                    f"{max_reassemble} (source image {input_H}x{input_W} is "
                    "lower-res than the model's native resolution)"
                )
                reassemble_cutoff = max_reassemble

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
            print(
                f"Output: Resizing image from {output_H}x{output_W} to"
                f" {input_H}x{input_W}"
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
