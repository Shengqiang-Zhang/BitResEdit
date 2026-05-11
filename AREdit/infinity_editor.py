"""
InfinityEditor: Base class for training-free image editing with Infinity VAR model.

This module provides the shared infrastructure for all editing methods that
operate on the Infinity Visual Autoregressive model. It extracts the common
model interaction logic (text encoding, source caching, transformer forward
passes, attention refinement, etc.) from AREdit so that both discrete-token
and continuous-code-space editors can reuse it without duplication.

Two families of editors extend this base:
  - AREdit family (discrete token reassembly): AREdit, ISRR, PMC_MPT, CSAS, CAMEdit
  - ResidualEditor family (continuous code-space residual injection): DCRE, ECB, GBG, FDRI, SFDE
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)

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


@dataclass(frozen=True)
class PromptTokenGroup:
    """Describe one semantic token group on one side of the prompt diff."""

    key: str
    role: str
    prompt_side: str
    token_indices: List[int]
    tokens: List[str]
    text: str

    def to_dict(self) -> Dict[str, object]:
        """Serialize the token group into plain Python data."""
        return {
            "key": self.key,
            "role": self.role,
            "prompt_side": self.prompt_side,
            "token_indices": list(self.token_indices),
            "tokens": list(self.tokens),
            "text": self.text,
        }


@dataclass(frozen=True)
class PromptEditLayout:
    """Represent an operation-aware prompt alignment for one edit request."""

    source_tokens: List[str]
    target_tokens: List[str]
    preserved_groups: List[PromptTokenGroup]
    replace_pairs: List[Tuple[PromptTokenGroup, PromptTokenGroup]]
    insert_groups: List[PromptTokenGroup]
    delete_groups: List[PromptTokenGroup]

    def get_source_capture_groups(self) -> List[PromptTokenGroup]:
        """Return source-side groups needed to build source scene supports."""
        source_groups = list(self.preserved_groups)
        source_groups.extend(src_group for src_group, _ in self.replace_pairs)
        source_groups.extend(self.delete_groups)
        return source_groups

    def get_target_capture_groups(self) -> List[PromptTokenGroup]:
        """Return target-side groups needed to build target intent maps."""
        target_groups = [tgt_group for _, tgt_group in self.replace_pairs]
        target_groups.extend(self.insert_groups)
        return target_groups

    def get_source_operation_indices(self) -> List[int]:
        """Flatten source-side replace/delete token indices into one list."""
        flat_indices: Set[int] = set()
        for src_group, _ in self.replace_pairs:
            flat_indices.update(src_group.token_indices)
        for delete_group in self.delete_groups:
            flat_indices.update(delete_group.token_indices)
        return sorted(flat_indices)

    def get_target_operation_indices(self) -> List[int]:
        """Flatten target-side replace/insert token indices into one list."""
        flat_indices: Set[int] = set()
        for _, tgt_group in self.replace_pairs:
            flat_indices.update(tgt_group.token_indices)
        for insert_group in self.insert_groups:
            flat_indices.update(insert_group.token_indices)
        return sorted(flat_indices)

    def has_target_intent_groups(self) -> bool:
        """Report whether the target prompt defines a new object intent."""
        return bool(self.replace_pairs or self.insert_groups)

    def has_operations(self) -> bool:
        """Report whether the edit contains replace, insert, or delete groups."""
        return bool(self.replace_pairs or self.insert_groups or self.delete_groups)

    def to_dict(self) -> Dict[str, object]:
        """Serialize the edit layout into plain Python data."""
        return {
            "source_tokens": list(self.source_tokens),
            "target_tokens": list(self.target_tokens),
            "preserved_groups": [group.to_dict() for group in self.preserved_groups],
            "replace_pairs": [
                {
                    "source": src_group.to_dict(),
                    "target": tgt_group.to_dict(),
                }
                for src_group, tgt_group in self.replace_pairs
            ],
            "insert_groups": [group.to_dict() for group in self.insert_groups],
            "delete_groups": [group.to_dict() for group in self.delete_groups],
        }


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
    edit_layout: Optional[PromptEditLayout] = None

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
    capture_edit_region: bool = False
    edit_token_indices: Optional[List[int]] = None
    edit_token_weight_mode: str = "uniform"
    edit_token_weight_power: float = 1.0
    edit_region_apply_scales: Optional[List[bool]] = None
    edit_region_sum: Optional[List[Optional[torch.Tensor]]] = None
    edit_region_count: Optional[List[int]] = None
    edit_region_head_sum: Optional[List[Optional[torch.Tensor]]] = None
    edit_region_head_count: Optional[List[int]] = None
    edit_region_layer_maps: Optional[List[List[torch.Tensor]]] = None
    # Target-direction edit-region capture (for elastic gating)
    capture_tgt_edit_region: bool = False
    tgt_edit_token_indices: Optional[List[int]] = None
    tgt_edit_region_apply_scales: Optional[List[bool]] = None
    tgt_edit_region_sum: Optional[List[Optional[torch.Tensor]]] = None
    tgt_edit_region_count: Optional[List[int]] = None
    capture_named_src_edit_region: bool = False
    named_src_edit_token_groups: Optional[Dict[str, List[int]]] = None
    named_src_edit_token_weight_mode: str = "uniform"
    named_src_edit_token_weight_power: float = 1.0
    named_src_edit_region_apply_scales: Optional[List[bool]] = None
    named_src_edit_region_sum: Optional[Dict[str, List[Optional[torch.Tensor]]]] = None
    named_src_edit_region_count: Optional[Dict[str, List[int]]] = None
    capture_named_tgt_edit_region: bool = False
    named_tgt_edit_token_groups: Optional[Dict[str, List[int]]] = None
    named_tgt_edit_region_apply_scales: Optional[List[bool]] = None
    named_tgt_edit_region_sum: Optional[Dict[str, List[Optional[torch.Tensor]]]] = None
    named_tgt_edit_region_count: Optional[Dict[str, List[int]]] = None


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
        if self.state.capture_edit_region:
            if self.state.edit_region_apply_scales is None:
                return True
            if self.state.scale_idx < len(self.state.edit_region_apply_scales):
                if self.state.edit_region_apply_scales[self.state.scale_idx]:
                    return True
        if self.state.capture_tgt_edit_region:
            if self.state.tgt_edit_region_apply_scales is None:
                return True
            if self.state.scale_idx < len(self.state.tgt_edit_region_apply_scales):
                if self.state.tgt_edit_region_apply_scales[self.state.scale_idx]:
                    return True
        if self.state.capture_named_src_edit_region:
            if self.state.named_src_edit_region_apply_scales is None:
                return True
            if self.state.scale_idx < len(self.state.named_src_edit_region_apply_scales):
                if self.state.named_src_edit_region_apply_scales[self.state.scale_idx]:
                    return True
        if self.state.capture_named_tgt_edit_region:
            if self.state.named_tgt_edit_region_apply_scales is None:
                return True
            if self.state.scale_idx < len(self.state.named_tgt_edit_region_apply_scales):
                if self.state.named_tgt_edit_region_apply_scales[self.state.scale_idx]:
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

    def _accumulate_edit_region_attention(
        self,
        attn_weights: torch.Tensor,
        seq_lens: List[int],
    ) -> None:
        """Aggregate query-side attention mass toward edited text tokens.

        The captured map is per scale and averaged over selected batches/layers:
        map[q] = mean_h mean_{k in edited_tokens} attn[h, q, k].

        Also accumulates to ``tgt_edit_region_sum`` when target-direction
        capture is enabled (for attention-guided elastic gating).
        """
        if self.state.scale_schedule is None:
            return
        scale_idx = self.state.scale_idx
        if scale_idx >= len(self.state.scale_schedule):
            return
        _, scale_h, scale_w = self.state.scale_schedule[scale_idx]
        _, _, query_len, _ = attn_weights.shape
        if scale_h * scale_w != query_len:
            return

        # Helper: accumulate for a given set of token indices / buffers.
        def _accumulate(
            token_indices: List[int],
            region_sum: List[Optional[torch.Tensor]],
            region_count: List[int],
            apply_scales: Optional[List[bool]],
            token_weight_mode: str = "uniform",
            token_weight_power: float = 1.0,
            head_sum: Optional[List[Optional[torch.Tensor]]] = None,
            head_count: Optional[List[int]] = None,
            layer_maps: Optional[List[List[torch.Tensor]]] = None,
        ) -> None:
            if scale_idx >= len(region_sum):
                return
            if apply_scales is not None:
                if scale_idx >= len(apply_scales) or not apply_scales[scale_idx]:
                    return
            batch_indices = self.state.apply_batch_indices or [0]
            per_batch_maps: List[torch.Tensor] = []
            per_batch_head_maps: List[torch.Tensor] = []
            for batch_idx in batch_indices:
                if batch_idx >= attn_weights.shape[0]:
                    continue
                tgt_len = seq_lens[batch_idx]
                valid_token_indices = [
                    ti for ti in token_indices if 0 <= ti < tgt_len
                ]
                if not valid_token_indices:
                    continue
                token_idx_tensor = torch.tensor(
                    valid_token_indices,
                    device=attn_weights.device,
                    dtype=torch.long,
                )
                # [heads, query, edited_tokens]
                attn_slice = attn_weights[batch_idx, :, :, token_idx_tensor]
                if token_weight_mode == "saliency":
                    # Token saliency from average attention mass over heads+queries.
                    token_saliency = attn_slice.mean(dim=(0, 1))
                    token_weights = token_saliency.clamp(min=1e-8).pow(
                        token_weight_power
                    )
                    token_weights = token_weights / token_weights.sum().clamp(min=1e-8)
                    token_weights = token_weights.view(1, 1, -1)
                    weighted_attn_slice = attn_slice * token_weights
                    query_map = weighted_attn_slice.sum(dim=2).mean(dim=0)
                    head_query_map = weighted_attn_slice.sum(dim=2)
                else:
                    # Uniform weighting over edited tokens.
                    query_map = attn_slice.mean(dim=(0, 2))
                    head_query_map = attn_slice.mean(dim=2)
                # [heads, query, edited_tokens] -> [query]
                per_batch_maps.append(query_map.reshape(scale_h, scale_w))
                if head_sum is not None and head_count is not None:
                    per_batch_head_maps.append(
                        head_query_map.reshape(attn_slice.shape[0], scale_h, scale_w)
                    )
            if not per_batch_maps:
                return
            scale_map = (
                torch.stack(per_batch_maps, dim=0).mean(dim=0, keepdim=True)
            )
            if region_sum[scale_idx] is None:
                region_sum[scale_idx] = scale_map.detach().clone()
                region_count[scale_idx] = 1
            else:
                region_sum[scale_idx] = (
                    region_sum[scale_idx] + scale_map.detach()
                )
                region_count[scale_idx] += 1
            if (
                head_sum is not None
                and head_count is not None
                and scale_idx < len(head_sum)
                and per_batch_head_maps
            ):
                scale_head_map = torch.stack(per_batch_head_maps, dim=0).mean(dim=0)
                if head_sum[scale_idx] is None:
                    head_sum[scale_idx] = scale_head_map.detach().clone()
                    head_count[scale_idx] = 1
                else:
                    head_sum[scale_idx] = head_sum[scale_idx] + scale_head_map.detach()
                    head_count[scale_idx] += 1
            if layer_maps is not None and scale_idx < len(layer_maps):
                layer_maps[scale_idx].append(scale_map.detach().clone())

        # Source-direction capture (existing behaviour).
        if (
            self.state.capture_edit_region
            and self.state.edit_token_indices is not None
            and self.state.edit_region_sum is not None
            and self.state.edit_region_count is not None
        ):
            _accumulate(
                self.state.edit_token_indices,
                self.state.edit_region_sum,
                self.state.edit_region_count,
                self.state.edit_region_apply_scales,
                self.state.edit_token_weight_mode,
                self.state.edit_token_weight_power,
                self.state.edit_region_head_sum,
                self.state.edit_region_head_count,
                self.state.edit_region_layer_maps,
            )

        # Target-direction capture (elastic gating).
        if (
            self.state.capture_tgt_edit_region
            and self.state.tgt_edit_token_indices is not None
            and self.state.tgt_edit_region_sum is not None
            and self.state.tgt_edit_region_count is not None
        ):
            _accumulate(
                self.state.tgt_edit_token_indices,
                self.state.tgt_edit_region_sum,
                self.state.tgt_edit_region_count,
                self.state.tgt_edit_region_apply_scales,
                "uniform",
                1.0,
            )

        # Named source-group capture used by SCOPE-style scene decomposition.
        if (
            self.state.capture_named_src_edit_region
            and self.state.named_src_edit_token_groups is not None
            and self.state.named_src_edit_region_sum is not None
            and self.state.named_src_edit_region_count is not None
        ):
            for group_key, token_indices in self.state.named_src_edit_token_groups.items():
                region_sum = self.state.named_src_edit_region_sum.get(group_key)
                region_count = self.state.named_src_edit_region_count.get(group_key)
                if region_sum is None or region_count is None:
                    continue
                _accumulate(
                    token_indices,
                    region_sum,
                    region_count,
                    self.state.named_src_edit_region_apply_scales,
                    self.state.named_src_edit_token_weight_mode,
                    self.state.named_src_edit_token_weight_power,
                )

        # Named target-group capture used by SCOPE-style target intent maps.
        if (
            self.state.capture_named_tgt_edit_region
            and self.state.named_tgt_edit_token_groups is not None
            and self.state.named_tgt_edit_region_sum is not None
            and self.state.named_tgt_edit_region_count is not None
        ):
            for group_key, token_indices in self.state.named_tgt_edit_token_groups.items():
                region_sum = self.state.named_tgt_edit_region_sum.get(group_key)
                region_count = self.state.named_tgt_edit_region_count.get(group_key)
                if region_sum is None or region_count is None:
                    continue
                _accumulate(
                    token_indices,
                    region_sum,
                    region_count,
                    self.state.named_tgt_edit_region_apply_scales,
                    "uniform",
                    1.0,
                )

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
        self._accumulate_edit_region_attention(attn_weights, seq_lens)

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


class InfinityEditor:
    """Base class for training-free image editing with Infinity VAR model.

    Provides shared infrastructure for interacting with the Infinity model:
    - Text encoding and conditioning preparation
    - Source image caching (forward pass to capture distributions)
    - Transformer forward pass with KV caching
    - Attention refinement mechanism
    - Image reconstruction from cached indices

    Subclasses implement the actual editing logic in ``edit_image``.

    Two families of editors extend this base:
      - **AREdit** (discrete token reassembly): Computes masks and swaps tokens
      - **ResidualEditor** (continuous code-space): Computes and injects gated residuals
    """

    # Provide shared Infinity model interaction for all editor subclasses.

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
        Initialize with pre-loaded Infinity models.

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
        norm = InfinityEditor._normalize_token(token)
        return norm in {"</s>", "<s>", "<pad>"} or norm.startswith("<")

    @staticmethod
    def _is_function_token(token: str) -> bool:
        """Check whether a token is a lightweight function word."""
        norm = InfinityEditor._normalize_token(token)
        return norm in {
            "a",
            "an",
            "the",
            "and",
            "on",
            "in",
            "at",
            "by",
            "with",
            "to",
            "of",
            "for",
            "from",
            "into",
            "onto",
            "over",
            "under",
            "near",
            "beside",
            "behind",
            "around",
            "through",
            "sitting",
            "standing",
            "lying",
            "dressed",
            "wearing",
            "holding",
            "riding",
        }

    @staticmethod
    def _is_preserve_function_token(token: str) -> bool:
        """Check whether a token is too weak to help preserved-region capture."""
        norm = InfinityEditor._normalize_token(token)
        return norm in {
            "a",
            "an",
            "the",
            "and",
            "on",
            "in",
            "at",
            "by",
            "with",
            "to",
            "of",
            "for",
            "from",
            "into",
            "onto",
            "over",
            "under",
            "near",
            "beside",
            "behind",
            "around",
            "through",
            "photo",
            "image",
            "picture",
            "portrait",
            "illustration",
            "shot",
            "scene",
        }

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
        layout = self._compute_edit_layout(source_prompt, target_prompt)
        src_tokens = layout.source_tokens
        tgt_tokens = layout.target_tokens
        src_edit_indices = layout.get_source_operation_indices()
        tgt_edit_indices = layout.get_target_operation_indices()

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

    @staticmethod
    def _group_tokens_to_text(tokens: List[str], token_indices: List[int]) -> str:
        """Convert token indices into a compact human-readable text span."""
        normalized_tokens = [
            InfinityEditor._normalize_token(tokens[token_idx])
            for token_idx in token_indices
            if 0 <= token_idx < len(tokens)
        ]
        normalized_tokens = [token for token in normalized_tokens if token]
        return " ".join(normalized_tokens)

    def _build_prompt_token_group(
        self,
        *,
        key: str,
        role: str,
        prompt_side: str,
        tokens: List[str],
        token_indices: List[int],
    ) -> Optional[PromptTokenGroup]:
        """Build one prompt token group after filtering special tokens."""
        valid_indices = [
            token_idx
            for token_idx in token_indices
            if (
                0 <= token_idx < len(tokens)
                and not self._is_special_token(tokens[token_idx])
                and self._normalize_token(tokens[token_idx]) != ""
            )
        ]
        semantic_indices = [
            token_idx
            for token_idx in valid_indices
            if not (
                self._is_preserve_function_token(tokens[token_idx])
                if role == "preserve"
                else self._is_function_token(tokens[token_idx])
            )
        ]
        if semantic_indices:
            valid_indices = semantic_indices
        elif role == "preserve":
            return None
        if not valid_indices:
            return None
        group_tokens = [tokens[token_idx] for token_idx in valid_indices]
        return PromptTokenGroup(
            key=key,
            role=role,
            prompt_side=prompt_side,
            token_indices=valid_indices,
            tokens=group_tokens,
            text=self._group_tokens_to_text(tokens, valid_indices),
        )

    def _compute_edit_layout(self, source_prompt: str, target_prompt: str) -> PromptEditLayout:
        """Compute an operation-aware prompt diff for SCOPE-style editing."""
        import difflib

        src_tokens = self._tokenize_prompt(source_prompt)
        tgt_tokens = self._tokenize_prompt(target_prompt)
        src_norm = [self._normalize_token(token) for token in src_tokens]
        tgt_norm = [self._normalize_token(token) for token in tgt_tokens]

        preserved_groups: List[PromptTokenGroup] = []
        replace_pairs: List[Tuple[PromptTokenGroup, PromptTokenGroup]] = []
        insert_groups: List[PromptTokenGroup] = []
        delete_groups: List[PromptTokenGroup] = []
        preserve_idx = 0
        replace_idx = 0
        insert_idx = 0
        delete_idx = 0

        matcher = difflib.SequenceMatcher(a=src_norm, b=tgt_norm)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                preserved_group = self._build_prompt_token_group(
                    key=f"preserve_{preserve_idx}",
                    role="preserve",
                    prompt_side="source",
                    tokens=src_tokens,
                    token_indices=list(range(i1, i2)),
                )
                if preserved_group is not None:
                    preserved_groups.append(preserved_group)
                    preserve_idx += 1
                continue
            if tag == "replace":
                src_group = self._build_prompt_token_group(
                    key=f"replace_src_{replace_idx}",
                    role="replace_source",
                    prompt_side="source",
                    tokens=src_tokens,
                    token_indices=list(range(i1, i2)),
                )
                tgt_group = self._build_prompt_token_group(
                    key=f"replace_tgt_{replace_idx}",
                    role="replace_target",
                    prompt_side="target",
                    tokens=tgt_tokens,
                    token_indices=list(range(j1, j2)),
                )
                if src_group is not None and tgt_group is not None:
                    replace_pairs.append((src_group, tgt_group))
                    replace_idx += 1
                    continue
                if src_group is not None:
                    delete_groups.append(
                        PromptTokenGroup(
                            key=f"delete_{delete_idx}",
                            role="delete",
                            prompt_side=src_group.prompt_side,
                            token_indices=src_group.token_indices,
                            tokens=src_group.tokens,
                            text=src_group.text,
                        )
                    )
                    delete_idx += 1
                if tgt_group is not None:
                    insert_groups.append(
                        PromptTokenGroup(
                            key=f"insert_{insert_idx}",
                            role="insert",
                            prompt_side=tgt_group.prompt_side,
                            token_indices=tgt_group.token_indices,
                            tokens=tgt_group.tokens,
                            text=tgt_group.text,
                        )
                    )
                    insert_idx += 1
                continue
            if tag == "delete":
                delete_group = self._build_prompt_token_group(
                    key=f"delete_{delete_idx}",
                    role="delete",
                    prompt_side="source",
                    tokens=src_tokens,
                    token_indices=list(range(i1, i2)),
                )
                if delete_group is not None:
                    delete_groups.append(delete_group)
                    delete_idx += 1
                continue
            if tag == "insert":
                insert_group = self._build_prompt_token_group(
                    key=f"insert_{insert_idx}",
                    role="insert",
                    prompt_side="target",
                    tokens=tgt_tokens,
                    token_indices=list(range(j1, j2)),
                )
                if insert_group is not None:
                    insert_groups.append(insert_group)
                    insert_idx += 1

        return PromptEditLayout(
            source_tokens=src_tokens,
            target_tokens=tgt_tokens,
            preserved_groups=preserved_groups,
            replace_pairs=replace_pairs,
            insert_groups=insert_groups,
            delete_groups=delete_groups,
        )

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
                # Rebind the shared wrapper state when a new editor instance
                # reuses an already-wrapped model inside the same notebook.
                block.ca.state = self._attn_refine_state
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
        state.capture_edit_region = False
        state.edit_token_indices = None
        state.edit_region_apply_scales = None
        state.edit_region_sum = None
        state.edit_region_count = None
        state.edit_region_head_sum = None
        state.edit_region_head_count = None
        state.edit_region_layer_maps = None
        state.edit_token_weight_mode = "uniform"
        state.edit_token_weight_power = 1.0
        state.capture_tgt_edit_region = False
        state.tgt_edit_token_indices = None
        state.tgt_edit_region_apply_scales = None
        state.tgt_edit_region_sum = None
        state.tgt_edit_region_count = None
        state.capture_named_src_edit_region = False
        state.named_src_edit_token_groups = None
        state.named_src_edit_token_weight_mode = "uniform"
        state.named_src_edit_token_weight_power = 1.0
        state.named_src_edit_region_apply_scales = None
        state.named_src_edit_region_sum = None
        state.named_src_edit_region_count = None
        state.capture_named_tgt_edit_region = False
        state.named_tgt_edit_token_groups = None
        state.named_tgt_edit_region_apply_scales = None
        state.named_tgt_edit_region_sum = None
        state.named_tgt_edit_region_count = None

    def _prepare_edit_region_capture(
        self,
        scale_schedule: List[Tuple[int, int, int]],
        edit_token_indices: List[int],
        max_resolution: int,
        apply_batch_indices: List[int],
        token_weight_mode: str = "uniform",
        token_weight_power: float = 1.0,
    ) -> None:
        """Prepare per-scale capture of edited-token cross-attention maps."""
        self._ensure_attention_refinement_wrapped()
        state = self._attn_refine_state
        state.scale_schedule = scale_schedule
        state.capture_edit_region = True
        state.edit_token_indices = edit_token_indices
        if token_weight_mode not in ("uniform", "saliency"):
            raise ValueError(
                f"Invalid token_weight_mode: {token_weight_mode!r}. "
                "Expected 'uniform' or 'saliency'."
            )
        if token_weight_power <= 0:
            raise ValueError(f"token_weight_power must be positive, got {token_weight_power}")
        state.edit_token_weight_mode = token_weight_mode
        state.edit_token_weight_power = float(token_weight_power)
        state.apply_batch_indices = apply_batch_indices
        state.edit_region_apply_scales = [
            max(pn[1], pn[2]) <= max_resolution for pn in scale_schedule
        ]
        state.edit_region_sum = [None for _ in scale_schedule]
        state.edit_region_count = [0 for _ in scale_schedule]
        state.edit_region_head_sum = [None for _ in scale_schedule]
        state.edit_region_head_count = [0 for _ in scale_schedule]
        state.edit_region_layer_maps = [[] for _ in scale_schedule]

    def _prepare_tgt_edit_region_capture(
        self,
        scale_schedule: List[Tuple[int, int, int]],
        tgt_edit_token_indices: List[int],
        max_resolution: int,
        apply_batch_indices: List[int],
    ) -> None:
        """Prepare per-scale capture of *target*-token cross-attention maps.

        This is the target-direction counterpart of
        :meth:`_prepare_edit_region_capture`.  Both run during the **same**
        edit forward pass — the attention hook accumulates to separate
        buffers so the two sets of maps remain independent.
        """
        self._ensure_attention_refinement_wrapped()
        state = self._attn_refine_state
        state.capture_tgt_edit_region = True
        state.tgt_edit_token_indices = tgt_edit_token_indices
        state.tgt_edit_region_apply_scales = [
            max(pn[1], pn[2]) <= max_resolution for pn in scale_schedule
        ]
        state.tgt_edit_region_sum = [None for _ in scale_schedule]
        state.tgt_edit_region_count = [0 for _ in scale_schedule]
        # Ensure shared fields are set even when source capture is disabled.
        if state.scale_schedule is None:
            state.scale_schedule = scale_schedule
        if state.apply_batch_indices is None:
            state.apply_batch_indices = apply_batch_indices

    def _prepare_named_src_edit_region_capture(
        self,
        scale_schedule: List[Tuple[int, int, int]],
        named_token_groups: Dict[str, List[int]],
        max_resolution: int,
        apply_batch_indices: List[int],
        token_weight_mode: str = "uniform",
        token_weight_power: float = 1.0,
    ) -> None:
        """Prepare per-scale source-side capture for multiple named token groups."""
        if not named_token_groups:
            return
        self._ensure_attention_refinement_wrapped()
        state = self._attn_refine_state
        state.scale_schedule = scale_schedule
        state.capture_named_src_edit_region = True
        state.named_src_edit_token_groups = {
            group_key: list(token_indices)
            for group_key, token_indices in named_token_groups.items()
        }
        if token_weight_mode not in ("uniform", "saliency"):
            raise ValueError(
                f"Invalid token_weight_mode: {token_weight_mode!r}. "
                "Expected 'uniform' or 'saliency'."
            )
        if token_weight_power <= 0:
            raise ValueError(f"token_weight_power must be positive, got {token_weight_power}")
        state.named_src_edit_token_weight_mode = token_weight_mode
        state.named_src_edit_token_weight_power = float(token_weight_power)
        state.apply_batch_indices = apply_batch_indices
        state.named_src_edit_region_apply_scales = [
            max(pn[1], pn[2]) <= max_resolution for pn in scale_schedule
        ]
        state.named_src_edit_region_sum = {
            group_key: [None for _ in scale_schedule]
            for group_key in named_token_groups
        }
        state.named_src_edit_region_count = {
            group_key: [0 for _ in scale_schedule]
            for group_key in named_token_groups
        }

    def _prepare_named_tgt_edit_region_capture(
        self,
        scale_schedule: List[Tuple[int, int, int]],
        named_token_groups: Dict[str, List[int]],
        max_resolution: int,
        apply_batch_indices: List[int],
    ) -> None:
        """Prepare per-scale target-side capture for multiple named token groups."""
        if not named_token_groups:
            return
        self._ensure_attention_refinement_wrapped()
        state = self._attn_refine_state
        state.capture_named_tgt_edit_region = True
        state.named_tgt_edit_token_groups = {
            group_key: list(token_indices)
            for group_key, token_indices in named_token_groups.items()
        }
        state.named_tgt_edit_region_apply_scales = [
            max(pn[1], pn[2]) <= max_resolution for pn in scale_schedule
        ]
        state.named_tgt_edit_region_sum = {
            group_key: [None for _ in scale_schedule]
            for group_key in named_token_groups
        }
        state.named_tgt_edit_region_count = {
            group_key: [0 for _ in scale_schedule]
            for group_key in named_token_groups
        }
        if state.scale_schedule is None:
            state.scale_schedule = scale_schedule
        if state.apply_batch_indices is None:
            state.apply_batch_indices = apply_batch_indices

    def _finalize_edit_region_capture(self) -> None:
        """Stop source edit-region accumulation while keeping captured maps."""
        if not hasattr(self, "_attn_refine_state") or self._attn_refine_state is None:
            return
        state = self._attn_refine_state
        state.capture_edit_region = False
        state.edit_token_indices = None
        state.edit_region_apply_scales = None
        state.edit_token_weight_mode = "uniform"
        state.edit_token_weight_power = 1.0

    def _finalize_named_src_edit_region_capture(self) -> None:
        """Stop named source-group accumulation while keeping captured maps."""
        if not hasattr(self, "_attn_refine_state") or self._attn_refine_state is None:
            return
        state = self._attn_refine_state
        state.capture_named_src_edit_region = False
        state.named_src_edit_token_groups = None
        state.named_src_edit_region_apply_scales = None
        state.named_src_edit_token_weight_mode = "uniform"
        state.named_src_edit_token_weight_power = 1.0

    def _get_captured_edit_region_map(
        self,
        scale_idx: int,
    ) -> Optional[torch.Tensor]:
        """Return the averaged edited-token attention map for one scale."""
        if not hasattr(self, "_attn_refine_state") or self._attn_refine_state is None:
            return None
        state = self._attn_refine_state
        if state.edit_region_sum is None or state.edit_region_count is None:
            return None
        if scale_idx >= len(state.edit_region_sum):
            return None
        if state.edit_region_sum[scale_idx] is None:
            return None
        count = state.edit_region_count[scale_idx]
        if count <= 0:
            return None
        return (state.edit_region_sum[scale_idx] / float(count)).detach().clone()

    def _get_captured_edit_region_head_map(
        self,
        scale_idx: int,
    ) -> Optional[torch.Tensor]:
        """Return the averaged per-head edited-token attention map for one scale."""
        if not hasattr(self, "_attn_refine_state") or self._attn_refine_state is None:
            return None
        state = self._attn_refine_state
        if state.edit_region_head_sum is None or state.edit_region_head_count is None:
            return None
        if scale_idx >= len(state.edit_region_head_sum):
            return None
        if state.edit_region_head_sum[scale_idx] is None:
            return None
        count = state.edit_region_head_count[scale_idx]
        if count <= 0:
            return None
        return (state.edit_region_head_sum[scale_idx] / float(count)).detach().clone()

    def _get_captured_edit_region_layer_maps(
        self,
        scale_idx: int,
    ) -> Optional[List[torch.Tensor]]:
        """Return per-layer edited-token attention maps captured for one scale."""
        if not hasattr(self, "_attn_refine_state") or self._attn_refine_state is None:
            return None
        state = self._attn_refine_state
        if state.edit_region_layer_maps is None:
            return None
        if scale_idx >= len(state.edit_region_layer_maps):
            return None
        layer_maps = state.edit_region_layer_maps[scale_idx]
        if not layer_maps:
            return None
        return [layer_map.detach().clone() for layer_map in layer_maps]

    def _get_captured_tgt_edit_region_map(
        self,
        scale_idx: int,
    ) -> Optional[torch.Tensor]:
        """Return the averaged *target*-token attention map for one scale."""
        if not hasattr(self, "_attn_refine_state") or self._attn_refine_state is None:
            return None
        state = self._attn_refine_state
        if state.tgt_edit_region_sum is None or state.tgt_edit_region_count is None:
            return None
        if scale_idx >= len(state.tgt_edit_region_sum):
            return None
        if state.tgt_edit_region_sum[scale_idx] is None:
            return None
        count = state.tgt_edit_region_count[scale_idx]
        if count <= 0:
            return None
        return (state.tgt_edit_region_sum[scale_idx] / float(count)).detach().clone()

    @staticmethod
    def _get_named_region_map_from_buffers(
        region_sum: Optional[Dict[str, List[Optional[torch.Tensor]]]],
        region_count: Optional[Dict[str, List[int]]],
        group_key: str,
        scale_idx: int,
    ) -> Optional[torch.Tensor]:
        """Read one named capture map from the stored accumulation buffers."""
        if region_sum is None or region_count is None:
            return None
        group_sum = region_sum.get(group_key)
        group_count = region_count.get(group_key)
        if group_sum is None or group_count is None:
            return None
        if scale_idx >= len(group_sum):
            return None
        if group_sum[scale_idx] is None:
            return None
        count = group_count[scale_idx]
        if count <= 0:
            return None
        return (group_sum[scale_idx] / float(count)).detach().clone()

    def _get_captured_named_src_edit_region_map(
        self,
        group_key: str,
        scale_idx: int,
    ) -> Optional[torch.Tensor]:
        """Return one captured source-side named-group attention map."""
        if not hasattr(self, "_attn_refine_state") or self._attn_refine_state is None:
            return None
        state = self._attn_refine_state
        return self._get_named_region_map_from_buffers(
            state.named_src_edit_region_sum,
            state.named_src_edit_region_count,
            group_key,
            scale_idx,
        )

    def _get_captured_named_tgt_edit_region_map(
        self,
        group_key: str,
        scale_idx: int,
    ) -> Optional[torch.Tensor]:
        """Return one captured target-side named-group attention map."""
        if not hasattr(self, "_attn_refine_state") or self._attn_refine_state is None:
            return None
        state = self._attn_refine_state
        return self._get_named_region_map_from_buffers(
            state.named_tgt_edit_region_sum,
            state.named_tgt_edit_region_count,
            group_key,
            scale_idx,
        )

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
