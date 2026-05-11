"""
ResidualEditor: Base class for continuous code-space residual injection methods.

This module provides the base class for all editing methods that operate in
continuous VAE code space using gated residual injection, rather than discrete
token reassembly. The ResidualEditor extends InfinityEditor with shared
infrastructure for computing spatial gates and applying residuals.

The core formulation shared by all subclasses:
    C_edit = C_src + G ⊙ (C_tgt - C_src)

where:
    G = spatial gate in [0, 1], computed from probability divergence
    C_src = continuous codes from source distribution
    C_tgt = continuous codes from target distribution
"""

from dataclasses import dataclass
from typing import List, Tuple

import torch

from AREdit.infinity_editor import InfinityEditor


@dataclass
class MultiPromptConditioning:
    """Pre-encoded conditioning for an N-branch batched forward.

    Used by GeoCFG-A2 (``ep_ctarcfg``) to run a 5-branch
    ``[tgt, neg, src_full, P_T^Δ, P_S^Δ]`` forward through the same
    ``_forward_blocks`` / ``_get_logits`` pipeline that the existing
    2-branch CFG path uses. Built once per example before the Pass-2
    loop and reused at every scale within the same KV-cache lifetime
    (the branch count must stay constant across all active scales —
    see plan §3.1).

    Attributes:
        cond_BD: ``[bs, channels]`` adaptive-norm conditioning.
        cond_BD_gss: ``[bs, channels]`` adaptive-norm gates.
        ca_kv: ``(kv_compact, cu_seqlens, max_seqlen)`` cross-attention
            KV pack with all N prompts concatenated and per-prompt
            ``cu_seqlens`` offset.
        bs: Total batch size ``N * B``.
        n_prompts: Number of prompts ``N``.
        per_branch_B: Per-prompt batch size ``B``.
    """

    cond_BD: torch.Tensor
    cond_BD_gss: torch.Tensor
    ca_kv: Tuple[torch.Tensor, torch.Tensor, int]
    bs: int
    n_prompts: int
    per_branch_B: int


class ResidualEditor(InfinityEditor):
    """Base class for continuous code-space residual injection editors.

    Extends InfinityEditor with common infrastructure for residual-based editing.
    All residual methods share the principle of computing edits as soft-gated
    residuals in continuous code space, avoiding discrete token quantization.

    Subclasses:
        - DCRE: Dual-Codebook Residual Editing
        - ECB: Expected Code Blending
        - GBG: Gaussian-Blurred Gate Fusion
        - FDRI: Frequency-Domain Residual Injection
        - SFDE: Scale-Frequency Disentangled Editing
    """

    @torch.no_grad()
    def encode_prompts_to_conditioning(
        self,
        prompts: List[str],
        per_branch_B: int = 1,
    ) -> MultiPromptConditioning:
        """Encode N prompts into a single concatenated batched conditioning.

        Each prompt contributes ``per_branch_B`` rows; the merged batch
        has shape ``[N * per_branch_B, ...]``. The cross-attention
        ``cu_seqlens`` are offset across prompts so each prompt's
        text-token range is its own causal block (matching the existing
        2-branch CFG offset logic at ``ResidualEdit/dcre.py:1640``).

        Args:
            prompts: List of prompt strings (length ``N``); ``None`` /
                empty entries are encoded as the empty string ``""`` so
                callers can use this for null branches.
            per_branch_B: Per-prompt batch size (always 1 for the current
                ``edit_image`` callers).

        Returns:
            :class:`MultiPromptConditioning` with the merged tensors.
        """
        if not prompts:
            raise ValueError("prompts must contain at least one entry")
        if per_branch_B != 1:
            # The existing call sites all use B=1; multi-batch support
            # would require duplicating the per-branch repeats below and
            # is intentionally deferred until needed.
            raise NotImplementedError("per_branch_B != 1 is not supported yet")
        cond_BDs: List[torch.Tensor] = []
        cond_BD_gsses: List[torch.Tensor] = []
        kv_compacts: List[torch.Tensor] = []
        cu_seqlens_list: List[torch.Tensor] = []
        max_seqlens: List[int] = []
        for prompt in prompts:
            text_cond = self.encode_text(prompt or "")
            c_bd, c_bd_gss, ca_kv = self._prepare_text_conditioning(text_cond)
            kv, cu_seq, mx_seq = ca_kv
            cond_BDs.append(c_bd)
            cond_BD_gsses.append(c_bd_gss)
            kv_compacts.append(kv)
            cu_seqlens_list.append(cu_seq)
            max_seqlens.append(int(mx_seq))
        cond_BD = torch.cat(cond_BDs, dim=0)
        cond_BD_gss = torch.cat(cond_BD_gsses, dim=0)
        kv_compact = torch.cat(kv_compacts, dim=0)
        # Build the merged ``cu_seqlens`` by offsetting each prompt's
        # tail past the previous prompts' total length. This mirrors
        # ``torch.cat([tgt_cu_seqlens, neg_cu_seqlens[1:] + tgt_cu_seqlens[-1]])``
        # extended to N prompts.
        merged_cu = [cu_seqlens_list[0]]
        running_offset = cu_seqlens_list[0][-1]
        for cu_next in cu_seqlens_list[1:]:
            merged_cu.append(cu_next[1:] + running_offset)
            running_offset = running_offset + cu_next[-1]
        cu_seqlens = torch.cat(merged_cu, dim=0)
        max_seqlen = max(max_seqlens)
        ca_kv_merged = (kv_compact, cu_seqlens, max_seqlen)
        bs = len(prompts) * per_branch_B
        return MultiPromptConditioning(
            cond_BD=cond_BD,
            cond_BD_gss=cond_BD_gss,
            ca_kv=ca_kv_merged,
            bs=bs,
            n_prompts=len(prompts),
            per_branch_B=per_branch_B,
        )
