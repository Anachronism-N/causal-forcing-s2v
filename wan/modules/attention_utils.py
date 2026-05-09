"""
Attention analysis utilities for diagnosing self-attention patterns.

This module provides tools to extract and analyze attention weights
from the CausalWanSelfAttention layers, including:
- Attention weight extraction (replacing flex_attention for analysis)
- Per-head entropy computation
- Temporal attention decay analysis
- Lazy head identification
- Cross-layer similarity computation
"""

import torch
import torch.nn.functional as F
import math
from typing import Optional


def extract_attention_weights(
    query: torch.Tensor,
    key: torch.Tensor,
    causal_mask: Optional[torch.Tensor] = None,
    chunk_size: int = 256,
) -> torch.Tensor:
    """
    Compute attention weights (softmax(QK^T / sqrt(d_k))) without computing
    the full attention output. Memory-efficient via chunked computation.

    Args:
        query: [B, H, Q_len, D]
        key:   [B, H, KV_len, D]
        causal_mask: Optional [Q_len, KV_len] bool mask (True = attend)
        chunk_size: Process Q in chunks to limit peak memory

    Returns:
        attn_weights: [B, H, Q_len, KV_len] float32
    """
    B, H, Q, D = query.shape
    KV = key.shape[2]
    scale = 1.0 / math.sqrt(D)

    attn_weights = torch.zeros(B, H, Q, KV, dtype=torch.float32, device=query.device)

    for q_start in range(0, Q, chunk_size):
        q_end = min(q_start + chunk_size, Q)
        q_chunk = query[:, :, q_start:q_end, :]  # [B, H, chunk, D]

        # [B, H, chunk, KV]
        scores = torch.matmul(q_chunk.float(), key.float().transpose(-2, -1)) * scale

        if causal_mask is not None:
            mask_chunk = causal_mask[q_start:q_end, :]  # [chunk, KV]
            scores = scores.masked_fill(~mask_chunk.unsqueeze(0).unsqueeze(0), float('-inf'))

        attn_weights[:, :, q_start:q_end, :] = F.softmax(scores, dim=-1)

    return attn_weights


def compute_head_entropy(attn_weights: torch.Tensor) -> torch.Tensor:
    """
    Compute Shannon entropy of attention distribution for each head.

    Args:
        attn_weights: [B, H, Q_len, KV_len] attention probabilities

    Returns:
        entropy: [H] average entropy per head (averaged over batch and queries)
    """
    # Clamp for numerical stability
    p = attn_weights.clamp(min=1e-8)
    # -sum(p * log(p)) for each query position
    ent = -(p * p.log()).sum(dim=-1)  # [B, H, Q_len]
    # Average over batch and query positions
    return ent.mean(dim=(0, 2))  # [H]


def compute_temporal_attention_stats(
    attn_weights: torch.Tensor,
    frame_seqlen: int,
    query_frame_idx: int,
) -> dict:
    """
    Compute per-frame attention statistics: how much attention the current
    query frame pays to each historical frame.

    Args:
        attn_weights: [B, H, Q_len, KV_len]
        frame_seqlen: number of tokens per frame (e.g. 1560)
        query_frame_idx: which frame the query tokens belong to

    Returns:
        dict with:
            - 'per_frame_attn': [H, num_kv_frames] average attention to each frame
            - 'per_head_per_frame': [H, num_kv_frames] same as above
    """
    B, H, Q, KV = attn_weights.shape
    num_kv_frames = KV // frame_seqlen

    # Reshape KV dimension into (num_frames, frame_seqlen) and sum within each frame
    # attn_weights: [B, H, Q, KV] -> sum over tokens within each frame
    per_frame = torch.zeros(B, H, Q, num_kv_frames, device=attn_weights.device, dtype=torch.float32)
    for f in range(num_kv_frames):
        start = f * frame_seqlen
        end = start + frame_seqlen
        per_frame[:, :, :, f] = attn_weights[:, :, :, start:end].sum(dim=-1)

    # Average over batch and query tokens -> [H, num_kv_frames]
    per_head_per_frame = per_frame.mean(dim=(0, 2))

    return {
        'per_head_per_frame': per_head_per_frame,  # [H, num_kv_frames]
        'query_frame_idx': query_frame_idx,
    }


def compute_attention_stats_chunked(
    query: torch.Tensor,
    key: torch.Tensor,
    frame_seqlen: int = 1560,
    query_frame_idx: int = 0,
    q_chunk_size: int = 256,
) -> dict:
    """
    Compute attention entropy and temporal stats WITHOUT storing the full
    attention weight matrix. Processes query tokens in chunks and aggregates
    statistics on-the-fly.

    This is the recommended function for large models (14B: 40 heads × 32760 tokens).

    Args:
        query: [B, H, Q_len, D] (Q_len = one frame's tokens for causal, or all tokens)
        key:   [B, H, KV_len, D]
        frame_seqlen: tokens per frame (default 1560)
        query_frame_idx: which frame the query belongs to (for temporal stats)
        q_chunk_size: process this many query tokens at a time

    Returns:
        dict with:
            'entropy': [H] average entropy per head
            'temporal_per_head': [H, num_kv_frames] attention per frame per head
    """
    B, H, Q, D = query.shape
    KV = key.shape[2]
    scale = 1.0 / math.sqrt(D)
    num_kv_frames = max(1, KV // frame_seqlen)

    # Accumulators
    entropy_sum = torch.zeros(B, H, device=query.device, dtype=torch.float32)
    temporal_sum = torch.zeros(B, H, num_kv_frames, device=query.device, dtype=torch.float32)
    total_q = 0

    for q_start in range(0, Q, q_chunk_size):
        q_end = min(q_start + q_chunk_size, Q)
        chunk_len = q_end - q_start
        q_chunk = query[:, :, q_start:q_end, :]  # [B, H, chunk, D]

        # Compute attention weights for this chunk
        scores = torch.matmul(q_chunk.float(), key.float().transpose(-2, -1)) * scale  # [B, H, chunk, KV]
        attn = F.softmax(scores, dim=-1)  # [B, H, chunk, KV]

        # Entropy: -sum(p * log(p)) per query token, then sum across chunk
        p = attn.clamp(min=1e-8)
        ent = -(p * p.log()).sum(dim=-1)  # [B, H, chunk]
        entropy_sum += ent.sum(dim=2)  # [B, H]

        # Temporal stats: sum attention to each frame
        for f in range(num_kv_frames):
            f_start = f * frame_seqlen
            f_end = min(f_start + frame_seqlen, KV)
            temporal_sum[:, :, f] += attn[:, :, :, f_start:f_end].sum(dim=-1).sum(dim=2)

        total_q += chunk_len

        # Free intermediate tensors
        del scores, attn, p, ent

    # Average over batch and query tokens
    entropy_avg = entropy_sum.mean(dim=0) / total_q  # [H]
    temporal_avg = temporal_sum.mean(dim=0) / total_q  # [H, num_kv_frames]

    return {
        'entropy': entropy_avg,
        'temporal_per_head': temporal_avg,
        'query_frame_idx': query_frame_idx,
    }


def identify_lazy_heads(
    entropy_map: torch.Tensor,
    method: str = 'zscore',
    threshold: float = 2.0,
) -> list:
    """
    Identify "lazy" heads based on attention entropy.

    Lazy heads exhibit abnormally high entropy (near-uniform attention)
    or abnormally low entropy (attending to single position), indicating
    they are not performing useful computation.

    Args:
        entropy_map: [num_layers, num_heads] entropy values
        method: 'zscore' or 'absolute'
        threshold: z-score threshold (default 2.0) or absolute entropy threshold

    Returns:
        List of dicts: [{'layer': int, 'head': int, 'entropy': float, 'type': str}, ...]
    """
    lazy_heads = []
    num_layers, num_heads = entropy_map.shape

    if method == 'zscore':
        mean_ent = entropy_map.mean()
        std_ent = entropy_map.std()

        for l in range(num_layers):
            for h in range(num_heads):
                ent = entropy_map[l, h].item()
                z = (ent - mean_ent.item()) / (std_ent.item() + 1e-8)
                if z > threshold:
                    lazy_heads.append({
                        'layer': l, 'head': h, 'entropy': ent,
                        'z_score': z, 'type': 'uniform'
                    })
                elif z < -threshold:
                    lazy_heads.append({
                        'layer': l, 'head': h, 'entropy': ent,
                        'z_score': z, 'type': 'collapsed'
                    })
    elif method == 'absolute':
        for l in range(num_layers):
            for h in range(num_heads):
                ent = entropy_map[l, h].item()
                if ent > threshold:
                    lazy_heads.append({
                        'layer': l, 'head': h, 'entropy': ent,
                        'type': 'uniform'
                    })

    # Sort by layer (descending) to highlight deep layer issues
    lazy_heads.sort(key=lambda x: (-x['layer'], -x['entropy']))
    return lazy_heads


def compute_cross_layer_similarity(
    layer_entropies: list,
) -> torch.Tensor:
    """
    Compute cosine similarity between layers based on their entropy profiles.

    Args:
        layer_entropies: list of [num_heads] tensors, one per layer

    Returns:
        similarity_matrix: [num_layers, num_layers] cosine similarity
    """
    # Stack into [num_layers, num_heads]
    stacked = torch.stack(layer_entropies)  # [L, H]
    # Normalize
    normed = F.normalize(stacked.float(), dim=1)
    # Cosine similarity matrix
    return torch.mm(normed, normed.t())  # [L, L]
