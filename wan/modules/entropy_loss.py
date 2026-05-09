"""
Differentiable attention entropy loss for entropy regularization.

During training, computes attention entropy from Q and K tensors
and returns a differentiable scalar that can be added to the main loss.

This is the training counterpart of `attention_utils.compute_attention_stats_chunked()`,
but operates WITH gradients and returns only the mean entropy (not temporal stats).

Memory-efficient: uses query token sampling and KV truncation to limit
peak memory usage while preserving gradient signal quality.
"""

import torch
import torch.nn.functional as F
import math


def compute_entropy_loss(
    query: torch.Tensor,
    key: torch.Tensor,
    sample_q: int = 256,
    max_kv_len: int = 4096,
    q_chunk_size: int = 256,
) -> torch.Tensor:
    """
    Compute differentiable mean attention entropy from Q and K tensors.

    Uses query token sampling and KV truncation to limit peak memory,
    while preserving gradients through the softmax and entropy calculation.

    Args:
        query: [B, H, Q_len, D] (roped query, after RoPE application)
        key:   [B, H, KV_len, D] (roped key, after RoPE application)
        sample_q: Number of query tokens to randomly sample (0 = use all)
        max_kv_len: Maximum KV length to use (truncate from the end)
        q_chunk_size: Process this many query tokens at a time

    Returns:
        mean_entropy: scalar tensor (with gradients) — mean entropy across
                      all heads, batch, and sampled query positions.
                      Typical range: [0, log(KV_len)].
    """
    B, H, Q, D = query.shape
    scale = 1.0 / math.sqrt(D)

    # Subsample query tokens to limit memory
    if sample_q > 0 and Q > sample_q:
        indices = torch.randperm(Q, device=query.device)[:sample_q]
        indices = indices.sort().values  # sort for cache-friendly access
        query = query[:, :, indices, :]  # [B, H, sample_q, D]
        Q = sample_q

    # Truncate KV length to limit memory (keep most recent keys)
    KV = key.shape[2]
    if max_kv_len > 0 and KV > max_kv_len:
        key = key[:, :, -max_kv_len:, :]
        KV = max_kv_len

    # Accumulate weighted entropy sum across chunks
    entropy_sum = torch.zeros(B, H, device=query.device, dtype=query.dtype)
    total_q = 0

    for q_start in range(0, Q, q_chunk_size):
        q_end = min(q_start + q_chunk_size, Q)
        chunk_len = q_end - q_start
        q_chunk = query[:, :, q_start:q_end, :]  # [B, H, chunk, D]

        # Compute attention weights (WITH gradients)
        scores = torch.matmul(q_chunk, key.transpose(-2, -1)) * scale  # [B, H, chunk, KV]
        attn = F.softmax(scores, dim=-1)  # [B, H, chunk, KV]

        # Entropy: -sum(p * log(p)) per query token
        p = attn.clamp(min=1e-8)
        ent = -(p * p.log()).sum(dim=-1)  # [B, H, chunk]
        entropy_sum = entropy_sum + ent.sum(dim=2)  # [B, H]

        total_q += chunk_len

    # Average over batch, heads, and query positions
    mean_entropy = entropy_sum.sum() / (B * H * total_q)

    return mean_entropy
