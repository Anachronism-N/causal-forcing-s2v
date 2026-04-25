"""
EXP-6: Participative Compression (Deep Forcing)

Training-free inference modification that replaces standard FIFO cache eviction
with Top-C token selection from DeepForcing's Participative Compression.

When the KV cache is full:
  1. Compute attention scores: fused = sum(recent_q) @ all_keys
  2. Select: keep sink + top-C from old region + recent R
  3. Prune cache in-place via gather
  4. Apply Sink RoPE delta compensation (reuse from EXP-1)

Works WITH EXP-1 (Sink RoPE) for the combined Deep Forcing effect.

Reference: Deep Forcing (arxiv:2512.05081), PCConfig, _mkv_select_indices, _mkv_prune_cache
"""
import torch
import math
import types
from wan.modules.attention import attention
from wan.modules.causal_model_exp1 import _rope_time_delta_mul_


class PCConfig:
    """Configuration for Participative Compression."""

    def __init__(
        self,
        capacity=1560 * 15,
        window=1560 * 4,
        fusion="sum",
        topc_max_reuse=7,
    ):
        """
        Args:
            capacity: total KV capacity (sink + top-C + recent window)
            window: R - recent window size in tokens
            fusion: 'sum' or 'max' - how to fuse recent query scores
            topc_max_reuse: max times a token can be selected by Top-C before exclusion (0 = unlimited)
        """
        self.capacity = int(capacity)
        self.window = int(window)
        self.fusion = fusion
        self.topc_max_reuse = max(0, int(topc_max_reuse))


def _mkv_update_win_q(kv_cache, new_q, R):
    """
    Append recent queries to the win_q buffer and keep only the last R tokens.

    Args:
        kv_cache: dict with optional 'win_q' entry
        new_q: [B, S, H, D] new query tokens (already RoPE'd)
        R: max recent query buffer size
    """
    new_q = new_q.detach()
    if "win_q" not in kv_cache or kv_cache["win_q"] is None:
        kv_cache["win_q"] = new_q
    else:
        kv_cache["win_q"] = torch.cat([kv_cache["win_q"], new_q], dim=1)
    if kv_cache["win_q"].shape[1] > R:
        kv_cache["win_q"] = kv_cache["win_q"][:, -R:]


def _mkv_select_indices(
    scores_fused, T, R_eff, sink_tokens, top_c, device,
    topc_counts=None, topc_max_reuse=0,
):
    """
    Build keep indices per-batch: [sink] + top_c_from_old + [recent R].

    Args:
        scores_fused: [B, T] fused attention scores
        T: total tokens in augmented cache
        R_eff: effective recent window size
        sink_tokens: number of sink tokens to always keep
        top_c: number of top-C tokens to select from old region
        device: torch device
        topc_counts: [B, T] per-token selection counts (optional)
        topc_max_reuse: max reuse count (0 = unlimited)

    Returns:
        keep_lists: list of [keep_len] index tensors per batch
        protect_lists: list of top-C selected index tensors per batch
        topc_selected_lists: same as protect_lists (for count tracking)
    """
    B = scores_fused.shape[0]
    keep_lists = []
    protect_lists = []
    topc_selected_lists = []

    recent_idx = torch.arange(max(0, T - R_eff), T, device=device)
    sink_idx = (
        torch.arange(0, sink_tokens, device=device)
        if sink_tokens > 0
        else torch.tensor([], device=device, dtype=torch.long)
    )

    # Candidate old region = [sink_tokens, T - R_eff)
    old_end = max(0, T - R_eff)
    cand_start = min(sink_tokens, old_end)
    cand_len = max(0, old_end - cand_start)

    if cand_len == 0 or top_c <= 0:
        for _ in range(B):
            keep_lists.append(torch.cat([sink_idx, recent_idx]).clone())
            protect_lists.append(torch.tensor([], device=device, dtype=torch.long))
            topc_selected_lists.append(torch.tensor([], device=device, dtype=torch.long))
        return keep_lists, protect_lists, topc_selected_lists

    candidate_idx = torch.arange(cand_start, old_end, device=device)
    k = min(int(top_c), cand_len)

    for b in range(B):
        scores_b = scores_fused[b, cand_start:old_end]
        counts_b = topc_counts[b, cand_start:old_end] if topc_counts is not None else None

        if counts_b is not None and topc_max_reuse > 0:
            valid_mask = counts_b < topc_max_reuse
            if not torch.any(valid_mask):
                selected_b = torch.tensor([], device=device, dtype=torch.long)
            else:
                allowed_scores = scores_b[valid_mask]
                allowed_idx = candidate_idx[valid_mask]
                k_eff = min(k, allowed_idx.numel())
                if k_eff > 0:
                    _, top_local = torch.topk(allowed_scores, k=k_eff, dim=0)
                    selected_b = torch.sort(allowed_idx[top_local])[0]
                else:
                    selected_b = torch.tensor([], device=device, dtype=torch.long)
        else:
            k_eff = min(k, candidate_idx.numel())
            if k_eff > 0:
                _, top_local = torch.topk(scores_b, k=k_eff, dim=0)
                selected_b = torch.sort(candidate_idx[top_local])[0]
            else:
                selected_b = torch.tensor([], device=device, dtype=torch.long)

        protect_b = torch.unique(selected_b, sorted=True)
        keep_b = torch.unique(torch.cat([sink_idx, protect_b, recent_idx]), sorted=True)
        keep_lists.append(keep_b)
        protect_lists.append(protect_b)
        topc_selected_lists.append(protect_b)

    return keep_lists, protect_lists, topc_selected_lists


def _mkv_prune_cache(
    kv_cache,
    keep_lists,
    protect_lists,
    sink_tokens,
    topc_selected_lists=None,
    topc_max_reuse=0,
    source_k=None,
    source_v=None,
    source_topc_counts=None,
):
    """
    In-place cache compression: gather kept positions to the front of the buffer.

    Args:
        kv_cache: dict with 'k', 'v' [B, T, H, D] and metadata
        keep_lists: per-batch index tensors of positions to keep
        protect_lists: per-batch index tensors of top-C selected positions
        sink_tokens: number of sink tokens
        topc_selected_lists: per-batch top-C selected indices (for count update)
        topc_max_reuse: max reuse count
        source_k/v: optional augmented K/V to gather from (instead of kv_cache)
        source_topc_counts: optional augmented counts to gather from
    """
    K_dst = kv_cache["k"]
    V_dst = kv_cache["v"]
    K_src = source_k if source_k is not None else K_dst
    V_src = source_v if source_v is not None else V_dst
    B, T, H, D = K_dst.shape
    device = K_dst.device
    max_keep = max(len(idx) for idx in keep_lists) if keep_lists else 0

    newK = torch.zeros((B, max_keep, H, D), dtype=K_dst.dtype, device=device)
    newV = torch.zeros((B, max_keep, H, D), dtype=V_dst.dtype, device=device)

    topc_counts = kv_cache.get("topc_select_counts", None)
    counts_src = source_topc_counts if source_topc_counts is not None else topc_counts
    newCounts = None
    if topc_counts is not None:
        newCounts = torch.zeros_like(topc_counts)

    for b in range(B):
        idx = keep_lists[b]
        keep_len = len(idx)
        if keep_len == 0:
            continue
        gather_index = idx.view(-1, 1, 1).expand(keep_len, H, D)
        newK[b, :keep_len] = torch.gather(K_src[b], dim=0, index=gather_index)
        newV[b, :keep_len] = torch.gather(V_src[b], dim=0, index=gather_index)

        if newCounts is not None and counts_src is not None:
            newCounts[b, :keep_len] = counts_src[b, idx]
            if topc_selected_lists is not None and topc_max_reuse > 0:
                selected = topc_selected_lists[b]
                if selected.numel() > 0:
                    sel_positions = torch.searchsorted(idx, selected)
                    newCounts[b, sel_positions] += 1

    # Write back
    K_dst[:, :max_keep] = newK
    V_dst[:, :max_keep] = newV
    if T > max_keep:
        K_dst[:, max_keep:] = 0
        V_dst[:, max_keep:] = 0

    if newCounts is not None:
        topc_counts.zero_()
        topc_counts[:, :max_keep] = newCounts[:, :max_keep]

    kv_cache["local_end_index"].fill_(max_keep)


def _make_exp6_forward(self_attn, freqs, pc_config):
    """
    Create a patched forward method for CausalWanSelfAttention that replaces
    standard FIFO eviction with Participative Compression (Top-C selection).

    Also applies Sink RoPE re-alignment from EXP-1 on the sink portion.

    Args:
        self_attn: the CausalWanSelfAttention module being patched
        freqs: model's RoPE frequencies
        pc_config: PCConfig instance
    """
    from wan.modules.causal_model import causal_rope_apply

    def patched_forward(
        x, seq_lens, grid_sizes, freqs_arg,
        block_mask, kv_cache=None, current_start=0, cache_start=None
    ):
        b, s, n, d = *x.shape[:2], self_attn.num_heads, self_attn.head_dim
        if cache_start is None:
            cache_start = current_start

        if kv_cache is None:
            # Training path: delegate to original behavior
            from wan.modules.model import rope_apply
            from torch.nn.attention.flex_attention import flex_attention as _flex_attention
            roped_query = rope_apply(
                self_attn.norm_q(self_attn.q(x)).view(b, s, n, d),
                grid_sizes, freqs_arg
            ).type_as(x)
            roped_key = rope_apply(
                self_attn.norm_k(self_attn.k(x)).view(b, s, n, d),
                grid_sizes, freqs_arg
            ).type_as(x)
            v = self_attn.v(x).view(b, s, n, d)

            padded_length = math.ceil(s / 128) * 128 - s
            padded_roped_query = torch.cat([roped_query, torch.zeros([b, padded_length, n, d], device=x.device, dtype=x.dtype)], dim=1)
            padded_roped_key = torch.cat([roped_key, torch.zeros([b, padded_length, n, d], device=x.device, dtype=x.dtype)], dim=1)
            padded_v = torch.cat([v, torch.zeros([b, padded_length, n, d], device=x.device, dtype=x.dtype)], dim=1)

            x_out = _flex_attention(
                query=padded_roped_query.transpose(2, 1),
                key=padded_roped_key.transpose(2, 1),
                value=padded_v.transpose(2, 1),
                block_mask=block_mask
            )[:, :, :-padded_length].transpose(2, 1)
            x_out = x_out.flatten(2)
            x_out = self_attn.o(x_out)
            return x_out

        # === Inference path with KV cache + Participative Compression ===
        q = self_attn.norm_q(self_attn.q(x)).view(b, s, n, d)
        k = self_attn.norm_k(self_attn.k(x)).view(b, s, n, d)
        v = self_attn.v(x).view(b, s, n, d)

        frame_seqlen = math.prod(grid_sizes[0][1:]).item()
        current_start_frame = current_start // frame_seqlen
        roped_query = causal_rope_apply(q, grid_sizes, freqs_arg, start_frame=current_start_frame).type_as(v)
        roped_key = causal_rope_apply(k, grid_sizes, freqs_arg, start_frame=current_start_frame).type_as(v)

        current_end = current_start + roped_query.shape[1]
        sink_tokens = self_attn.sink_size * frame_seqlen
        kv_cache_size = kv_cache["k"].shape[1]
        num_new_tokens = roped_query.shape[1]
        prev_local_end = kv_cache["local_end_index"].item()

        # Initialize topc_select_counts if needed
        if "topc_select_counts" not in kv_cache:
            kv_cache["topc_select_counts"] = torch.zeros(
                (kv_cache["k"].shape[0], kv_cache_size),
                dtype=torch.long,
                device=kv_cache["k"].device,
            )

        # Update recent query buffer for PC scoring
        _mkv_update_win_q(kv_cache, roped_query, R=pc_config.window)

        # Check if we need eviction
        needs_eviction = (
            self_attn.local_attn_size != -1
            and (current_end > kv_cache["global_end_index"].item())
            and (num_new_tokens + prev_local_end > kv_cache_size)
        )

        new_tokens_integrated = False
        orig_prev_local_end = prev_local_end  # save before pruning updates it

        if needs_eviction:
            available_slots = kv_cache_size - prev_local_end

            if available_slots < num_new_tokens:
                # === Participative Compression eviction ===
                cached_len = prev_local_end
                B_cache = kv_cache["k"].shape[0]
                topc_counts = kv_cache["topc_select_counts"]

                # Build augmented cache: existing + new tokens
                if cached_len > 0:
                    K_aug = torch.cat([kv_cache["k"][:, :cached_len], roped_key], dim=1)
                    V_aug = torch.cat([kv_cache["v"][:, :cached_len], v], dim=1)
                    counts_existing = topc_counts[:, :cached_len]
                    zeros_new = torch.zeros(
                        (B_cache, num_new_tokens),
                        dtype=topc_counts.dtype, device=topc_counts.device,
                    )
                    counts_aug = torch.cat([counts_existing, zeros_new], dim=1)
                else:
                    K_aug = roped_key
                    V_aug = v
                    counts_aug = torch.zeros(
                        (B_cache, num_new_tokens),
                        dtype=topc_counts.dtype, device=topc_counts.device,
                    )

                cached_len_aug = cached_len + num_new_tokens

                # Compute fused attention scores for Top-C selection
                win_q = kv_cache.get("win_q", None)
                R_eff = min(win_q.shape[1], cached_len_aug) if win_q is not None else 0

                if R_eff > 0 and cached_len_aug > 0:
                    recent_q = win_q[:, -R_eff:]

                    # Flatten K for matmul: [B, T, H*D]
                    k_flat = K_aug.reshape(K_aug.shape[0], cached_len_aug, -1)
                    k_trans = k_flat.transpose(1, 2).contiguous()  # [B, H*D, T]

                    scale = 1.0 / (math.sqrt(self_attn.head_dim) * self_attn.num_heads)

                    if pc_config.fusion == "sum":
                        # Sum fusion: aggregate recent queries then single matmul
                        q_sum_flat = recent_q.reshape(recent_q.shape[0], R_eff, -1).sum(dim=1, keepdim=True)
                        fused = torch.bmm(q_sum_flat, k_trans).squeeze(1).to(torch.float32)
                        fused.mul_(scale)
                    else:
                        # Max fusion: per-query scores, take element-wise max
                        q_flat = recent_q.reshape(recent_q.shape[0], R_eff, -1)
                        fused = torch.full(
                            (q_flat.shape[0], cached_len_aug),
                            -float("inf"),
                            device=K_aug.device,
                            dtype=torch.float32,
                        )
                        step = max(1, min(256, R_eff))
                        for start in range(0, R_eff, step):
                            end = min(R_eff, start + step)
                            q_chunk = q_flat[:, start:end]
                            scores_chunk = torch.matmul(q_chunk, k_trans).to(torch.float32)
                            scores_chunk.mul_(scale)
                            chunk_max = scores_chunk.amax(dim=1)
                            fused = torch.maximum(fused, chunk_max)

                    # Mask out sink and recent regions from scoring (they are always kept)
                    forced_sink = min(sink_tokens, cached_len_aug)
                    fused[:, max(0, cached_len_aug - R_eff):] = -float("inf")
                    if forced_sink > 0:
                        fused[:, :forced_sink] = -float("inf")

                    # Compute capacity and top-C count
                    total_cap = min(pc_config.capacity, kv_cache_size)
                    total_cap = max(total_cap, forced_sink + R_eff)
                    total_cap = min(total_cap, cached_len_aug)
                    top_c = max(0, total_cap - forced_sink - R_eff)

                    # Select indices
                    keep_lists, protect_lists, topc_selected = _mkv_select_indices(
                        fused, T=cached_len_aug, R_eff=R_eff,
                        sink_tokens=forced_sink, top_c=top_c, device=K_aug.device,
                        topc_counts=counts_aug,
                        topc_max_reuse=pc_config.topc_max_reuse,
                    )

                    # Prune cache
                    _mkv_prune_cache(
                        kv_cache,
                        keep_lists,
                        protect_lists,
                        forced_sink,
                        topc_selected_lists=topc_selected,
                        topc_max_reuse=pc_config.topc_max_reuse,
                        source_k=K_aug,
                        source_v=V_aug,
                        source_topc_counts=counts_aug,
                    )

                    prev_local_end = kv_cache["local_end_index"].item()
                    new_tokens_integrated = True

            if not new_tokens_integrated:
                # Fallback to standard FIFO eviction with Sink RoPE (EXP-1)
                num_evicted_tokens = num_new_tokens + prev_local_end - kv_cache_size
                num_rolled_tokens = prev_local_end - num_evicted_tokens - sink_tokens
                num_rolled_tokens = max(0, num_rolled_tokens)

                kv_cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    kv_cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                kv_cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    kv_cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

                # EXP-1: Sink RoPE re-alignment after FIFO eviction
                num_evicted_frames = num_evicted_tokens // frame_seqlen
                if sink_tokens > 0 and num_evicted_frames > 0:
                    _rope_time_delta_mul_(
                        kv_cache["k"][:, :sink_tokens],
                        freqs.to(kv_cache["k"].device),
                        delta_frames=num_evicted_frames,
                    )

                local_end_index = prev_local_end + current_end - \
                    kv_cache["global_end_index"].item() - num_evicted_tokens
                local_start_index = local_end_index - num_new_tokens
                kv_cache["k"][:, local_start_index:local_end_index] = roped_key
                kv_cache["v"][:, local_start_index:local_end_index] = v
                kv_cache["local_end_index"].fill_(local_end_index)
        else:
            # No eviction needed - just append new tokens
            local_end_index = prev_local_end + current_end - kv_cache["global_end_index"].item()
            local_start_index = local_end_index - num_new_tokens
            kv_cache["k"][:, local_start_index:local_end_index] = roped_key
            kv_cache["v"][:, local_start_index:local_end_index] = v

        if new_tokens_integrated:
            local_end_index = kv_cache["local_end_index"].item()
        else:
            kv_cache["local_end_index"].fill_(local_end_index)

        # === Sink RoPE delta compensation (EXP-1 style) ===
        # Apply after eviction, before building the attention window.
        if new_tokens_integrated and sink_tokens > 0:
            # PC eviction path: compute equivalent FIFO eviction delta
            # Use orig_prev_local_end (before _mkv_prune_cache updated it)
            eviction_delta = (orig_prev_local_end + num_new_tokens - kv_cache_size) // frame_seqlen
        elif needs_eviction and not new_tokens_integrated and sink_tokens > 0:
            # FIFO fallback path: already handled above (lines 420-426)
            eviction_delta = 0  # already applied in the FIFO branch
        else:
            eviction_delta = 0

        if new_tokens_integrated and sink_tokens > 0 and eviction_delta > 0:
            sink_len = min(local_end_index, sink_tokens)
            if sink_len > 0:
                _rope_time_delta_mul_(
                    kv_cache["k"][:, :sink_len],
                    freqs.to(kv_cache["k"].device),
                    delta_frames=eviction_delta,
                )

        # Mark PC as active persistently once first eviction happens
        if new_tokens_integrated:
            kv_cache["_pc_active"] = True

        # === Build attention window ===
        pc_active = kv_cache.get("_pc_active", False)
        if pc_active and self_attn.sink_size > 0:
            # After PC pruning, cache layout is [sink | top-c | recent].
            # PC already selected what to keep, so just use the valid portion
            # capped at max_attention_size.
            win_end = local_end_index
            win_start = max(0, local_end_index - self_attn.max_attention_size)
            key_win = kv_cache["k"][:, win_start:win_end]
            val_win = kv_cache["v"][:, win_start:win_end]
        else:
            # Simple slice window (no PC yet)
            key_win = kv_cache["k"][:, max(0, local_end_index - self_attn.max_attention_size):local_end_index]
            val_win = kv_cache["v"][:, max(0, local_end_index - self_attn.max_attention_size):local_end_index]

        x_out = attention(roped_query, key_win, val_win)
        kv_cache["global_end_index"].fill_(current_end)

        x_out = x_out.flatten(2)
        x_out = self_attn.o(x_out)
        return x_out

    return patched_forward


def patch_model_exp6(model, sink_size=3, local_attn_size=12, pc_config=None):
    """
    Apply Participative Compression (EXP-6) to a loaded CausalWanModel.

    Sets up sink tokens, local attention, and PC config, then patches each
    attention block's forward to use Top-C selection instead of FIFO eviction.

    Args:
        model: CausalWanModel instance (already loaded with weights)
        sink_size: number of frames to keep as sink (default 3)
        local_attn_size: local attention window in frames (default 12)
        pc_config: PCConfig instance (required)
    """
    assert pc_config is not None, "pc_config is required for EXP-6"
    print(f"[EXP-6] Participative Compression: sink_size={sink_size}, local_attn_size={local_attn_size}")
    print(f"[EXP-6] PC config: capacity={pc_config.capacity}, window={pc_config.window}, "
          f"fusion={pc_config.fusion}, topc_max_reuse={pc_config.topc_max_reuse}")

    model.local_attn_size = local_attn_size
    freqs = model.freqs

    for i, block in enumerate(model.blocks):
        attn = block.self_attn
        attn.sink_size = sink_size
        attn.local_attn_size = local_attn_size
        attn.max_attention_size = local_attn_size * 1560

        patched_fwd = _make_exp6_forward(attn, freqs, pc_config)
        attn.forward = patched_fwd

    print(f"[EXP-6] Patched {len(model.blocks)} attention blocks with Participative Compression")


def apply_exp6(
    model,
    sink_size=3,
    local_attn_size=12,
    pc_capacity=1560 * 15,
    pc_window=1560 * 4,
    pc_fusion="sum",
    pc_topc_max_reuse=7,
):
    """High-level API: Apply EXP-6 (Participative Compression) to model."""
    pc_config = PCConfig(
        capacity=pc_capacity,
        window=pc_window,
        fusion=pc_fusion,
        topc_max_reuse=pc_topc_max_reuse,
    )
    patch_model_exp6(
        model,
        sink_size=sink_size,
        local_attn_size=local_attn_size,
        pc_config=pc_config,
    )
