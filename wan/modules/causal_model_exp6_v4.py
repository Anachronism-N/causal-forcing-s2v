"""
EXP-6 v4: Participative Compression with Correct Sink RoPE Delta

Fixes v1's incorrect Sink RoPE delta after PC pruning:
  - v1 estimated eviction_delta using FIFO formula, but PC removes non-contiguous
    tokens, so the temporal shift doesn't correspond to a clean frame delta.
  - v4 tracks the ACTUAL oldest cached frame before/after pruning and computes
    the correct delta from the real position change.

Also fixes attention window construction:
  - After PC pruning, the cache layout is [sink | top-c | recent], all contiguous
    and already compacted. Use the full valid region up to max_attention_size.

Reference: Deep Forcing (arxiv:2512.05081)
"""
import torch
import math
import types
from wan.modules.attention import attention
from wan.modules.causal_model_exp1 import _rope_time_delta_mul_
from wan.modules.causal_model_exp6 import (
    PCConfig,
    _mkv_update_win_q,
    _mkv_select_indices,
    _mkv_prune_cache,
)


def _make_exp6_v4_forward(self_attn, freqs, pc_config):
    """
    Create a patched forward with corrected Sink RoPE delta after PC pruning.

    Key differences from v1:
    1. Tracks actual frame positions of sink tokens to compute correct delta
    2. Only applies Sink RoPE delta on the PC eviction path (not duplicated)
    3. Clean attention window construction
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

        # Initialize per-token frame tracking for correct delta computation
        if "token_frame_idx" not in kv_cache:
            kv_cache["token_frame_idx"] = torch.zeros(
                kv_cache_size, dtype=torch.long, device=kv_cache["k"].device
            )

        # Initialize topc_select_counts
        if "topc_select_counts" not in kv_cache:
            kv_cache["topc_select_counts"] = torch.zeros(
                (kv_cache["k"].shape[0], kv_cache_size),
                dtype=torch.long, device=kv_cache["k"].device,
            )

        # Update recent query buffer for PC scoring
        _mkv_update_win_q(kv_cache, roped_query, R=pc_config.window)

        # Check if eviction needed
        needs_eviction = (
            self_attn.local_attn_size != -1
            and (current_end > kv_cache["global_end_index"].item())
            and (num_new_tokens + prev_local_end > kv_cache_size)
        )

        new_tokens_integrated = False

        if needs_eviction:
            available_slots = kv_cache_size - prev_local_end
            if available_slots < num_new_tokens:
                # === Participative Compression eviction ===
                cached_len = prev_local_end
                B_cache = kv_cache["k"].shape[0]
                topc_counts = kv_cache["topc_select_counts"]

                # Record the frame of the oldest non-sink token BEFORE pruning
                # (tokens just after sink region)
                if cached_len > sink_tokens:
                    oldest_frame_before = kv_cache["token_frame_idx"][sink_tokens].item()
                else:
                    oldest_frame_before = 0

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

                    # Also augment frame tracking
                    num_frames_block = grid_sizes[0][0].item()
                    new_frame_idx = torch.zeros(num_new_tokens, dtype=torch.long, device=kv_cache["k"].device)
                    for fi in range(num_frames_block):
                        ts = fi * frame_seqlen
                        te = ts + frame_seqlen
                        new_frame_idx[ts:te] = current_start_frame + fi
                    frame_idx_aug = torch.cat([
                        kv_cache["token_frame_idx"][:cached_len],
                        new_frame_idx,
                    ])
                else:
                    K_aug = roped_key
                    V_aug = v
                    counts_aug = torch.zeros(
                        (B_cache, num_new_tokens),
                        dtype=topc_counts.dtype, device=topc_counts.device,
                    )
                    num_frames_block = grid_sizes[0][0].item()
                    frame_idx_aug = torch.zeros(num_new_tokens, dtype=torch.long, device=kv_cache["k"].device)
                    for fi in range(num_frames_block):
                        ts = fi * frame_seqlen
                        te = ts + frame_seqlen
                        frame_idx_aug[ts:te] = current_start_frame + fi

                cached_len_aug = cached_len + num_new_tokens

                # Compute fused attention scores
                win_q = kv_cache.get("win_q", None)
                R_eff = min(win_q.shape[1], cached_len_aug) if win_q is not None else 0

                if R_eff > 0 and cached_len_aug > 0:
                    recent_q = win_q[:, -R_eff:]
                    k_flat = K_aug.reshape(K_aug.shape[0], cached_len_aug, -1)
                    k_trans = k_flat.transpose(1, 2).contiguous()
                    scale = 1.0 / (math.sqrt(self_attn.head_dim) * self_attn.num_heads)

                    if pc_config.fusion == "sum":
                        q_sum_flat = recent_q.reshape(recent_q.shape[0], R_eff, -1).sum(dim=1, keepdim=True)
                        fused = torch.bmm(q_sum_flat, k_trans).squeeze(1).to(torch.float32)
                        fused.mul_(scale)
                    else:
                        q_flat = recent_q.reshape(recent_q.shape[0], R_eff, -1)
                        fused = torch.full(
                            (q_flat.shape[0], cached_len_aug),
                            -float("inf"), device=K_aug.device, dtype=torch.float32,
                        )
                        step = max(1, min(256, R_eff))
                        for start in range(0, R_eff, step):
                            end = min(R_eff, start + step)
                            q_chunk = q_flat[:, start:end]
                            scores_chunk = torch.matmul(q_chunk, k_trans).to(torch.float32)
                            scores_chunk.mul_(scale)
                            chunk_max = scores_chunk.amax(dim=1)
                            fused = torch.maximum(fused, chunk_max)

                    # Mask out sink and recent
                    forced_sink = min(sink_tokens, cached_len_aug)
                    fused[:, max(0, cached_len_aug - R_eff):] = -float("inf")
                    if forced_sink > 0:
                        fused[:, :forced_sink] = -float("inf")

                    total_cap = min(pc_config.capacity, kv_cache_size)
                    total_cap = max(total_cap, forced_sink + R_eff)
                    total_cap = min(total_cap, cached_len_aug)
                    top_c = max(0, total_cap - forced_sink - R_eff)

                    keep_lists, protect_lists, topc_selected = _mkv_select_indices(
                        fused, T=cached_len_aug, R_eff=R_eff,
                        sink_tokens=forced_sink, top_c=top_c, device=K_aug.device,
                        topc_counts=counts_aug,
                        topc_max_reuse=pc_config.topc_max_reuse,
                    )

                    # Prune cache
                    _mkv_prune_cache(
                        kv_cache, keep_lists, protect_lists, forced_sink,
                        topc_selected_lists=topc_selected,
                        topc_max_reuse=pc_config.topc_max_reuse,
                        source_k=K_aug, source_v=V_aug,
                        source_topc_counts=counts_aug,
                    )

                    # Update frame tracking after pruning
                    new_local_end = kv_cache["local_end_index"].item()
                    if keep_lists and len(keep_lists[0]) > 0:
                        kept_frame_idx = frame_idx_aug[keep_lists[0]]
                        kv_cache["token_frame_idx"][:new_local_end] = kept_frame_idx[:new_local_end]

                    # Compute ACTUAL delta for Sink RoPE
                    if new_local_end > sink_tokens and sink_tokens > 0:
                        oldest_frame_after = kv_cache["token_frame_idx"][sink_tokens].item()
                        actual_delta = oldest_frame_after - oldest_frame_before
                        if actual_delta > 0:
                            _rope_time_delta_mul_(
                                kv_cache["k"][:, :sink_tokens],
                                freqs.to(kv_cache["k"].device),
                                delta_frames=actual_delta,
                            )

                    prev_local_end = new_local_end
                    new_tokens_integrated = True

            if not new_tokens_integrated:
                # Fallback: standard FIFO with Sink RoPE (EXP-1)
                num_evicted_tokens = num_new_tokens + prev_local_end - kv_cache_size
                num_rolled_tokens = prev_local_end - num_evicted_tokens - sink_tokens
                num_rolled_tokens = max(0, num_rolled_tokens)

                kv_cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    kv_cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                kv_cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    kv_cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                kv_cache["token_frame_idx"][sink_tokens:sink_tokens + num_rolled_tokens] = \
                    kv_cache["token_frame_idx"][sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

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

                # Update frame tracking for new tokens
                num_frames_block = grid_sizes[0][0].item()
                for fi in range(num_frames_block):
                    ts = local_start_index + fi * frame_seqlen
                    te = ts + frame_seqlen
                    kv_cache["token_frame_idx"][ts:te] = current_start_frame + fi

                kv_cache["local_end_index"].fill_(local_end_index)
        else:
            # No eviction — just append
            local_end_index = prev_local_end + current_end - kv_cache["global_end_index"].item()
            local_start_index = local_end_index - num_new_tokens
            kv_cache["k"][:, local_start_index:local_end_index] = roped_key
            kv_cache["v"][:, local_start_index:local_end_index] = v

            num_frames_block = grid_sizes[0][0].item()
            for fi in range(num_frames_block):
                ts = local_start_index + fi * frame_seqlen
                te = ts + frame_seqlen
                kv_cache["token_frame_idx"][ts:te] = current_start_frame + fi

        # Finalize local_end_index
        if new_tokens_integrated:
            local_end_index = kv_cache["local_end_index"].item()
        else:
            kv_cache["local_end_index"].fill_(local_end_index)

        # Build attention window
        win_end = local_end_index
        win_start = max(0, local_end_index - self_attn.max_attention_size)
        key_win = kv_cache["k"][:, win_start:win_end]
        val_win = kv_cache["v"][:, win_start:win_end]

        x_out = attention(roped_query, key_win, val_win)
        kv_cache["global_end_index"].fill_(current_end)

        x_out = x_out.flatten(2)
        x_out = self_attn.o(x_out)
        return x_out

    return patched_forward


def patch_model_exp6_v4(model, sink_size=3, local_attn_size=12, pc_config=None):
    """
    Apply Participative Compression v4 to a loaded CausalWanModel.
    """
    assert pc_config is not None, "pc_config is required"
    print(f"[EXP-6v4] Participative Compression: sink_size={sink_size}, local_attn_size={local_attn_size}")
    print(f"[EXP-6v4] PC config: capacity={pc_config.capacity}, window={pc_config.window}, "
          f"fusion={pc_config.fusion}, topc_max_reuse={pc_config.topc_max_reuse}")

    model.local_attn_size = local_attn_size
    freqs = model.freqs

    for i, block in enumerate(model.blocks):
        attn = block.self_attn
        attn.sink_size = sink_size
        attn.local_attn_size = local_attn_size
        attn.max_attention_size = local_attn_size * 1560
        attn.forward = _make_exp6_v4_forward(attn, freqs, pc_config)

    print(f"[EXP-6v4] Patched {len(model.blocks)} attention blocks")


def apply_exp6_v4(
    model,
    sink_size=3,
    local_attn_size=12,
    pc_capacity=1560 * 15,
    pc_window=1560 * 4,
    pc_fusion="sum",
    pc_topc_max_reuse=7,
):
    """High-level API: Apply EXP-6 v4 (Participative Compression)."""
    pc_config = PCConfig(
        capacity=pc_capacity,
        window=pc_window,
        fusion=pc_fusion,
        topc_max_reuse=pc_topc_max_reuse,
    )
    patch_model_exp6_v4(
        model,
        sink_size=sink_size,
        local_attn_size=local_attn_size,
        pc_config=pc_config,
    )
