"""
EXP-8 v4: Rolling Value Sink with Correct Key RoPE

Rethinks the bidirectional rolling sink approach to avoid the fundamental issue
of EXP-8 v1-v3: re-encoding historical keys at current temporal positions
causes distribution mismatch (hallucination + jump artifacts).

Key insight: The model's attention pattern depends on Q-K similarity (via RoPE),
but the actual information is in V. So we can:
  1. Keep sink KEYS correctly positioned via EXP-1 delta rotation (no re-encoding)
  2. Replace sink VALUES with content from a rolling window of originals
  3. This provides fresh semantic content without disturbing the attention pattern

The rolling value refresh uses the same bidirectional zigzag traversal as v1,
but only replaces V (not K), and uses EXP-1 Sink RoPE delta for K alignment.

This is simpler, more principled, and avoids the distribution mismatch.
"""
import torch
import math
import types
from wan.modules.attention import attention
from wan.modules.causal_model_exp1 import _rope_time_delta_mul_


def _make_exp8_v4_forward(self_attn, freqs):
    """
    Create a patched forward with rolling value sink + correct key RoPE.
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

        # === Inference path with KV cache ===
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

        # Lazily initialize value-original buffer for rolling refresh
        if "v_original" not in kv_cache:
            kv_cache["v_original"] = torch.zeros_like(kv_cache["v"])
        if "v_original_len" not in kv_cache:
            kv_cache["v_original_len"] = 0

        eviction_happened = False

        if self_attn.local_attn_size != -1 and \
           (current_end > kv_cache["global_end_index"].item()) and \
           (num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size):

            eviction_happened = True
            num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
            num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens

            # Standard FIFO rolling shift
            kv_cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
            kv_cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

            # EXP-1: Sink RoPE delta compensation on KEYS only
            num_evicted_frames = num_evicted_tokens // frame_seqlen
            if sink_tokens > 0 and num_evicted_frames > 0:
                _rope_time_delta_mul_(
                    kv_cache["k"][:, :sink_tokens],
                    freqs.to(kv_cache["k"].device),
                    delta_frames=num_evicted_frames
                )

            # Insert new tokens
            local_end_index = kv_cache["local_end_index"].item() + current_end - \
                kv_cache["global_end_index"].item() - num_evicted_tokens
            local_start_index = local_end_index - num_new_tokens
            kv_cache["k"][:, local_start_index:local_end_index] = roped_key
            kv_cache["v"][:, local_start_index:local_end_index] = v
        else:
            local_end_index = kv_cache["local_end_index"].item() + current_end - kv_cache["global_end_index"].item()
            local_start_index = local_end_index - num_new_tokens
            kv_cache["k"][:, local_start_index:local_end_index] = roped_key
            kv_cache["v"][:, local_start_index:local_end_index] = v

        # Store original values during initial fill (before capacity is hit)
        orig_capacity = kv_cache["v_original"].shape[1]
        if current_end <= self_attn.max_attention_size:
            store_len = min(num_new_tokens, orig_capacity - local_start_index)
            if store_len > 0:
                kv_cache["v_original"][:, local_start_index:local_start_index + store_len] = \
                    v[:, :store_len]
                kv_cache["v_original_len"] = max(
                    kv_cache["v_original_len"],
                    local_start_index + store_len
                )

        # === Rolling Value Refresh ===
        # After the cache is full and evictions are happening, periodically
        # refresh the sink VALUES with content from the stored originals.
        # Keys are kept with correct RoPE via delta rotation (above).
        stored_len = kv_cache["v_original_len"]
        if eviction_happened and stored_len > sink_tokens and sink_tokens > 0:
            # Compute which window of original values to use
            # Use bidirectional zigzag traversal
            total_original_frames = stored_len // frame_seqlen
            available_frames = total_original_frames - self_attn.sink_size
            if available_frames > 0:
                # Zigzag position based on current frame
                cycle_len = available_frames
                step = current_start_frame % (2 * cycle_len) if cycle_len > 0 else 0
                if step >= cycle_len:
                    # Reverse phase
                    offset = 2 * cycle_len - step - 1
                else:
                    # Forward phase
                    offset = step

                # Clamp to valid range
                offset = max(0, min(offset, available_frames - self_attn.sink_size))
                src_start = offset * frame_seqlen
                src_end = src_start + sink_tokens

                if src_end <= stored_len:
                    # Replace only the VALUES in sink region
                    kv_cache["v"][:, :sink_tokens] = \
                        kv_cache["v_original"][:, src_start:src_end]

                    if self_attn.block_id == 0:
                        direction = "reverse" if step >= cycle_len else "forward"
                        print(f"[EXP-8v4] Value refresh: frames {offset}-{offset + self_attn.sink_size} "
                              f"({direction}), current: {current_start_frame}")

        # Attention
        x_out = attention(
            roped_query,
            kv_cache["k"][:, max(0, local_end_index - self_attn.max_attention_size):local_end_index],
            kv_cache["v"][:, max(0, local_end_index - self_attn.max_attention_size):local_end_index]
        )

        kv_cache["global_end_index"].fill_(current_end)
        kv_cache["local_end_index"].fill_(local_end_index)

        x_out = x_out.flatten(2)
        x_out = self_attn.o(x_out)
        return x_out

    return patched_forward


def patch_model_exp8_v4(model, sink_size=3, local_attn_size=12):
    """
    Apply Rolling Value Sink v4 to a loaded CausalWanModel.
    """
    print(f"[EXP-8v4] Rolling Value Sink: sink_size={sink_size}, local_attn_size={local_attn_size}")
    model.local_attn_size = local_attn_size
    freqs = model.freqs

    for i, block in enumerate(model.blocks):
        attn = block.self_attn
        attn.sink_size = sink_size
        attn.local_attn_size = local_attn_size
        attn.max_attention_size = local_attn_size * 1560
        attn.block_id = i
        attn.forward = _make_exp8_v4_forward(attn, freqs)

    print(f"[EXP-8v4] Patched {len(model.blocks)} attention blocks")


def apply_exp8_v4(model, sink_size=3, local_attn_size=12):
    """High-level API: Apply EXP-8 v4 (Rolling Value Sink)."""
    patch_model_exp8_v4(model, sink_size=sink_size, local_attn_size=local_attn_size)
