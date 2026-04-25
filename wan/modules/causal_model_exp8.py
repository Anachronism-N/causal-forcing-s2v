"""
EXP-8: Bidirectional Rolling Sink (Deep Forcing)

Training-free inference modification that periodically refreshes sink tokens
with a bidirectional rolling window over the original (pre-RoPE) key/value
history. This prevents the sink region from becoming stale as the generation
progresses.

On each cache eviction the sink region is overwritten with a window of 3
frames selected from the stored pre-RoPE originals. The window position
alternates between forward and reverse traversal across the original
sequence, and RoPE is re-applied at the current temporal position.

Reference: references/RollingSink/wan/modules/causal_model.py (lines 233-282)
"""
import torch
import math
import types
from wan.modules.attention import attention


def _make_exp8_forward(self_attn, freqs):
    """
    Create a patched forward for CausalWanSelfAttention that adds
    Bidirectional Rolling Sink refresh on every cache eviction.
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

        # Lazily initialise k_original / v_original buffers on first call
        if "k_original" not in kv_cache:
            kv_cache["k_original"] = torch.zeros_like(kv_cache["k"])
            kv_cache["v_original"] = torch.zeros_like(kv_cache["v"])

        eviction_happened = False

        if self_attn.local_attn_size != -1 and \
           (current_end > kv_cache["global_end_index"].item()) and \
           (num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size):

            eviction_happened = True
            num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
            num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens

            # Standard rolling shift
            kv_cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
            kv_cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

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

        # === EXP-8: Rolling Sink ===

        # Store pre-RoPE originals during initial fill (before capacity is hit)
        if current_end <= self_attn.max_attention_size:
            kv_cache["k_original"][:, local_start_index:local_end_index] = k
            kv_cache["v_original"][:, local_start_index:local_end_index] = v

        # Rolling sink replacement on eviction — refresh BEFORE attention
        # so the current block attends to the updated sink tokens.
        # Trigger when cache has grown past max_attention_size by at least 3 frames
        if eviction_happened and current_end - 3 * frame_seqlen >= self_attn.max_attention_size:
            current_start_frame_RS = current_start_frame - 3
            reverse_window_size = (self_attn.max_attention_size // frame_seqlen) - 3
            reverse = (current_start_frame_RS // reverse_window_size) % 2 == 1

            if reverse:
                right = reverse_window_size - current_start_frame_RS % reverse_window_size
                left = right - self_attn.sink_size
            else:
                left = current_start_frame_RS % reverse_window_size
                right = left + self_attn.sink_size

            # Clamp to valid range [0, reverse_window_size] to avoid
            # out-of-bounds when the zigzag window hits the boundary.
            if left < 0:
                left = 0
                right = self_attn.sink_size
            if right > reverse_window_size:
                right = reverse_window_size
                left = reverse_window_size - self_attn.sink_size

            re_k_cache = kv_cache["k_original"][:, left * frame_seqlen:right * frame_seqlen]
            re_v_cache = kv_cache["v_original"][:, left * frame_seqlen:right * frame_seqlen]

            if reverse:
                # Reverse frame order, but keep token order within each frame
                re_k_cache = re_k_cache.flip(dims=[1])
                re_v_cache = re_v_cache.flip(dims=[1])
                for re_block_idx in range(self_attn.sink_size):
                    blk_start = re_block_idx * frame_seqlen
                    blk_end = (re_block_idx + 1) * frame_seqlen
                    re_k_cache[:, blk_start:blk_end, :, :] = \
                        re_k_cache[:, blk_start:blk_end, :, :].flip(dims=[1])
                    re_v_cache[:, blk_start:blk_end, :, :] = \
                        re_v_cache[:, blk_start:blk_end, :, :].flip(dims=[1])

            # The sink region occupies the first sink_size*frame_seqlen
            # tokens of the cache. Overwrite it with the re-encoded window.
            insert_left = 0
            insert_right = self_attn.sink_size * frame_seqlen

            if self_attn.block_id == 0:
                if reverse:
                    print(f"Reversed sink: {right:2d} --- {left:2d}. \tcurrent idx: {current_start_frame}.")
                else:
                    print(f"Forward  sink: {left:2d} --- {right:2d}. \tcurrent idx: {current_start_frame}.")

            # Build grid_sizes with f=sink_size (3 frames) instead of the
            # block's num_frame_per_block so that causal_rope_apply sees the
            # correct sequence length for the re-encoded sink tokens.
            sink_grid = grid_sizes.clone()
            sink_grid[:, 0] = self_attn.sink_size  # override f dimension
            kv_cache["k"][:, insert_left:insert_right] = causal_rope_apply(
                re_k_cache, sink_grid, freqs_arg, start_frame=current_start_frame_RS).type_as(v)
            kv_cache["v"][:, insert_left:insert_right] = re_v_cache

        # === End Rolling Sink ===

        # Attention now sees the refreshed sink tokens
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


def patch_model_exp8(model, sink_size=3, local_attn_size=12):
    """
    Apply Bidirectional Rolling Sink to a loaded CausalWanModel.

    Args:
        model: CausalWanModel instance (already loaded with weights)
        sink_size: number of frames to keep as sink (default 3)
        local_attn_size: local attention window in frames (default 12)
    """
    print(f"[EXP-8] Bidirectional Rolling Sink: sink_size={sink_size}, local_attn_size={local_attn_size}")

    model.local_attn_size = local_attn_size

    freqs = model.freqs

    for i, block in enumerate(model.blocks):
        attn = block.self_attn
        attn.sink_size = sink_size
        attn.local_attn_size = local_attn_size
        attn.max_attention_size = local_attn_size * 1560
        attn.block_id = i

        patched_fwd = _make_exp8_forward(attn, freqs)
        attn.forward = patched_fwd

    print(f"[EXP-8] Patched {len(model.blocks)} attention blocks with Bidirectional Rolling Sink")


def apply_exp8(model, sink_size=3, local_attn_size=12):
    """High-level API: Apply EXP-8 (Bidirectional Rolling Sink) to model."""
    patch_model_exp8(model, sink_size=sink_size, local_attn_size=local_attn_size)
