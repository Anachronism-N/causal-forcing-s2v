"""
EXP-1: Sink RoPE Re-alignment (Deep Forcing)

Training-free inference modification that compensates for temporal RoPE
position mismatch of sink tokens after KV cache eviction.

When tokens are evicted from the rolling window, sink tokens retain their
original RoPE positions which become stale. This module rotates the temporal
component of sink keys by a delta to keep them aligned with the current time.

Reference: Deep Forcing (arxiv:2512.05081), _rope_time_delta_mul_()
"""
import torch
import math
import types
from wan.modules.attention import attention


def _rope_time_delta_mul_(k_chunk, freqs, delta_frames):
    """
    In-place temporal RoPE delta rotation for sink/cached key tokens.

    Rotates only the temporal channels of the key by exp(i * omega * delta_frames),
    effectively shifting the perceived temporal position of the sink tokens.

    Adapted from Deep Forcing: references/DeepForcing/wan/modules/causal_model.py:26-58

    Args:
        k_chunk: [B, L_sink, H, D] — view of the sink portion of K (RoPE already applied)
        freqs: [1024, C//2] complex — the model's RoPE frequencies (self.freqs)
        delta_frames: how many frames to shift forward (positive = newer position)
    """
    if delta_frames == 0:
        return

    B, L, H, D = k_chunk.shape
    assert D % 2 == 0
    c = D // 2
    t_c = c - 2 * (c // 3)   # temporal channel complex dim
    h_c = c // 3
    w_c = c // 3

    # Extract temporal frequencies
    freqs_t, _, _ = freqs.split([t_c, h_c, w_c], dim=1)  # [1024, t_c], complex

    # Compute rotation factor for the delta
    shift = abs(int(delta_frames))
    max_pos = freqs_t.shape[0] - 1
    if shift > max_pos:
        shift = max_pos
    mult = freqs_t[shift] if delta_frames >= 0 else torch.conj(freqs_t[shift])
    mult = mult.view(1, 1, 1, t_c)  # [1, 1, 1, t_c]

    # Convert temporal channels to complex, apply rotation, write back
    time_ri = k_chunk[..., :2 * t_c]  # [B, L, H, 2*t_c]
    time_cx = torch.view_as_complex(
        time_ri.to(torch.float64).reshape(-1, t_c, 2)
    )  # [B*L*H, t_c]
    time_cx = time_cx * mult.to(time_cx.dtype).reshape(1, t_c)
    time_ri_new = torch.view_as_real(time_cx).reshape(B, L, H, t_c, 2).flatten(-2)
    time_ri.copy_(time_ri_new.to(time_ri.dtype))


def _make_exp1_forward(self_attn, freqs):
    """
    Create a patched forward method for CausalWanSelfAttention that adds
    Sink RoPE re-alignment after cache eviction.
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
            # (This shouldn't happen during inference, but handle gracefully)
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

        if self_attn.local_attn_size != -1 and \
           (current_end > kv_cache["global_end_index"].item()) and \
           (num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size):

            num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
            num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens

            # Standard rolling shift
            kv_cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
            kv_cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

            # === EXP-1: Sink RoPE Re-alignment ===
            # After eviction, sink keys need temporal RoPE compensation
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


def patch_model_exp1(model, sink_size=3, local_attn_size=12):
    """
    Apply Sink RoPE Re-alignment to a loaded CausalWanModel.

    Sets up sink tokens and local attention, then patches each attention block's
    forward to add temporal RoPE delta compensation after cache eviction.

    Args:
        model: CausalWanModel instance (already loaded with weights)
        sink_size: number of frames to keep as sink (default 3)
        local_attn_size: local attention window in frames (default 12)
    """
    print(f"[EXP-1] Sink RoPE Re-alignment: sink_size={sink_size}, local_attn_size={local_attn_size}")

    # Update model-level config
    model.local_attn_size = local_attn_size

    freqs = model.freqs

    for i, block in enumerate(model.blocks):
        attn = block.self_attn
        attn.sink_size = sink_size
        attn.local_attn_size = local_attn_size
        attn.max_attention_size = local_attn_size * 1560

        # Replace forward with patched version
        patched_fwd = _make_exp1_forward(attn, freqs)
        attn.forward = patched_fwd

    print(f"[EXP-1] Patched {len(model.blocks)} attention blocks with Sink RoPE Re-alignment")


def apply_exp1(model, sink_size=3, local_attn_size=12):
    """High-level API: Apply EXP-1 (Sink RoPE Re-alignment) to model."""
    patch_model_exp1(model, sink_size=sink_size, local_attn_size=local_attn_size)
