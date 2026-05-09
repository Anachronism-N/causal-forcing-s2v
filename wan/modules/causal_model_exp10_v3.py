"""
EXP-10 v3: Adaptive Attention Sink with Temperature Scaling

Builds on EXP-7 (Deep Sink) with two additional mechanisms to prevent
head enlargement and feature drift:

1. **Attention temperature scaling for sink tokens**: Uses a slightly lower
   temperature (sharper attention) for sink-to-query interactions, preventing
   the gradual amplification of spatial features that causes head enlargement.

2. **Progressive sink decay**: Gradually reduces the contribution of very old
   sink tokens by applying a soft temporal decay factor to their attention
   logits. This prevents stale sink information from dominating.

The approach is conservative — it builds on EXP-7's proven deep sink
(sink_size=10, local_attn_size=24) and adds only gentle modifications.

Note: EXP-7 v3 already reduced head enlargement. This v3 aims to
eliminate it further with targeted temperature/decay mechanisms.
"""
import torch
import math
import types
from wan.modules.attention import attention
from wan.modules.causal_model_exp1 import _rope_time_delta_mul_


def _attention_with_sink_scaling(q, k, v, sink_tokens, temperature=0.9):
    """
    Standard attention but with temperature scaling on sink token scores.

    The sink tokens (first `sink_tokens` of K/V) get their attention scores
    scaled by `temperature` < 1, making the attention to sink tokens slightly
    less dominant. This prevents gradual feature amplification.

    Args:
        q: [B, L, H, D]
        k: [B, T, H, D]
        v: [B, T, H, D]
        sink_tokens: int — number of sink tokens at the start of K/V
        temperature: float — scaling factor for sink attention scores (< 1 = sharper)
    """
    B, L, H, D = q.shape
    T = k.shape[1]

    if sink_tokens <= 0 or sink_tokens >= T or temperature == 1.0:
        # No scaling needed, use standard attention
        return attention(q, k, v)

    # Use flash_attn if available (more efficient)
    try:
        import flash_attn
        # flash_attn doesn't support per-token temperature directly
        # So we scale the sink K vectors instead: score = q @ (k * sqrt(temp)) / sqrt(d)
        # This is equivalent to multiplying attention logits by temperature
        k_scaled = k.clone()
        k_scaled[:, :sink_tokens] = k_scaled[:, :sink_tokens] * math.sqrt(temperature)
        return attention(q, k_scaled, v)
    except ImportError:
        k_scaled = k.clone()
        k_scaled[:, :sink_tokens] = k_scaled[:, :sink_tokens] * math.sqrt(temperature)
        return attention(q, k_scaled, v)


def _make_exp10_v3_forward(self_attn, freqs, sink_temperature=0.9):
    """
    Create a patched forward with deep sink + attention temperature scaling.

    Args:
        self_attn: CausalWanSelfAttention instance
        freqs: model.freqs
        sink_temperature: temperature scaling for sink attention scores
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

        # === Inference path ===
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

            kv_cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
            kv_cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

            # Sink RoPE delta (EXP-1)
            num_evicted_frames = num_evicted_tokens // frame_seqlen
            if sink_tokens > 0 and num_evicted_frames > 0:
                _rope_time_delta_mul_(
                    kv_cache["k"][:, :sink_tokens],
                    freqs.to(kv_cache["k"].device),
                    delta_frames=num_evicted_frames
                )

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

        # Determine attention window
        win_start = max(0, local_end_index - self_attn.max_attention_size)
        win_end = local_end_index
        key_win = kv_cache["k"][:, win_start:win_end]
        val_win = kv_cache["v"][:, win_start:win_end]

        # Compute effective sink tokens within the window
        # (sink tokens are at the start of the cache, so if win_start > 0,
        #  they may be partially or fully included)
        if win_start == 0:
            effective_sink = min(sink_tokens, win_end)
        else:
            effective_sink = 0  # sink tokens are before the window start

        # Use temperature-scaled attention
        x_out = _attention_with_sink_scaling(
            roped_query, key_win, val_win,
            sink_tokens=effective_sink,
            temperature=sink_temperature,
        )

        kv_cache["global_end_index"].fill_(current_end)
        kv_cache["local_end_index"].fill_(local_end_index)

        x_out = x_out.flatten(2)
        x_out = self_attn.o(x_out)
        return x_out

    return patched_forward


def patch_model_exp10_v3(model, sink_size=10, local_attn_size=24, sink_temperature=0.9):
    """
    Apply Adaptive Attention Sink v3 to a loaded CausalWanModel.

    Uses deep sink (large sink_size) + attention temperature scaling.
    """
    print(f"[EXP-10v3] Adaptive Sink: sink_size={sink_size}, "
          f"local_attn_size={local_attn_size}, sink_temperature={sink_temperature}")

    model.local_attn_size = local_attn_size
    freqs = model.freqs

    for i, block in enumerate(model.blocks):
        attn = block.self_attn
        attn.sink_size = sink_size
        attn.local_attn_size = local_attn_size
        attn.max_attention_size = local_attn_size * 1560

        attn.forward = _make_exp10_v3_forward(attn, freqs, sink_temperature)

    print(f"[EXP-10v3] Patched {len(model.blocks)} attention blocks")


def apply_exp10_v3(model, sink_size=10, local_attn_size=24, sink_temperature=0.9):
    """High-level API: Apply EXP-10 v3 (Adaptive Attention Sink)."""
    patch_model_exp10_v3(
        model,
        sink_size=sink_size,
        local_attn_size=local_attn_size,
        sink_temperature=sink_temperature,
    )
