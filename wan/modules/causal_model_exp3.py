"""
EXP-3: EMA-Sink (Reward Forcing)

Training-free inference modification that uses Exponential Moving Average
to merge evicted KV tokens into sink tokens before cache rolling.

Instead of permanently losing evicted tokens, their information is
accumulated into the sink via momentum update:
    sink_new = alpha * sink_old + (1 - alpha) * evicted_tokens

This is purely an inference-time mechanism — it does NOT require any
training-time support. The "EMA" here refers to KV cache token merging,
which is completely different from model weight EMA used during training.

Reference: Reward Forcing (arxiv:2512.04678, CVPR 2026 Highlight)
           references/Reward-Forcing/wan/modules/causal_model.py:88-196
"""
import torch
import math
import types
from wan.modules.attention import attention


def _ema_merge_sink(kv_cache, sink_tokens, num_evicted_tokens, frame_seqlen, alpha=0.999):
    """
    EMA merge evicted tokens into sink tokens before rolling.

    For each of K and V:
    1. Extract the evicted tokens (about to be discarded)
    2. If evicted count == sink count: direct EMA merge
    3. If evicted count != sink count: average evicted tokens per-frame,
       then merge with corresponding sink frames

    Args:
        kv_cache: dict with "k" and "v" tensors [B, cache_size, H, D]
        sink_tokens: number of sink tokens (sink_size * frame_seqlen)
        num_evicted_tokens: number of tokens being evicted
        frame_seqlen: tokens per frame (1560)
        alpha: EMA momentum (default 0.999)
    """
    if sink_tokens == 0 or num_evicted_tokens == 0:
        return

    for key in ["k", "v"]:
        # Extract evicted tokens (they are right after sink, before rolling)
        evicted = kv_cache[key][:, sink_tokens:sink_tokens + num_evicted_tokens].clone()
        current_sink = kv_cache[key][:, :sink_tokens]

        if num_evicted_tokens == sink_tokens:
            # Perfect match: direct EMA merge
            updated = alpha * current_sink + (1 - alpha) * evicted
            kv_cache[key][:, :sink_tokens] = updated.to(current_sink.dtype)
        else:
            # Reshape evicted tokens into frames and average per frame
            num_evicted_frames = num_evicted_tokens // frame_seqlen
            num_sink_frames = sink_tokens // frame_seqlen

            if num_evicted_frames > 0:
                # Average evicted tokens per frame: [B, num_evicted_frames, frame_seqlen, H, D]
                B, _, H, D = evicted.shape
                evicted_per_frame = evicted[:, :num_evicted_frames * frame_seqlen].reshape(
                    B, num_evicted_frames, frame_seqlen, H, D
                )
                # Average across evicted frames to get a single "summary frame"
                evicted_avg = evicted_per_frame.mean(dim=1)  # [B, frame_seqlen, H, D]

                # Apply EMA to each sink frame with the averaged evicted summary
                for sf in range(num_sink_frames):
                    start = sf * frame_seqlen
                    end = (sf + 1) * frame_seqlen
                    kv_cache[key][:, start:end] = (
                        alpha * current_sink[:, start:end] +
                        (1 - alpha) * evicted_avg
                    ).to(current_sink.dtype)


def _make_exp3_forward(self_attn):
    """
    Create a patched forward method for CausalWanSelfAttention that adds
    EMA-Sink merging before cache eviction.
    """
    from wan.modules.causal_model import causal_rope_apply

    ema_alpha = self_attn._ema_alpha

    def patched_forward(
        x, seq_lens, grid_sizes, freqs,
        block_mask, kv_cache=None, current_start=0, cache_start=None
    ):
        b, s, n, d = *x.shape[:2], self_attn.num_heads, self_attn.head_dim
        if cache_start is None:
            cache_start = current_start

        if kv_cache is None:
            # Training path: delegate to original (no EMA during training)
            from wan.modules.model import rope_apply
            from torch.nn.attention.flex_attention import flex_attention as _flex_attention
            roped_query = rope_apply(
                self_attn.norm_q(self_attn.q(x)).view(b, s, n, d),
                grid_sizes, freqs
            ).type_as(x)
            roped_key = rope_apply(
                self_attn.norm_k(self_attn.k(x)).view(b, s, n, d),
                grid_sizes, freqs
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
        roped_query = causal_rope_apply(q, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)
        roped_key = causal_rope_apply(k, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)

        current_end = current_start + roped_query.shape[1]
        sink_tokens = self_attn.sink_size * frame_seqlen
        kv_cache_size = kv_cache["k"].shape[1]
        num_new_tokens = roped_query.shape[1]

        if self_attn.local_attn_size != -1 and \
           (current_end > kv_cache["global_end_index"].item()) and \
           (num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size):

            num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
            num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens

            # === EXP-3: EMA merge evicted tokens into sink BEFORE rolling ===
            _ema_merge_sink(
                kv_cache, sink_tokens, num_evicted_tokens,
                frame_seqlen, alpha=ema_alpha
            )

            # Standard rolling shift (after EMA merge)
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


def patch_model_exp3(model, sink_size=3, local_attn_size=12, alpha=0.999):
    """
    Apply EMA-Sink to a loaded CausalWanModel.

    Sets up sink tokens and local attention, then patches each attention block's
    forward to add EMA merging of evicted tokens into sink before cache rolling.

    Args:
        model: CausalWanModel instance (already loaded with weights)
        sink_size: number of frames to keep as sink (default 3)
        local_attn_size: local attention window in frames (default 12)
        alpha: EMA momentum (default 0.999, keeps 99.9% of current sink)
    """
    print(f"[EXP-3] EMA-Sink: sink_size={sink_size}, local_attn_size={local_attn_size}, alpha={alpha}")

    model.local_attn_size = local_attn_size

    for i, block in enumerate(model.blocks):
        attn = block.self_attn
        attn.sink_size = sink_size
        attn.local_attn_size = local_attn_size
        attn.max_attention_size = local_attn_size * 1560
        attn._ema_alpha = alpha

        patched_fwd = _make_exp3_forward(attn)
        attn.forward = patched_fwd

    print(f"[EXP-3] Patched {len(model.blocks)} attention blocks with EMA-Sink (alpha={alpha})")


def apply_exp3(model, sink_size=3, local_attn_size=12, alpha=0.999):
    """High-level API: Apply EXP-3 (EMA-Sink) to model."""
    patch_model_exp3(model, sink_size=sink_size, local_attn_size=local_attn_size, alpha=alpha)
