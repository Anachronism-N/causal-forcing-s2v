"""
EXP-9: Block-Relativistic RoPE (Causal Forcing I2V)

Stores RAW (un-RoPE'd) keys in the KV cache, then re-applies block-relativistic
RoPE to the entire visible window on every forward pass. The first frame (sink)
is treated as an anchor and kept un-RoPE'd after the initial block.

Ported from the infinity-rope reference:
  references/infinity-rope/wan/modules/causal_model.py  (block_relativistic_rope + KV cache path)

Monkey-patching template follows EXP-1:
  wan/modules/causal_model_exp1.py
"""
import torch
import math
from wan.modules.attention import attention


def block_relativistic_rope(x, grid_sizes, freqs, start_frame=0):
    """
    Apply block-relativistic RoPE (no scene_cut support).

    Args:
        x: [B, L, H, D]
        grid_sizes: [B, 3] — (F, H, W) per sample
        freqs: [1024, C//2] complex
        start_frame: temporal offset for the frequency lookup
    Returns:
        Tensor same shape as x with RoPE applied
    """
    n, c = x.size(2), x.size(3) // 2

    # Ensure freqs is on the same device as x (model.freqs lives on CPU)
    freqs = freqs.to(x.device)

    # split freqs into temporal, height, width
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        x_i = torch.view_as_complex(
            x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2)
        )

        temporal_freqs = freqs[0][start_frame:start_frame + f]

        freqs_i = torch.cat([
            temporal_freqs.view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(seq_len, 1, -1)

        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        output.append(x_i)

    return torch.stack(output).type_as(x)


def _make_exp9_forward(self_attn, freqs):
    """
    Create a patched forward method for CausalWanSelfAttention that stores
    RAW keys in the KV cache and re-applies block-relativistic RoPE on
    every forward pass.
    """
    from wan.modules.model import rope_apply
    from torch.nn.attention.flex_attention import flex_attention as _flex_attention

    def patched_forward(
        x, seq_lens, grid_sizes, freqs_arg,
        block_mask, kv_cache=None, current_start=0, cache_start=None
    ):
        b, s, n, d = *x.shape[:2], self_attn.num_heads, self_attn.head_dim
        if cache_start is None:
            cache_start = current_start

        if kv_cache is None:
            # Training path — delegate to original flex_attention behavior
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
            padded_roped_query = torch.cat([
                roped_query,
                torch.zeros([b, padded_length, n, d], device=x.device, dtype=x.dtype)
            ], dim=1)
            padded_roped_key = torch.cat([
                roped_key,
                torch.zeros([b, padded_length, n, d], device=x.device, dtype=x.dtype)
            ], dim=1)
            padded_v = torch.cat([
                v,
                torch.zeros([b, padded_length, n, d], device=x.device, dtype=x.dtype)
            ], dim=1)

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
        num_new_tokens = q.shape[1]
        num_new_frames = num_new_tokens // frame_seqlen
        current_end = current_start + num_new_tokens
        current_start_frame = current_start // frame_seqlen
        sink_tokens = self_attn.sink_size * frame_seqlen
        max_attention_frames = self_attn.max_attention_size // frame_seqlen
        kv_cache_size = max_attention_frames * frame_seqlen

        # ------- AFTER EVICTION ------- #
        if (self_attn.local_attn_size != -1
                and (current_end > kv_cache["global_end_index"].item())
                and (num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size)):

            num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
            num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens

            # Rolling shift
            kv_cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
            kv_cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

            # Store RAW k (not roped)
            local_end_index = kv_cache["local_end_index"].item() + current_end - \
                kv_cache["global_end_index"].item() - num_evicted_tokens
            local_start_index = local_end_index - num_new_tokens
            kv_cache["k"][:, local_start_index:local_end_index] = k
            kv_cache["v"][:, local_start_index:local_end_index] = v

            # Read full visible window of raw keys
            k_for_rope = kv_cache["k"][:, max(0, local_end_index - self_attn.max_attention_size):local_end_index]

            # Build full grid for the visible window
            grid_sizes_full = grid_sizes.clone()
            grid_sizes_full[0][0] = max_attention_frames

            # Relativistic positions
            relative_start_frame = max_attention_frames - num_new_frames
            roped_query = block_relativistic_rope(
                q, grid_sizes, freqs, start_frame=relative_start_frame
            ).type_as(v)
            roped_key = block_relativistic_rope(
                k_for_rope, grid_sizes_full, freqs, start_frame=0
            ).type_as(v)

            # First frame anchor: keep un-RoPE'd
            roped_key[:, :frame_seqlen] = k_for_rope[:, :frame_seqlen]

        # ------- BEFORE EVICTION ------- #
        else:
            local_end_index = kv_cache["local_end_index"].item() + current_end - kv_cache["global_end_index"].item()
            local_start_index = local_end_index - num_new_tokens

            # Store RAW k
            kv_cache["k"][:, local_start_index:local_end_index] = k
            kv_cache["v"][:, local_start_index:local_end_index] = v

            # Read visible window of raw keys
            k_for_rope = kv_cache["k"][:, max(0, local_end_index - self_attn.max_attention_size):local_end_index]

            # Build grid for visible window
            grid_sizes_full = grid_sizes.clone()
            grid_sizes_full[0][0] = min(local_end_index // frame_seqlen, max_attention_frames)

            # Relativistic positions
            relative_start_frame = current_start_frame if current_start_frame < max_attention_frames else max_attention_frames - num_new_frames
            roped_query = block_relativistic_rope(
                q, grid_sizes, freqs, start_frame=relative_start_frame
            ).type_as(v)
            roped_key = block_relativistic_rope(
                k_for_rope, grid_sizes_full, freqs, start_frame=0
            ).type_as(v)

            # First frame handling
            if local_start_index == 0:
                # First block: store roped first frame back into cache
                kv_cache["k"][:, :frame_seqlen] = roped_key[:, :frame_seqlen]
            else:
                # After first block: keep first frame un-RoPE'd (anchor)
                roped_key[:, :frame_seqlen] = k_for_rope[:, :frame_seqlen]

        # Attention
        x_out = attention(
            roped_query,
            roped_key,
            kv_cache["v"][:, max(0, local_end_index - self_attn.max_attention_size):local_end_index]
        )

        kv_cache["global_end_index"].fill_(current_end)
        kv_cache["local_end_index"].fill_(local_end_index)

        x_out = x_out.flatten(2)
        x_out = self_attn.o(x_out)
        return x_out

    return patched_forward


def patch_model_exp9(model, sink_size=3, local_attn_size=12):
    """
    Apply Block-Relativistic RoPE to a loaded CausalWanModel.

    Iterates over model.blocks, sets sink/local-attention attributes,
    and replaces each self-attention forward with the EXP-9 patched version.

    Args:
        model: CausalWanModel instance (already loaded with weights)
        sink_size: number of frames to keep as sink (default 3)
        local_attn_size: local attention window in frames (default 12)
    """
    print(f"[EXP-9] Block-Relativistic RoPE: sink_size={sink_size}, local_attn_size={local_attn_size}")

    model.local_attn_size = local_attn_size

    freqs = model.freqs

    for i, block in enumerate(model.blocks):
        attn = block.self_attn
        attn.sink_size = sink_size
        attn.local_attn_size = local_attn_size
        attn.max_attention_size = local_attn_size * 1560

        patched_fwd = _make_exp9_forward(attn, freqs)
        attn.forward = patched_fwd

    print(f"[EXP-9] Patched {len(model.blocks)} attention blocks with Block-Relativistic RoPE")


def apply_exp9(model, sink_size=3, local_attn_size=12):
    """High-level API: Apply EXP-9 (Block-Relativistic RoPE) to model."""
    patch_model_exp9(model, sink_size=sink_size, local_attn_size=local_attn_size)
