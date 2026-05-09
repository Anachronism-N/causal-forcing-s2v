"""
EXP-9 v3: Block-Relativistic RoPE

Training-free inference modification that prevents temporal RoPE from going
out-of-distribution by using RELATIVE positions (distance from the current
block's last frame) instead of ABSOLUTE frame indices.

Key insight: The model was trained with at most ~21 latent frames, so temporal
positions [0..20] are in-distribution. For 60s video (240 latent frames), the
absolute position 240 is wildly OOD. By re-encoding the visible window with
distance-based positions, we keep ALL temporal RoPE values in-distribution.

Position scheme:
  For a visible window of F_win frames ending at the current block's last frame:
    position(frame_i) = min(F_win - 1 - i_in_window, max_training_pos)
  where i_in_window is the frame's index within the window (0 = oldest).

  This means:
    - The most recent frame (last in current block) gets position 0
    - Older frames get increasing positions: 1, 2, 3, ...
    - Very old frames at the edge of the window get capped at max_training_pos

  REVERSED from absolute: position INCREASES with distance from present,
  but this is fine because RoPE is symmetric — what matters is that Q-K
  position DIFFERENCES are consistent and in-distribution.

Implementation:
  - Stores pre-RoPE keys in cache (like EXP-4b)
  - On each attention step, re-encodes the ENTIRE visible window with
    relative positions
  - Uses Sink RoPE delta (EXP-1) as fallback for the sink region

Fixes over v1: No double-roping (stores pre-RoPE keys)
Fixes over v2: Proper handling of first block (no overcorrection)

Reference: Inspired by StreamingLLM position reset + VRPR relative mapping
"""
import torch
import math
import types
from wan.modules.attention import attention


def _rope_apply_per_token_relative(x_pre, frame_positions, freqs, grid_h, grid_w):
    """
    Apply RoPE to pre-RoPE tokens with per-token temporal positions.

    Args:
        x_pre: [B, L, H, D] pre-RoPE keys or queries
        frame_positions: [L] per-token RELATIVE temporal positions
        freqs: [1024, D//2] complex frequencies
        grid_h, grid_w: spatial grid dimensions

    Returns:
        [B, L, H, D] with RoPE applied
    """
    B, L, H, D = x_pre.shape
    c = D // 2
    freqs_split = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    frame_seqlen = grid_h * grid_w

    max_pos = freqs_split[0].shape[0] - 1
    f_pos = frame_positions.clamp(min=0, max=max_pos).to(freqs.device)

    # Pre-compute spatial frequencies
    h_idx = torch.arange(grid_h, device=freqs.device)
    w_idx = torch.arange(grid_w, device=freqs.device)
    spatial_freqs = torch.cat([
        freqs_split[1][h_idx].unsqueeze(1).expand(grid_h, grid_w, -1),
        freqs_split[2][w_idx].unsqueeze(0).expand(grid_h, grid_w, -1),
    ], dim=-1).reshape(frame_seqlen, -1)  # [frame_seqlen, h_c + w_c]

    # Build per-token frequencies
    temporal_freqs = freqs_split[0][f_pos]  # [L, t_c]
    spatial_pos = torch.arange(L, device=freqs.device) % frame_seqlen
    spatial_freq = spatial_freqs[spatial_pos]  # [L, h_c + w_c]

    all_freqs = torch.cat([temporal_freqs, spatial_freq], dim=-1)  # [L, c]
    all_freqs = all_freqs.unsqueeze(1)  # [L, 1, c]

    output = []
    for b in range(B):
        x_cx = torch.view_as_complex(
            x_pre[b].to(torch.float64).reshape(L, H, -1, 2)
        )  # [L, H, c]
        x_cx = x_cx * all_freqs.to(x_cx.dtype)
        x_real = torch.view_as_real(x_cx).flatten(2)  # [L, H, D]
        output.append(x_real)

    return torch.stack(output).type_as(x_pre)


def _make_exp9_v3_forward(self_attn, freqs, max_training_frames=20):
    """
    Create a patched forward that uses block-relativistic temporal positions.

    Stores pre-RoPE keys/queries, and at each attention step, re-encodes
    the entire visible window with distance-based relative positions.

    Args:
        self_attn: CausalWanSelfAttention instance
        freqs: model.freqs (global RoPE frequencies)
        max_training_frames: max temporal position seen during training (default 20)
    """
    def patched_forward(
        x, seq_lens, grid_sizes, freqs_arg,
        block_mask, kv_cache=None, current_start=0, cache_start=None
    ):
        b, s, n, d = *x.shape[:2], self_attn.num_heads, self_attn.head_dim
        if cache_start is None:
            cache_start = current_start

        if kv_cache is None:
            # Training path: delegate to original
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
        num_frames_block = grid_sizes[0][0].item()
        grid_h = grid_sizes[0][1].item()
        grid_w = grid_sizes[0][2].item()

        current_end = current_start + q.shape[1]
        sink_tokens = self_attn.sink_size * frame_seqlen
        kv_cache_size = kv_cache["k"].shape[1]
        num_new_tokens = q.shape[1]

        # Lazy init pre-RoPE buffer and frame index tracker
        if "k_pre_rope" not in kv_cache:
            kv_cache["k_pre_rope"] = torch.zeros_like(kv_cache["k"])
        if "cache_frame_indices" not in kv_cache:
            kv_cache["cache_frame_indices"] = torch.zeros(
                kv_cache_size, dtype=torch.long, device=kv_cache["k"].device
            )

        # --- Cache eviction (standard FIFO) ---
        if self_attn.local_attn_size != -1 and \
           (current_end > kv_cache["global_end_index"].item()) and \
           (num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size):

            num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
            num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens

            for buf_name in ["k", "v", "k_pre_rope"]:
                buf = kv_cache[buf_name]
                buf[:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    buf[:, sink_tokens + num_evicted_tokens:
                        sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

            kv_cache["cache_frame_indices"][sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["cache_frame_indices"][
                    sink_tokens + num_evicted_tokens:
                    sink_tokens + num_evicted_tokens + num_rolled_tokens
                ].clone()

            local_end_index = kv_cache["local_end_index"].item() + current_end - \
                kv_cache["global_end_index"].item() - num_evicted_tokens
            local_start_index = local_end_index - num_new_tokens
        else:
            local_end_index = kv_cache["local_end_index"].item() + current_end - \
                kv_cache["global_end_index"].item()
            local_start_index = local_end_index - num_new_tokens

        # Store pre-RoPE k, v, and track frame indices
        kv_cache["k_pre_rope"][:, local_start_index:local_end_index] = k
        kv_cache["k"][:, local_start_index:local_end_index] = k  # placeholder
        kv_cache["v"][:, local_start_index:local_end_index] = v

        for fi in range(num_frames_block):
            ts = local_start_index + fi * frame_seqlen
            te = ts + frame_seqlen
            kv_cache["cache_frame_indices"][ts:te] = current_start_frame + fi

        # --- Compute relative positions and re-encode window ---
        win_start = max(0, local_end_index - self_attn.max_attention_size)
        win_end = local_end_index
        win_len = win_end - win_start

        if win_len > 0:
            win_k_pre = kv_cache["k_pre_rope"][:, win_start:win_end]
            win_v = kv_cache["v"][:, win_start:win_end]
            win_frame_indices = kv_cache["cache_frame_indices"][win_start:win_end]

            # Current block's last frame (the "present")
            last_frame = current_start_frame + num_frames_block - 1

            # Compute RELATIVE temporal positions:
            # distance = last_frame - frame_index (0 for present, increasing for past)
            # Cap at max_training_frames to stay in-distribution
            relative_positions = (last_frame - win_frame_indices).clamp(
                min=0, max=max_training_frames
            ).to(q.device)

            # Re-encode window keys with relative positions
            win_k_roped = _rope_apply_per_token_relative(
                win_k_pre, relative_positions, freqs_arg, grid_h, grid_w
            ).type_as(v)

            # Compute Q positions: current block frames are at distances
            # [num_frames_block-1, num_frames_block-2, ..., 1, 0]
            q_frame_distances = torch.arange(
                num_frames_block - 1, -1, -1, device=q.device
            )
            # Expand to per-token
            q_positions = q_frame_distances.repeat_interleave(frame_seqlen)
            # No capping needed — current block distances are small (0..3)

            roped_query = _rope_apply_per_token_relative(
                q, q_positions, freqs_arg, grid_h, grid_w
            ).type_as(v)

            # Attention
            x_out = attention(roped_query, win_k_roped, win_v)
        else:
            from wan.modules.causal_model import causal_rope_apply
            roped_query = causal_rope_apply(q, grid_sizes, freqs_arg, start_frame=current_start_frame).type_as(v)
            x_out = attention(roped_query, kv_cache["k"][:, :0], kv_cache["v"][:, :0])

        kv_cache["global_end_index"].fill_(current_end)
        kv_cache["local_end_index"].fill_(local_end_index)

        x_out = x_out.flatten(2)
        x_out = self_attn.o(x_out)
        return x_out

    return patched_forward


def patch_model_exp9_v3(model, max_training_frames=20):
    """
    Apply Block-Relativistic RoPE v3 to a loaded CausalWanModel.

    Args:
        model: CausalWanModel instance
        max_training_frames: max temporal position in training (default 20)
    """
    print(f"[EXP-9v3] Block-Relativistic RoPE: max_training_frames={max_training_frames}")
    freqs = model.freqs

    for i, block in enumerate(model.blocks):
        attn = block.self_attn
        attn.forward = _make_exp9_v3_forward(attn, freqs, max_training_frames)

    print(f"[EXP-9v3] Patched {len(model.blocks)} attention blocks")


def apply_exp9_v3(model, max_training_frames=20):
    """High-level API: Apply EXP-9 v3 (Block-Relativistic RoPE)."""
    patch_model_exp9_v3(model, max_training_frames=max_training_frames)
