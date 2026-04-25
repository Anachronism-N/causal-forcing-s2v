"""
EXP-4b: Full VRPR — Multi-Granularity Position Re-encoding with KV Cache Re-encoding

Unlike EXP-4 (Approach A) which only applies VRPR to new tokens, this approach
stores pre-RoPE keys in the KV cache and re-encodes the ENTIRE visible window
with VRPR-quantized positions at each attention step.

This is faithful to the original FreeLOC paper where ALL Q/K in the attention
window receive consistent quantized positions, eliminating the Q-K position
mismatch that causes frame repetition in Approach A.

Trade-off: Higher compute cost per attention step (re-encode window_size keys).

Reference: FreeLOC (CVPR 2026)
"""
import torch
import math
import types
from wan.modules.attention import attention
from wan.modules.causal_model_exp4 import compute_vrpr_positions, causal_rope_apply_vrpr
from wan.modules.causal_model_exp1 import _rope_time_delta_mul_


def _make_exp4b_forward(self_attn, freqs, vrpr_config):
    """
    Create a patched forward that stores pre-RoPE K/V and re-encodes the
    entire visible window with VRPR positions at each attention step.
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
            # Training path: use original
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

        # === Inference path with KV cache + full VRPR re-encoding ===
        q = self_attn.norm_q(self_attn.q(x)).view(b, s, n, d)
        k = self_attn.norm_k(self_attn.k(x)).view(b, s, n, d)
        v = self_attn.v(x).view(b, s, n, d)

        frame_seqlen = math.prod(grid_sizes[0][1:]).item()
        current_start_frame = current_start // frame_seqlen
        num_frames_block = grid_sizes[0][0].item()

        # Compute VRPR positions for the query (current block only)
        q_position_idx = compute_vrpr_positions(
            num_frames=num_frames_block,
            start_frame=current_start_frame,
            **vrpr_config,
        ).to(q.device)
        roped_query = causal_rope_apply_vrpr(
            q, grid_sizes, freqs_arg, q_position_idx
        ).type_as(v)

        # Store PRE-RoPE K/V in cache (not roped)
        # We'll apply VRPR RoPE to the full window at attention time
        current_end = current_start + q.shape[1]
        sink_tokens = self_attn.sink_size * frame_seqlen
        kv_cache_size = kv_cache["k"].shape[1]
        num_new_tokens = q.shape[1]

        # Lazily initialize pre-RoPE buffer
        if "k_pre_rope" not in kv_cache:
            kv_cache["k_pre_rope"] = torch.zeros_like(kv_cache["k"])

        # Track absolute frame start for each cache position
        if "cache_frame_start" not in kv_cache:
            # Stores the absolute start frame for the content at each cache position
            kv_cache["cache_frame_start"] = torch.zeros(
                kv_cache_size, dtype=torch.long, device=kv_cache["k"].device
            )

        if self_attn.local_attn_size != -1 and \
           (current_end > kv_cache["global_end_index"].item()) and \
           (num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size):

            num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
            num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens

            # Rolling shift for K, V, k_pre_rope, and frame tracking
            kv_cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
            kv_cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
            kv_cache["k_pre_rope"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["k_pre_rope"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
            kv_cache["cache_frame_start"][sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["cache_frame_start"][sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

            local_end_index = kv_cache["local_end_index"].item() + current_end - \
                kv_cache["global_end_index"].item() - num_evicted_tokens
            local_start_index = local_end_index - num_new_tokens

            # Store pre-RoPE k and v (v doesn't need RoPE)
            kv_cache["k_pre_rope"][:, local_start_index:local_end_index] = k
            kv_cache["k"][:, local_start_index:local_end_index] = k  # placeholder, will be overwritten
            kv_cache["v"][:, local_start_index:local_end_index] = v

            # Track frame positions
            for fi in range(num_frames_block):
                frame_token_start = local_start_index + fi * frame_seqlen
                frame_token_end = frame_token_start + frame_seqlen
                kv_cache["cache_frame_start"][frame_token_start:frame_token_end] = current_start_frame + fi
        else:
            local_end_index = kv_cache["local_end_index"].item() + current_end - kv_cache["global_end_index"].item()
            local_start_index = local_end_index - num_new_tokens

            kv_cache["k_pre_rope"][:, local_start_index:local_end_index] = k
            kv_cache["k"][:, local_start_index:local_end_index] = k
            kv_cache["v"][:, local_start_index:local_end_index] = v

            for fi in range(num_frames_block):
                frame_token_start = local_start_index + fi * frame_seqlen
                frame_token_end = frame_token_start + frame_seqlen
                kv_cache["cache_frame_start"][frame_token_start:frame_token_end] = current_start_frame + fi

        # === Full VRPR re-encoding of the visible window ===
        # Determine visible window
        win_start = max(0, local_end_index - self_attn.max_attention_size)
        win_end = local_end_index
        win_len = win_end - win_start

        if win_len > 0:
            # Get pre-RoPE keys for the visible window
            win_k_pre = kv_cache["k_pre_rope"][:, win_start:win_end]  # [B, win_len, H, D]
            win_v = kv_cache["v"][:, win_start:win_end]

            # Determine frame indices for each token in the window
            win_frame_indices = kv_cache["cache_frame_start"][win_start:win_end]

            # Compute total number of frames in the window
            unique_frames = torch.unique(win_frame_indices)
            num_win_frames = len(unique_frames)
            first_win_frame = unique_frames[0].item() if num_win_frames > 0 else 0

            # Compute VRPR positions for the ENTIRE window
            # Reference point is the last frame of current block (most recent)
            last_frame = current_start_frame + num_frames_block - 1
            all_win_positions = compute_vrpr_positions(
                num_frames=num_win_frames,
                start_frame=first_win_frame,
                **vrpr_config,
            ).to(q.device)

            # Build per-token frequency tensor using VRPR positions
            h = grid_sizes[0][1].item()
            w = grid_sizes[0][2].item()
            c = d // 2
            freqs_split = freqs_arg.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

            # Map unique frame → VRPR position
            frame_to_vrpr = {}
            for idx_f, uf in enumerate(unique_frames.tolist()):
                frame_to_vrpr[uf] = all_win_positions[idx_f].item()

            # Build per-token VRPR positions
            vrpr_pos_per_token = torch.zeros(win_len, dtype=torch.long, device=q.device)
            for t in range(win_len):
                frame_idx = win_frame_indices[t].item()
                vrpr_pos_per_token[t] = frame_to_vrpr.get(frame_idx, frame_idx)

            # Build per-token frequency: temporal uses VRPR position, spatial uses original
            # Compute spatial positions within each frame
            spatial_pos = torch.arange(frame_seqlen, device=q.device)
            h_pos = spatial_pos // w  # [frame_seqlen]
            w_pos = spatial_pos % w   # [frame_seqlen]

            # For each token, build the full RoPE frequency
            freqs_per_token = []
            for t in range(win_len):
                vp = vrpr_pos_per_token[t].item()
                sp = t % frame_seqlen
                freq_t = freqs_split[0][vp]                    # [t_c]
                freq_h = freqs_split[1][h_pos[sp].item()]       # [h_c]
                freq_w = freqs_split[2][w_pos[sp].item()]       # [w_c]
                freqs_per_token.append(torch.cat([freq_t, freq_h, freq_w]))

            freqs_tensor = torch.stack(freqs_per_token).unsqueeze(1)  # [win_len, 1, c]

            # Apply RoPE to window keys
            k_cx = torch.view_as_complex(
                win_k_pre[0].to(torch.float64).reshape(win_len, n, -1, 2)
            )  # [win_len, H, c]
            k_cx = k_cx * freqs_tensor.to(k_cx.dtype)
            win_k_roped = torch.view_as_real(k_cx).flatten(2)  # [win_len, H, D]
            win_k_roped = win_k_roped.unsqueeze(0).type_as(v)  # [1, win_len, H, D]

            # Attention with re-encoded keys
            x_out = attention(roped_query, win_k_roped, win_v)
        else:
            x_out = attention(roped_query, kv_cache["k"][:, :0], kv_cache["v"][:, :0])

        kv_cache["global_end_index"].fill_(current_end)
        kv_cache["local_end_index"].fill_(local_end_index)

        x_out = x_out.flatten(2)
        x_out = self_attn.o(x_out)
        return x_out

    return patched_forward


def patch_model_exp4b(model, vrpr_config=None, sensitive_layers=None):
    """
    Apply full VRPR re-encoding (Approach B) to a loaded CausalWanModel.

    Args:
        model: CausalWanModel instance
        vrpr_config: VRPR parameters
        sensitive_layers: list of layer indices to patch (None = all)
    """
    if vrpr_config is None:
        vrpr_config = {
            'window_size_1': 12,
            'window_size_2': 20,
            'group_size_1': 2,
            'group_size_2': 8,
            'clip_max': 20,
        }

    freqs = model.freqs
    num_patched = 0

    for block_idx, block in enumerate(model.blocks):
        if sensitive_layers is not None and block_idx not in sensitive_layers:
            continue

        attn = block.self_attn
        attn.forward = _make_exp4b_forward(attn, freqs, vrpr_config)
        num_patched += 1

    total = len(model.blocks)
    if sensitive_layers is not None:
        print(f"[EXP-4b] Full VRPR: patched {num_patched}/{total} layers (layer-adaptive)")
    else:
        print(f"[EXP-4b] Full VRPR: patched {num_patched}/{total} layers (all layers)")
    print(f"[EXP-4b] Config: {vrpr_config}")


# Reuse FreeLOC probing result from EXP-4
from wan.modules.causal_model_exp4 import FREELOC_SENSITIVE_LAYERS


def apply_exp4b(model, vrpr_config=None):
    """Apply EXP-4b (Full VRPR) to all layers."""
    patch_model_exp4b(model, vrpr_config=vrpr_config, sensitive_layers=None)


def apply_exp4b_with_layer_adaptive(model, vrpr_config=None, sensitive_layers=None):
    """Apply EXP-4b + EXP-5 (Full VRPR with layer-adaptive)."""
    if sensitive_layers is None:
        sensitive_layers = FREELOC_SENSITIVE_LAYERS
    patch_model_exp4b(model, vrpr_config=vrpr_config, sensitive_layers=sensitive_layers)
