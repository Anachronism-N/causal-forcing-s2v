"""
EXP-4: VRPR — Multi-Granularity Position Re-encoding (FreeLOC)

Training-free inference modification that "folds" out-of-distribution temporal
positions back into the training range via progressive quantization:
  D1 (fine):   frames within window_size_1 → exact position
  D2 (medium): frames between window_size_1 and window_size_2 → quantized by group_size_1
  D3 (coarse): frames beyond window_size_2 → quantized by group_size_2, clipped

This is a simplified version that only modifies the frame position indices used
for RoPE computation, without the full multi-pattern attention from FreeLOC.

Reference: FreeLOC (CVPR 2026)
"""
import torch
import math
import types
from wan.modules.causal_model import causal_rope_apply


def compute_vrpr_positions(num_frames, start_frame=0,
                           window_size_1=12, window_size_2=20,
                           group_size_1=2, group_size_2=8,
                           clip_max=20):
    """
    Compute VRPR quantized frame position indices.

    For a block of `num_frames` frames starting at `start_frame`, returns
    position indices where distant frames are quantized to reduce OOD RoPE.

    The key idea: frames close to the current position keep their exact index,
    while distant frames share quantized indices, folding OOD positions back
    into the training range.

    Args:
        num_frames: number of frames in the current block
        start_frame: absolute starting frame index
        window_size_1: inner window (frames with exact positions)
        window_size_2: outer window (medium quantization boundary)
        group_size_1: quantization factor for medium-distance frames
        group_size_2: quantization factor for far-distance frames
        clip_max: maximum position index (should be <= training max frames)

    Returns:
        position_idx: LongTensor of shape [num_frames] with quantized positions
    """
    frame_indices = torch.arange(num_frames, dtype=torch.long) + start_frame

    # Compute relative distance from the last frame in the block
    last_frame = start_frame + num_frames - 1
    distance = last_frame - frame_indices  # distance >= 0, 0 for the last frame

    # Three-tier quantization
    pos = torch.zeros_like(frame_indices)

    # D1: within window_size_1 → keep exact position
    mask_d1 = distance < window_size_1
    pos[mask_d1] = frame_indices[mask_d1]

    # D2: between window_size_1 and window_size_2 → quantize by group_size_1
    mask_d2 = (distance >= window_size_1) & (distance < window_size_2)
    # Quantize: frames in same group share the same position
    quantized_d2 = frame_indices[mask_d2] // group_size_1 * group_size_1
    pos[mask_d2] = quantized_d2

    # D3: beyond window_size_2 → quantize by group_size_2, clip
    mask_d3 = distance >= window_size_2
    quantized_d3 = frame_indices[mask_d3] // group_size_2 * group_size_2
    pos[mask_d3] = quantized_d3

    # Clip all positions to prevent OOD
    pos = torch.clamp(pos, min=0, max=clip_max)

    return pos


def causal_rope_apply_vrpr(x, grid_sizes, freqs, position_idx):
    """
    Apply RoPE with custom per-frame position indices (VRPR).

    Instead of using consecutive frame indices [start_frame, start_frame+1, ...],
    uses quantized position_idx to fold OOD positions back into training range.

    Args:
        x: [B, seq_len, num_heads, head_dim]
        grid_sizes: [B, 3] containing (F, H, W)
        freqs: [1024, head_dim//2] complex RoPE frequencies
        position_idx: [B, F] or [F] LongTensor with quantized frame positions
    """
    n, c = x.size(2), x.size(3) // 2

    # split freqs into temporal / height / width
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        x_i = torch.view_as_complex(
            x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2)
        )

        # Get position indices for this batch element
        if position_idx.dim() == 2:
            f_pos = position_idx[i, :f]
        else:
            f_pos = position_idx[:f]

        # Use quantized positions for temporal, normal for spatial
        freqs_i = torch.cat([
            freqs[0][f_pos].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(seq_len, 1, -1)

        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)

    return torch.stack(output).type_as(x)


def _make_exp4_forward(self_attn, freqs, vrpr_config):
    """
    Create a patched forward function that uses VRPR position re-encoding
    during inference (kv_cache path).

    Args:
        self_attn: CausalWanSelfAttention instance
        freqs: model.freqs (the global RoPE frequencies)
        vrpr_config: dict with window_size_1, window_size_2, group_size_1,
                     group_size_2, clip_max
    """
    from wan.modules.attention import attention
    from wan.modules.causal_model_exp1 import _rope_time_delta_mul_
    original_forward = self_attn.forward

    def patched_forward(
        x, seq_lens, grid_sizes, freqs_arg,
        block_mask, kv_cache=None, current_start=0, cache_start=None
    ):
        if kv_cache is None:
            # Training path: use original (no VRPR during training)
            return original_forward(
                x, seq_lens, grid_sizes, freqs_arg,
                block_mask, kv_cache, current_start, cache_start
            )

        # Inference path with VRPR
        b, s, n, d = *x.shape[:2], self_attn.num_heads, self_attn.head_dim
        if cache_start is None:
            cache_start = current_start

        q = self_attn.norm_q(self_attn.q(x)).view(b, s, n, d)
        k = self_attn.norm_k(self_attn.k(x)).view(b, s, n, d)
        v = self_attn.v(x).view(b, s, n, d)

        frame_seqlen = math.prod(grid_sizes[0][1:]).item()
        current_start_frame = current_start // frame_seqlen
        num_frames = grid_sizes[0][0].item()

        # Compute VRPR quantized positions
        position_idx = compute_vrpr_positions(
            num_frames=num_frames,
            start_frame=current_start_frame,
            window_size_1=vrpr_config['window_size_1'],
            window_size_2=vrpr_config['window_size_2'],
            group_size_1=vrpr_config['group_size_1'],
            group_size_2=vrpr_config['group_size_2'],
            clip_max=vrpr_config['clip_max'],
        ).to(q.device)

        # Apply VRPR RoPE
        roped_query = causal_rope_apply_vrpr(
            q, grid_sizes, freqs_arg, position_idx
        ).type_as(v)
        roped_key = causal_rope_apply_vrpr(
            k, grid_sizes, freqs_arg, position_idx
        ).type_as(v)

        # KV cache management (identical to original)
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
            # EXP-1-style Sink RoPE re-alignment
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


def patch_model_exp4(model, vrpr_config=None, sensitive_layers=None):
    """
    Apply VRPR position re-encoding to a loaded CausalWanModel.

    Args:
        model: CausalWanModel instance (already loaded with weights)
        vrpr_config: dict with VRPR parameters. Defaults to FreeLOC optimal for 41 frames.
        sensitive_layers: list of layer indices to apply VRPR on.
                         If None, applies to ALL layers.
                         Use FreeLOC's probing result for selective application (EXP-5).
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
        # EXP-5 integration: only patch sensitive layers if specified
        if sensitive_layers is not None and block_idx not in sensitive_layers:
            continue

        attn = block.self_attn
        attn.forward = _make_exp4_forward(attn, freqs, vrpr_config)
        num_patched += 1

    total = len(model.blocks)
    if sensitive_layers is not None:
        print(f"[EXP-4] VRPR: patched {num_patched}/{total} layers (layer-adaptive, EXP-5)")
        print(f"[EXP-4] Sensitive layers: {sensitive_layers}")
    else:
        print(f"[EXP-4] VRPR: patched {num_patched}/{total} layers (all layers)")
    print(f"[EXP-4] Config: window_size_1={vrpr_config['window_size_1']}, "
          f"window_size_2={vrpr_config['window_size_2']}, "
          f"group_size_1={vrpr_config['group_size_1']}, "
          f"group_size_2={vrpr_config['group_size_2']}, "
          f"clip_max={vrpr_config['clip_max']}")


# FreeLOC probing result: layers sensitive to RoPE OOD in Wan2.1-1.3B (30 layers)
FREELOC_SENSITIVE_LAYERS = [0, 1, 4, 6, 7, 9, 10, 11, 13, 14, 15, 16, 18, 22, 23, 24, 25]


def apply_exp4(model, vrpr_config=None):
    """Apply EXP-4 (VRPR) to all layers."""
    patch_model_exp4(model, vrpr_config=vrpr_config, sensitive_layers=None)


def apply_exp4_with_layer_adaptive(model, vrpr_config=None,
                                   sensitive_layers=None):
    """
    Apply EXP-4 + EXP-5 (VRPR with layer-adaptive selective application).

    Args:
        model: CausalWanModel instance
        vrpr_config: VRPR parameters (default: FreeLOC optimal)
        sensitive_layers: list of layer indices. Default: FreeLOC probing result.
    """
    if sensitive_layers is None:
        sensitive_layers = FREELOC_SENSITIVE_LAYERS
    patch_model_exp4(model, vrpr_config=vrpr_config, sensitive_layers=sensitive_layers)
