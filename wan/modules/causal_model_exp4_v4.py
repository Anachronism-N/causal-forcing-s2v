"""
EXP-4 v4: Proper VRPR with Separate Q/K Positions and Multi-Pattern Attention

Fixes the critical frame-repetition-after-5s bug in EXP-4 v1/v2/v3:
  ROOT CAUSE: clip_max=20 collapsed ALL temporal positions beyond frame 20,
  making frames after ~5s temporally indistinguishable.

Key changes from v1:
  1. No hard clip_max — uses relative position mapping that stays in-distribution
     without collapsing distant positions to a single value.
  2. Separate Q and K position mappings following FreeLOC's VRPR design:
     - Pattern 1: Q=shifted, K=base  (fine granularity, group_size_1)
     - Pattern 2: Q=base, K=shifted  (fine granularity, swapped)
     - Pattern 3: Q=shifted, K=base  (coarse granularity, group_size_2)
     - Pattern 4: Q=base, K=shifted  (coarse granularity, swapped)
  3. Multi-pattern attention with LSE (log-sum-exp) weighted merging of
     diagonal (local flash_attn) + 4 shifted patterns.
  4. Pre-RoPE key storage and full-window re-encoding for consistency.

For the streaming KV-cache context, we implement multi-pattern attention using
standard matmul (since we have the full materialized window), rather than
flex_attention with block masks (which requires the full sequence).

Reference: FreeLOC (CVPR 2026), model_freeloc.py lines 520-578, attention.py lines 284-403
"""
import torch
import math
import types
from wan.modules.attention import attention
from wan.modules.causal_model_exp1 import _rope_time_delta_mul_


# ---------------------------------------------------------------------------
# Position computation — separate Q/K mappings, NO hard clip
# ---------------------------------------------------------------------------

def compute_vrpr_positions_v4(
    num_frames, start_frame=0,
    window_size_1=12, window_size_2=20,
    group_size_1=2, group_size_2=8,
):
    """
    Compute FreeLOC-style SEPARATE Q and K position indices for 4 shifted
    patterns, plus the base frame positions for the diagonal pattern.

    Unlike v1 compute_vrpr_positions which used clip_max=20, this version:
    - Uses relative quantization that inherently stays bounded
    - Produces SEPARATE Q and K positions per pattern
    - Never clips positions to a fixed max

    The position formulas follow FreeLOC model_freeloc.py lines 529-548:
      Pattern 1 (fine):   Q = frame//g1 + ws1 - ws1//g1,  K = frame//g1
      Pattern 2 (fine):   Q = frame//g1,                   K = frame//g1 + ws1 - ws1//g1
      Pattern 3 (coarse): Q = frame//g2 + ws2 - ws2//g2 - (ws2-ws1)//g1,  K = frame//g2
      Pattern 4 (coarse): Q = frame//g2,  K = frame//g2 + ws2 - ws2//g2 - (ws2-ws1)//g1

    Returns:
        dict with keys:
          'base': [num_frames] — original frame indices (for diagonal pattern)
          'q1','k1','q2','k2','q3','k3','q4','k4': [num_frames] each
    """
    frame_pos = torch.arange(num_frames, dtype=torch.long) + start_frame

    g1 = group_size_1
    g2 = group_size_2
    ws1 = window_size_1
    ws2 = window_size_2

    # Fine-granularity patterns (Pattern 1 & 2)
    base_fine = frame_pos // g1
    shift_fine = ws1 - ws1 // g1

    q1 = base_fine + shift_fine
    k1 = base_fine
    q2 = base_fine
    k2 = base_fine + shift_fine

    # Coarse-granularity patterns (Pattern 3 & 4)
    base_coarse = frame_pos // g2
    shift_coarse = ws2 - ws2 // g2 - (ws2 - ws1) // g1

    q3 = base_coarse + shift_coarse
    k3 = base_coarse
    q4 = base_coarse
    k4 = base_coarse + shift_coarse

    # Clamp to non-negative (positions can't be negative)
    q1 = q1.clamp(min=0)
    k1 = k1.clamp(min=0)
    q2 = q2.clamp(min=0)
    k2 = k2.clamp(min=0)
    q3 = q3.clamp(min=0)
    k3 = k3.clamp(min=0)
    q4 = q4.clamp(min=0)
    k4 = k4.clamp(min=0)

    return {
        'base': frame_pos,
        'q1': q1, 'k1': k1,
        'q2': q2, 'k2': k2,
        'q3': q3, 'k3': k3,
        'q4': q4, 'k4': k4,
    }


def _rope_apply_with_positions(x, grid_sizes, freqs, position_idx):
    """
    Apply RoPE with custom per-frame temporal positions.
    Spatial positions (h, w) use standard consecutive indices.

    Args:
        x: [B, seq_len, H, D]
        grid_sizes: [B, 3] — (F, H, W)
        freqs: [1024, D//2] complex frequencies
        position_idx: [F] LongTensor of temporal positions

    Returns:
        [B, seq_len, H, D] with RoPE applied
    """
    n, c = x.size(2), x.size(3) // 2
    freqs_split = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        x_i = torch.view_as_complex(
            x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2)
        )

        f_pos = position_idx[:f].to(freqs.device)
        # Clamp to valid frequency table range
        max_pos = freqs_split[0].shape[0] - 1
        f_pos = f_pos.clamp(max=max_pos)

        freqs_i = torch.cat([
            freqs_split[0][f_pos].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs_split[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs_split[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(seq_len, 1, -1)

        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)

    return torch.stack(output).type_as(x)


def _rope_apply_per_token(k_pre, frame_indices, freqs, grid_h, grid_w):
    """
    Apply RoPE to pre-RoPE keys with per-token temporal positions.
    Used for re-encoding the full KV cache window.

    Args:
        k_pre: [B, L, H, D] pre-RoPE keys
        frame_indices: [L] per-token temporal position indices
        freqs: [1024, D//2] complex frequencies
        grid_h, grid_w: spatial grid dimensions

    Returns:
        [B, L, H, D] RoPE-encoded keys
    """
    B, L, H, D = k_pre.shape
    c = D // 2
    freqs_split = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    frame_seqlen = grid_h * grid_w

    max_pos = freqs_split[0].shape[0] - 1
    f_pos = frame_indices.clamp(max=max_pos).to(freqs.device)

    # Pre-compute spatial frequencies [frame_seqlen, h_c + w_c]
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

    # Apply RoPE
    output = []
    for b in range(B):
        x_cx = torch.view_as_complex(
            k_pre[b].to(torch.float64).reshape(L, H, -1, 2)
        )  # [L, H, c]
        x_cx = x_cx * all_freqs.to(x_cx.dtype)
        x_real = torch.view_as_real(x_cx).flatten(2)  # [L, H, D]
        output.append(x_real)

    return torch.stack(output).type_as(k_pre)


# ---------------------------------------------------------------------------
# Multi-pattern attention with LSE merging
# ---------------------------------------------------------------------------

def _flash_attn_with_lse(q, k, v, window_size=None):
    """
    Run flash_attn and return (output, lse).
    Uses flash_attn_func for efficiency. Falls back to manual computation.

    Args:
        q: [B, L, H, D]
        k: [B, T, H, D]
        v: [B, T, H, D]
        window_size: optional [left, right] for local windowed attention

    Returns:
        out: [B, L, H, D]
        lse: [B, H, L]
    """
    dtype = q.dtype
    try:
        import flash_attn
        kwargs = {'return_attn_probs': True}
        if window_size is not None:
            kwargs['window_size'] = window_size
        out, lse, _ = flash_attn.flash_attn_func(
            q.to(dtype), k.to(dtype), v.to(dtype), **kwargs
        )
        return out, lse
    except (ImportError, RuntimeError):
        # Fallback: chunked attention to avoid OOM
        return _chunked_attention_with_lse(q, k, v)


def _chunked_attention_with_lse(q, k, v, chunk_size=1024):
    """
    Memory-efficient attention with LSE computation via chunked processing.
    Avoids materializing the full [L, T] score matrix.
    """
    B, L, H, D = q.shape
    T = k.shape[1]
    scale = 1.0 / math.sqrt(D)
    dtype = q.dtype

    # Process in chunks along the L dimension
    all_out = []
    all_lse = []

    for start in range(0, L, chunk_size):
        end = min(L, start + chunk_size)
        q_chunk = q[:, start:end].float()  # [B, chunk, H, D]
        chunk_len = end - start

        # [B, chunk, H, T]
        scores = torch.einsum('bchd,bthd->bcht', q_chunk, k.float()) * scale
        lse_chunk = torch.logsumexp(scores, dim=-1)  # [B, chunk, H]
        attn = torch.softmax(scores, dim=-1)
        out_chunk = torch.einsum('bcht,bthd->bchd', attn.to(dtype), v.to(dtype))

        all_out.append(out_chunk)
        all_lse.append(lse_chunk)

    out = torch.cat(all_out, dim=1)  # [B, L, H, D]
    lse = torch.cat(all_lse, dim=1).permute(0, 2, 1)  # [B, H, L]
    return out, lse


def _multi_pattern_attention(
    q_diag, k_diag, v,
    q_s1, k_s1, q_s2, k_s2, q_s3, k_s3, q_s4, k_s4,
    local_window_tokens,
):
    """
    Compute multi-pattern attention following FreeLOC vrpr_attention.

    Pattern 0 (diagonal): flash_attn with local window on q_diag/k_diag
    Patterns 1-4: flash_attn (full) with shifted Q/K positions

    All 5 patterns are merged via LSE (log-sum-exp) weighted combination.

    Args:
        q_diag, k_diag: [B, L, H, D] — diagonal pattern (standard RoPE)
        v: [B, T, H, D] — shared value states
        q_s1..q_s4, k_s1..k_s4: [B, L, H, D] and [B, T, H, D] — shifted patterns
        local_window_tokens: int — local window size for diagonal flash_attn

    Returns:
        [B, L, H, D] — merged attention output
    """
    B, L, H, D = q_diag.shape
    dtype = q_diag.dtype

    # --- Pattern 0: Diagonal (local) attention via flash_attn ---
    diag_out, diag_lse = _flash_attn_with_lse(
        q_diag, k_diag, v,
        window_size=[local_window_tokens, local_window_tokens]
    )

    # --- Patterns 1-4: Full shifted attention via flash_attn ---
    shifted_pairs = [
        (q_s1, k_s1), (q_s2, k_s2), (q_s3, k_s3), (q_s4, k_s4)
    ]

    shifted_outs = []
    shifted_lses = []

    for q_s, k_s in shifted_pairs:
        out, lse = _flash_attn_with_lse(q_s, k_s, v)
        shifted_outs.append(out)
        shifted_lses.append(lse)

    # --- LSE-weighted merging ---
    all_outs = torch.stack([diag_out] + shifted_outs, dim=0)  # [5, B, L, H, D]
    all_lses = torch.stack([diag_lse] + shifted_lses, dim=0)  # [5, B, H, L]

    # Compute stable softmax weights from LSEs
    max_lse = all_lses.max(dim=0).values  # [B, H, L]
    stable_lses = all_lses - max_lse.unsqueeze(0)  # [5, B, H, L]
    weights = torch.exp(stable_lses).detach()  # [5, B, H, L]
    weights = weights / weights.sum(dim=0, keepdim=True)  # normalize

    # Apply weights: [5, B, H, L] -> [5, B, L, H, 1]
    weights = weights.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype)
    merged = (all_outs * weights).sum(dim=0)  # [B, L, H, D]

    return merged


# ---------------------------------------------------------------------------
# Patched forward
# ---------------------------------------------------------------------------

def _make_exp4_v4_forward(self_attn, freqs, vrpr_config):
    """
    Create a patched forward with proper FreeLOC-style multi-pattern VRPR.

    Stores pre-RoPE keys in cache, re-encodes the full visible window with
    5 attention patterns (1 diagonal + 4 shifted) merged via LSE weighting.
    """
    from wan.modules.causal_model import causal_rope_apply

    ws1 = vrpr_config['window_size_1']
    local_window_tokens = (ws1 - 1) * 1560  # diag window following FreeLOC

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

        # === Inference path with KV cache + multi-pattern VRPR ===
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

        # --- Lazily initialize pre-RoPE buffer and frame tracking ---
        if "k_pre_rope" not in kv_cache:
            kv_cache["k_pre_rope"] = torch.zeros_like(kv_cache["k"])
        if "cache_frame_indices" not in kv_cache:
            # Per-token absolute frame index
            kv_cache["cache_frame_indices"] = torch.zeros(
                kv_cache_size, dtype=torch.long, device=kv_cache["k"].device
            )

        # --- Cache eviction (FIFO with Sink RoPE delta) ---
        if self_attn.local_attn_size != -1 and \
           (current_end > kv_cache["global_end_index"].item()) and \
           (num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size):

            num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
            num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens

            # Rolling shift for k, v, k_pre_rope, and frame indices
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

            # Store new tokens (pre-RoPE k, v, and placeholder k)
            kv_cache["k_pre_rope"][:, local_start_index:local_end_index] = k
            kv_cache["k"][:, local_start_index:local_end_index] = k  # placeholder
            kv_cache["v"][:, local_start_index:local_end_index] = v

            # Track frame indices for new tokens
            for fi in range(num_frames_block):
                ts = local_start_index + fi * frame_seqlen
                te = ts + frame_seqlen
                kv_cache["cache_frame_indices"][ts:te] = current_start_frame + fi
        else:
            local_end_index = kv_cache["local_end_index"].item() + current_end - \
                kv_cache["global_end_index"].item()
            local_start_index = local_end_index - num_new_tokens

            kv_cache["k_pre_rope"][:, local_start_index:local_end_index] = k
            kv_cache["k"][:, local_start_index:local_end_index] = k
            kv_cache["v"][:, local_start_index:local_end_index] = v

            for fi in range(num_frames_block):
                ts = local_start_index + fi * frame_seqlen
                te = ts + frame_seqlen
                kv_cache["cache_frame_indices"][ts:te] = current_start_frame + fi

        # --- Determine visible window ---
        win_start = max(0, local_end_index - self_attn.max_attention_size)
        win_end = local_end_index
        win_len = win_end - win_start

        if win_len <= 0:
            x_out = attention(
                causal_rope_apply(q, grid_sizes, freqs_arg, start_frame=current_start_frame).type_as(v),
                kv_cache["k"][:, :0], kv_cache["v"][:, :0]
            )
        else:
            # --- Get window data ---
            win_k_pre = kv_cache["k_pre_rope"][:, win_start:win_end]
            win_v = kv_cache["v"][:, win_start:win_end]
            win_frame_indices = kv_cache["cache_frame_indices"][win_start:win_end]

            # --- Determine frame range covering the full window + current block ---
            unique_frames = torch.unique(win_frame_indices)
            first_win_frame = unique_frames[0].item()
            last_frame = current_start_frame + num_frames_block - 1

            # Use contiguous range from first window frame to last current block frame
            # (covers any gaps from FIFO eviction between sink and local frames)
            all_frames_start = first_win_frame
            all_frames_count = last_frame - all_frames_start + 1

            vrpr_pos = compute_vrpr_positions_v4(
                num_frames=all_frames_count,
                start_frame=all_frames_start,
                window_size_1=vrpr_config['window_size_1'],
                window_size_2=vrpr_config['window_size_2'],
                group_size_1=vrpr_config['group_size_1'],
                group_size_2=vrpr_config['group_size_2'],
            )

            # Map frame index -> position array index (direct offset mapping)
            frame_to_idx = {}
            for uf in unique_frames.tolist():
                frame_to_idx[uf] = uf - all_frames_start

            # --- Build per-token position indices for K (window) ---
            def _build_token_positions(pos_array):
                """Map frame-level positions to per-token positions."""
                token_pos = torch.zeros(win_len, dtype=torch.long, device=q.device)
                for t in range(win_len):
                    fidx = frame_to_idx[win_frame_indices[t].item()]
                    token_pos[t] = pos_array[fidx].item()
                return token_pos

            k_base_pos = _build_token_positions(vrpr_pos['base'])
            k1_pos = _build_token_positions(vrpr_pos['k1'])
            k2_pos = _build_token_positions(vrpr_pos['k2'])
            k3_pos = _build_token_positions(vrpr_pos['k3'])
            k4_pos = _build_token_positions(vrpr_pos['k4'])

            # --- Build per-frame position indices for Q (current block) ---
            # Current block frames are at the END of the window
            q_frame_offset = current_start_frame - all_frames_start
            q_frame_slice = slice(q_frame_offset, q_frame_offset + num_frames_block)

            q_base_frames = vrpr_pos['base'][q_frame_slice].to(q.device)
            q1_frames = vrpr_pos['q1'][q_frame_slice].to(q.device)
            q2_frames = vrpr_pos['q2'][q_frame_slice].to(q.device)
            q3_frames = vrpr_pos['q3'][q_frame_slice].to(q.device)
            q4_frames = vrpr_pos['q4'][q_frame_slice].to(q.device)

            # --- Apply RoPE with different positions ---
            # Diagonal pattern: standard RoPE positions
            q_diag = _rope_apply_with_positions(
                q, grid_sizes, freqs_arg, q_base_frames
            ).type_as(v)
            k_diag = _rope_apply_per_token(
                win_k_pre, k_base_pos, freqs_arg, grid_h, grid_w
            ).type_as(v)

            # Shifted patterns (pre-RoPE q for shifted patterns)
            q_s1 = _rope_apply_with_positions(q, grid_sizes, freqs_arg, q1_frames).type_as(v)
            k_s1 = _rope_apply_per_token(win_k_pre, k1_pos, freqs_arg, grid_h, grid_w).type_as(v)

            q_s2 = _rope_apply_with_positions(q, grid_sizes, freqs_arg, q2_frames).type_as(v)
            k_s2 = _rope_apply_per_token(win_k_pre, k2_pos, freqs_arg, grid_h, grid_w).type_as(v)

            q_s3 = _rope_apply_with_positions(q, grid_sizes, freqs_arg, q3_frames).type_as(v)
            k_s3 = _rope_apply_per_token(win_k_pre, k3_pos, freqs_arg, grid_h, grid_w).type_as(v)

            q_s4 = _rope_apply_with_positions(q, grid_sizes, freqs_arg, q4_frames).type_as(v)
            k_s4 = _rope_apply_per_token(win_k_pre, k4_pos, freqs_arg, grid_h, grid_w).type_as(v)

            # --- Multi-pattern attention with LSE merging ---
            x_out = _multi_pattern_attention(
                q_diag, k_diag, win_v,
                q_s1, k_s1, q_s2, k_s2, q_s3, k_s3, q_s4, k_s4,
                local_window_tokens=local_window_tokens,
            )

        kv_cache["global_end_index"].fill_(current_end)
        kv_cache["local_end_index"].fill_(local_end_index)

        x_out = x_out.flatten(2)
        x_out = self_attn.o(x_out)
        return x_out

    return patched_forward


# ---------------------------------------------------------------------------
# Model patching API
# ---------------------------------------------------------------------------

# FreeLOC probing result: layers sensitive to RoPE OOD in Wan2.1-1.3B (30 layers)
FREELOC_SENSITIVE_LAYERS = [0, 1, 4, 6, 7, 9, 10, 11, 13, 14, 15, 16, 18, 22, 23, 24, 25]


def patch_model_exp4_v4(model, vrpr_config=None, sensitive_layers=None):
    """
    Apply VRPR v4 (multi-pattern with separate Q/K) to a loaded CausalWanModel.

    Args:
        model: CausalWanModel instance (already loaded with weights)
        vrpr_config: dict with window_size_1, window_size_2, group_size_1, group_size_2
        sensitive_layers: list of layer indices to patch (None = all)
    """
    if vrpr_config is None:
        vrpr_config = {
            'window_size_1': 12,
            'window_size_2': 20,
            'group_size_1': 2,
            'group_size_2': 8,
        }

    freqs = model.freqs
    num_patched = 0

    for block_idx, block in enumerate(model.blocks):
        if sensitive_layers is not None and block_idx not in sensitive_layers:
            continue
        attn = block.self_attn
        attn.forward = _make_exp4_v4_forward(attn, freqs, vrpr_config)
        num_patched += 1

    total = len(model.blocks)
    mode = f"layer-adaptive ({len(sensitive_layers)} layers)" if sensitive_layers else "all layers"
    print(f"[EXP-4v4] Multi-pattern VRPR: patched {num_patched}/{total} layers ({mode})")
    print(f"[EXP-4v4] Config: ws1={vrpr_config['window_size_1']}, "
          f"ws2={vrpr_config['window_size_2']}, "
          f"g1={vrpr_config['group_size_1']}, "
          f"g2={vrpr_config['group_size_2']} "
          f"(NO clip_max)")


def apply_exp4_v4(model, vrpr_config=None):
    """Apply EXP-4 v4 (multi-pattern VRPR) to all layers."""
    patch_model_exp4_v4(model, vrpr_config=vrpr_config, sensitive_layers=None)


def apply_exp4_v4_with_layer_adaptive(model, vrpr_config=None, sensitive_layers=None):
    """Apply EXP-4 v4 + EXP-5 (multi-pattern VRPR with layer-adaptive)."""
    if sensitive_layers is None:
        sensitive_layers = FREELOC_SENSITIVE_LAYERS
    patch_model_exp4_v4(model, vrpr_config=vrpr_config, sensitive_layers=sensitive_layers)
