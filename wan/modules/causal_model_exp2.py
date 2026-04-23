"""
EXP-2: Multi-head RoPE Jitter (LoL - Longer than Longer)

Training-free inference modification that applies per-head frequency perturbation
to RoPE, breaking global phase synchronization and preventing sink-collapse.

Formula: θ̂_h = θ_0 × (1 + σ_θ × ε_h),  ε_h ~ U[-1, 1],  σ_θ = 0.8

Reference: LoL (arxiv:2601.16914)
"""
import torch
import math
import types
from wan.modules.model import rope_params
from wan.modules.causal_model import causal_rope_apply


def causal_rope_apply_jitter(x, grid_sizes, freqs_per_head, start_frame=0):
    """
    RoPE apply with per-head jittered frequencies.

    Args:
        x: [B, seq_len, num_heads, head_dim]
        grid_sizes: [B, 3] containing (F, H, W)
        freqs_per_head: [num_heads, 1024, head_dim//2] complex
        start_frame: starting frame index for causal decoding
    """
    n = x.size(2)          # num_heads
    c = x.size(3) // 2     # head_dim // 2

    # split dims for temporal / height / width
    split_sizes = [c - 2 * (c // 3), c // 3, c // 3]

    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # x_i: [seq_len, num_heads, c] complex
        x_i = torch.view_as_complex(
            x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2)
        )

        # Build per-head freqs_i: [seq_len, num_heads, c] complex
        # For each head, split its freqs into temporal/height/width components
        freqs_i_list = []
        for head_idx in range(n):
            head_freqs = freqs_per_head[head_idx]  # [1024, c]
            f_t, f_h, f_w = head_freqs.split(split_sizes, dim=1)

            head_freqs_i = torch.cat([
                f_t[start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
                f_h[:h].view(1, h, 1, -1).expand(f, h, w, -1),
                f_w[:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ], dim=-1).reshape(seq_len, -1)  # [seq_len, c]
            freqs_i_list.append(head_freqs_i)

        freqs_i = torch.stack(freqs_i_list, dim=1)  # [seq_len, num_heads, c]

        # apply rotary embedding (per-head)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)

    return torch.stack(output).type_as(x)


def patch_model_exp2(model, sigma_theta=0.8, seed=42):
    """
    Apply multi-head RoPE jitter to a loaded CausalWanModel.

    Generates per-head jittered frequencies and replaces the attention forward
    to use causal_rope_apply_jitter instead of causal_rope_apply.

    Args:
        model: CausalWanModel instance (already loaded with weights)
        sigma_theta: jitter scale (default 0.8, optimal per LoL paper)
        seed: random seed for reproducible jitter sampling
    """
    num_heads = model.num_heads
    d = model.dim // num_heads  # head_dim

    # Dimension splits (same as in model.__init__)
    d_t = d - 4 * (d // 6)   # temporal
    d_h = 2 * (d // 6)       # height
    d_w = 2 * (d // 6)       # width

    # Generate per-head jitter factors
    rng = torch.Generator().manual_seed(seed)
    eps_h = torch.empty(num_heads).uniform_(-1, 1, generator=rng)
    jitter_factors = 1.0 + sigma_theta * eps_h  # [num_heads]

    print(f"[EXP-2] RoPE Jitter: sigma_theta={sigma_theta}, seed={seed}")
    print(f"[EXP-2] Per-head jitter factors: {jitter_factors.tolist()}")

    # Generate per-head frequencies with jittered theta
    freqs_per_head = []
    for h_idx in range(num_heads):
        theta_h = 10000.0 * jitter_factors[h_idx].item()
        freqs_h = torch.cat([
            rope_params(1024, d_t, theta=theta_h),
            rope_params(1024, d_h, theta=theta_h),
            rope_params(1024, d_w, theta=theta_h),
        ], dim=1)  # [1024, d//2]
        freqs_per_head.append(freqs_h)

    # [num_heads, 1024, d//2] complex
    freqs_per_head = torch.stack(freqs_per_head, dim=0)

    # Store on model and register as buffer so it moves with .to(device)
    model.register_buffer('freqs_per_head', freqs_per_head)
    # Keep original freqs for training path (kv_cache is None branch)
    model._original_freqs = model.freqs

    # Patch the model's forward to pass per-head freqs
    _patch_model_forward(model)
    # Patch each attention block's self_attn forward
    for block in model.blocks:
        _patch_attention_forward(block.self_attn)

    print(f"[EXP-2] Patched {len(model.blocks)} attention blocks with per-head RoPE jitter")


def _patch_model_forward(model):
    """
    Patch CausalWanModel.forward to ensure freqs_per_head is on correct device
    and propagated to attention blocks.
    """
    original_forward = model.forward

    def patched_forward(self, *args, **kwargs):
        # Ensure freqs_per_head is on the same device as model.freqs
        target_device = self.freqs.device
        if self.freqs_per_head.device != target_device:
            self.freqs_per_head = self.freqs_per_head.to(target_device)
            # Also update refs on each attention block
            for block in self.blocks:
                block.self_attn._freqs_per_head = self.freqs_per_head
        return original_forward(*args, **kwargs)

    model.forward = types.MethodType(patched_forward, model)


def _patch_attention_forward(attn):
    """
    Patch CausalWanSelfAttention.forward to use per-head RoPE jitter
    during inference (kv_cache path).
    """
    original_forward = attn.forward

    def patched_forward(
        self_attn,
        x, seq_lens, grid_sizes, freqs,
        block_mask, kv_cache=None, current_start=0, cache_start=None
    ):
        if kv_cache is None:
            # Training path: use original forward (no jitter during training)
            return original_forward(
                x, seq_lens, grid_sizes, freqs,
                block_mask, kv_cache, current_start, cache_start
            )

        # Inference path: use per-head jittered RoPE
        b, s, n, d = *x.shape[:2], self_attn.num_heads, self_attn.head_dim
        if cache_start is None:
            cache_start = current_start

        # Compute Q, K, V
        q = self_attn.norm_q(self_attn.q(x)).view(b, s, n, d)
        k = self_attn.norm_k(self_attn.k(x)).view(b, s, n, d)
        v = self_attn.v(x).view(b, s, n, d)

        frame_seqlen = math.prod(grid_sizes[0][1:]).item()
        current_start_frame = current_start // frame_seqlen

        # Get per-head freqs from the model (stored during patching)
        # Navigate up to the model to get freqs_per_head
        freqs_per_head = freqs  # Will be overridden below

        # Find the parent model to get freqs_per_head
        # We store it on each attn module during patching
        if hasattr(self_attn, '_freqs_per_head'):
            freqs_per_head_tensor = self_attn._freqs_per_head
            # Ensure on same device as q
            if freqs_per_head_tensor.device != q.device:
                freqs_per_head_tensor = freqs_per_head_tensor.to(q.device)
                self_attn._freqs_per_head = freqs_per_head_tensor
        else:
            freqs_per_head_tensor = freqs  # fallback

        # Apply per-head jittered RoPE
        roped_query = causal_rope_apply_jitter(
            q, grid_sizes, freqs_per_head_tensor, start_frame=current_start_frame
        ).type_as(v)
        roped_key = causal_rope_apply_jitter(
            k, grid_sizes, freqs_per_head_tensor, start_frame=current_start_frame
        ).type_as(v)

        # KV cache management (same as original)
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
        from wan.modules.attention import attention
        x_out = attention(
            roped_query,
            kv_cache["k"][:, max(0, local_end_index - self_attn.max_attention_size):local_end_index],
            kv_cache["v"][:, max(0, local_end_index - self_attn.max_attention_size):local_end_index]
        )
        kv_cache["global_end_index"].fill_(current_end)
        kv_cache["local_end_index"].fill_(local_end_index)

        # Output projection
        x_out = x_out.flatten(2)
        x_out = self_attn.o(x_out)
        return x_out

    attn.forward = types.MethodType(patched_forward, attn)


def apply_exp2(model, sigma_theta=0.8, seed=42):
    """
    High-level API: Apply EXP-2 (RoPE Jitter) to model and store per-head freqs
    on each attention module for easy access.
    """
    patch_model_exp2(model, sigma_theta=sigma_theta, seed=seed)

    # Store freqs_per_head on each attention module
    freqs_per_head = model.freqs_per_head
    for block in model.blocks:
        block.self_attn._freqs_per_head = freqs_per_head

    print(f"[EXP-2] Setup complete. freqs_per_head stored on {len(model.blocks)} attention modules.")
