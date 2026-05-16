"""
InfiniteTalk-compatible audio cross-attention with 1D RoPE.

Ported from infinitetalk/attention.py SingleStreamAttention.
Weight key names are kept identical to InfiniteTalk so that
pre-trained InfiniteTalk weights can be loaded directly via
load_state_dict(strict=False).

Key differences from the simplified AudioCrossAttention:
  1. 1D RoPE (RotaryPositionalEmbedding1D) applied to query —
     encodes per-frame positional information for precise
     audio-visual temporal alignment.
  2. qk_norm on both q (q_norm) and k (add_k_norm) using
     RMSNorm, matching InfiniteTalk's normalization pattern.
  3. Weight names: q_linear, kv_linear, q_norm, k_norm,
     add_k_norm, proj — identical to InfiniteTalk safetensors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from functools import lru_cache


# ------------------------------------------------------------------ #
#  Utilities — copied from infinitetalk/multitalk_utils.py            #
# ------------------------------------------------------------------ #

def _rotate_half(x):
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


class RotaryPositionalEmbedding1D(nn.Module):
    """1-D Rotary Positional Embedding (same as InfiniteTalk)."""

    def __init__(self, head_dim, base=10000):
        super().__init__()
        self.head_dim = head_dim
        self.base = base

    @lru_cache(maxsize=32)
    def _precompute_freqs(self, pos_indices):
        freqs = 1.0 / (
            self.base
            ** (
                torch.arange(0, self.head_dim, 2)[: (self.head_dim // 2)].float()
                / self.head_dim
            )
        )
        freqs = freqs.to(pos_indices.device)
        freqs = torch.einsum("..., f -> ... f", pos_indices.float(), freqs)
        freqs = repeat(freqs, "... n -> ... (n r)", r=2)
        return freqs

    def forward(self, x, pos_indices):
        """
        Args:
            x: [B, head, seq, head_dim]
            pos_indices: [seq,] — continuous position values
        Returns:
            Rotated x with same shape.
        """
        freqs = self._precompute_freqs(pos_indices).float().to(x.device)
        cos, sin = freqs.cos(), freqs.sin()
        cos = rearrange(cos, "n d -> 1 1 n d")
        sin = rearrange(sin, "n d -> 1 1 n d")
        x_ = x.float()
        x_ = (x_ * cos) + (_rotate_half(x_) * sin)
        return x_.type_as(x)


# ------------------------------------------------------------------ #
#  Main module                                                        #
# ------------------------------------------------------------------ #

class ITAudioCrossAttention(nn.Module):
    """InfiniteTalk-compatible audio cross-attention with 1D RoPE.

    Weight key names match InfiniteTalk's SingleStreamAttention exactly:
        q_linear, kv_linear, q_norm, k_norm, add_k_norm, proj, rope_1d

    For single-person scenarios (default), rope_1d encodes frame-level
    positions so that each visual token knows which audio frame it
    should attend to, improving temporal alignment.
    """

    def __init__(
        self,
        dim: int,
        encoder_hidden_states_dim: int,
        num_heads: int,
        qk_norm: bool = True,
        qkv_bias: bool = True,
        eps: float = 1e-6,
        norm_layer: nn.Module = None,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.encoder_hidden_states_dim = encoder_hidden_states_dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qk_norm = qk_norm

        if norm_layer is None:
            from wan.modules.model import WanRMSNorm
            norm_layer = WanRMSNorm

        # Projections — same names as InfiniteTalk
        self.q_linear = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv_linear = nn.Linear(
            encoder_hidden_states_dim, dim * 2, bias=qkv_bias
        )
        self.proj = nn.Linear(dim, dim)

        # Norms — InfiniteTalk has q_norm, k_norm, add_k_norm
        self.q_norm = norm_layer(self.head_dim, eps=eps) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim, eps=eps) if qk_norm else nn.Identity()
        self.add_k_norm = norm_layer(self.head_dim, eps=eps) if qk_norm else nn.Identity()

        # 1D RoPE for audio-visual temporal alignment
        self.rope_1d = RotaryPositionalEmbedding1D(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        num_frames: int,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, N_t*S, C] — visual tokens (after norm_x)
            encoder_hidden_states: [B, N_t, context_tokens, output_dim]
            num_frames: N_t
        Returns:
            [B, N_t*S, C] — audio-conditioned residual
        """
        N_t = num_frames

        # Reshape to per-frame: (B*N_t, S, C)
        x = rearrange(x, "B (N_t S) C -> (B N_t) S C", N_t=N_t)
        encoder_hidden_states = rearrange(
            encoder_hidden_states, "B N_t M C -> (B N_t) M C"
        )

        BN, S, C = x.shape
        _, N_a, _ = encoder_hidden_states.shape

        # ----- Query -----
        q = self.q_linear(x)
        q = q.view(BN, S, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        # q: [BN, H, S, head_dim]

        if self.qk_norm:
            q = self.q_norm(q)

        # ----- Apply 1D RoPE to query -----
        # Build per-frame position indices: each spatial token in a frame
        # gets the same frame-level position (simple single-person mode).
        # We construct positions [0, 1, 2, ..., N_t-1], each repeated S times.
        frame_pos_all = torch.arange(N_t, device=x.device, dtype=x.dtype)
        frame_pos_per_token = frame_pos_all.repeat_interleave(S)  # [N_t * S]
        # Reshape q to full sequence for rope, apply, reshape back
        q = rearrange(q, "(B N_t) H S K -> B H (N_t S) K", N_t=N_t)
        q = self.rope_1d(q, frame_pos_per_token)
        q = rearrange(q, "B H (N_t S) K -> (B N_t) H S K", N_t=N_t)

        # ----- Key / Value -----
        encoder_kv = self.kv_linear(encoder_hidden_states)
        encoder_kv = encoder_kv.view(BN, N_a, 2, self.num_heads, self.head_dim)
        encoder_kv = encoder_kv.permute(2, 0, 3, 1, 4)  # [2, BN, H, N_a, K]
        encoder_k, encoder_v = encoder_kv.unbind(0)

        if self.qk_norm:
            encoder_k = self.add_k_norm(encoder_k)

        # ----- Apply 1D RoPE to key -----
        # Audio tokens: each frame's context_tokens share the same frame pos.
        audio_pos = torch.arange(N_t, device=x.device, dtype=x.dtype)
        audio_pos_per_token = audio_pos.repeat_interleave(N_a)  # [N_t * N_a]
        encoder_k = rearrange(encoder_k, "(B N_t) H M K -> B H (N_t M) K", N_t=N_t)
        encoder_k = self.rope_1d(encoder_k, audio_pos_per_token)
        encoder_k = rearrange(encoder_k, "B H (N_t M) K -> (B N_t) H M K", N_t=N_t)

        # ----- Attention -----
        # Use PyTorch SDPA (works everywhere, no xformers dependency)
        x = F.scaled_dot_product_attention(q, encoder_k, encoder_v, dropout_p=0.0)
        x = x.transpose(1, 2).reshape(BN, S, C)

        # ----- Output projection -----
        x = self.proj(x)

        # Reshape back to [B, N_t*S, C]
        x = rearrange(x, "(B N_t) S C -> B (N_t S) C", N_t=N_t)

        return x
