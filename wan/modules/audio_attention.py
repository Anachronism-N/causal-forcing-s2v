"""
AudioCrossAttention: 音频 cross-attention 模块。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class AudioCrossAttention(nn.Module):
    """音频 cross-attention 模块。
    
    视觉 tokens 作为 query，音频 tokens 作为 key/value。
    """
    
    def __init__(
        self,
        dim: int,
        encoder_hidden_states_dim: int,
        num_heads: int,
        qk_norm: bool = False,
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
        
        self.q_linear = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv_linear = nn.Linear(encoder_hidden_states_dim, dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        
        if norm_layer is None:
            from wan.modules.model import WanRMSNorm
            norm_layer = WanRMSNorm
        
        self.q_norm = norm_layer(self.head_dim, eps=eps) if qk_norm else nn.Identity()
        self.add_k_norm = norm_layer(self.head_dim, eps=eps) if qk_norm else nn.Identity()
    
    def forward(
        self,
        x: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        num_frames: int,
    ) -> torch.Tensor:
        B = x.shape[0]
        N_t = num_frames
        
        x = rearrange(x, "B (N_t S) C -> (B N_t) S C", N_t=N_t)
        encoder_hidden_states = rearrange(
            encoder_hidden_states, "B N_t M C -> (B N_t) M C")
        
        BN, S, C = x.shape
        _, N_a, _ = encoder_hidden_states.shape
        
        q = self.q_linear(x)
        q = q.view(BN, S, self.num_heads, self.head_dim)
        if self.qk_norm:
            q = self.q_norm(q)
        
        encoder_kv = self.kv_linear(encoder_hidden_states)
        encoder_kv = encoder_kv.view(BN, N_a, 2, self.num_heads, self.head_dim)
        encoder_kv = encoder_kv.permute(2, 0, 3, 1, 4)
        encoder_k, encoder_v = encoder_kv.unbind(0)
        
        if self.qk_norm:
            encoder_k = self.add_k_norm(encoder_k)
        
        q = q.transpose(1, 2)
        
        x = F.scaled_dot_product_attention(
            q, encoder_k, encoder_v,
            dropout_p=0.0,
        )
        x = x.transpose(1, 2).reshape(BN, S, C)
        
        x = self.proj(x)
        
        x = rearrange(x, "(B N_t) S C -> B (N_t S) C", N_t=N_t)
        
        return x
