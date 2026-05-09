"""
Depth-dimension Block Attention Residuals (Block AttnRes).

Replaces fixed 1:1 residual connections between depth blocks with
softmax-weighted aggregation. At each depth-block boundary, a learned
pseudo-query attends over prior block outputs via softmax.

This is a training-time architectural modification. Gradients from
the main loss (DMD, etc.) naturally flow through the modified residuals.

Based on Kimi's Attention Residuals (arXiv:2603.15031), simplified for
video models:
  - Applied once per depth-block boundary (not twice per layer)
  - Shared pseudo-query across all boundaries
  - Aggregation over all prior depth-block outputs
"""

import torch
import torch.nn as nn
from wan.modules.model import WanRMSNorm


class BlockAttentionResidual(nn.Module):
    """
    Block Attention Residual module.

    At each depth-block boundary, a learned pseudo-query attends over
    prior block outputs via softmax, producing a weighted aggregation.

    Formula:
        V = stack(block_outputs)                   # [N, B, T, D]
        K = RMSNorm(V)                             # [N, B, T, D]
        logits = einsum('d, n b t d -> n b t', pseudo_query, K)
        weights = softmax(logits, dim=0)            # [N, B, T]
        h = einsum('n b t, n b t d -> b t d', weights, V)
    """

    def __init__(self, dim, num_depth_blocks=5, eps=1e-6):
        """
        Args:
            dim: Hidden dimension (1536 for 1.3B model)
            num_depth_blocks: Total number of depth blocks (5 for 30 layers / 6)
            eps: Epsilon for RMSNorm
        """
        super().__init__()
        self.dim = dim
        self.num_depth_blocks = num_depth_blocks

        # Shared pseudo-query: a single vector that queries over block outputs.
        # Initialized near zero so softmax produces near-uniform weights
        # initially (preserving roughly equal residual contributions).
        self.pseudo_query = nn.Parameter(torch.zeros(dim))

        # RMSNorm for keys (normalizes block representations before computing
        # attention logits, same as Kimi's AttnRes)
        self.norm = WanRMSNorm(dim, eps=eps)

        self._reset_parameters()

    def _reset_parameters(self):
        """Initialize pseudo-query near zero for near-uniform initial weights."""
        nn.init.normal_(self.pseudo_query, std=0.02)

    def forward(self, block_outputs, current_x):
        """
        Apply Block AttnRes at a depth-block boundary.

        Args:
            block_outputs: list of tensors, each [B, T, D], from prior depth
                           blocks. Includes the current partial block output.
            current_x: the current x tensor [B, T, D] flowing through the model.

        Returns:
            h: aggregated output [B, T, D] -- replaces current_x as the
               residual flow into the next depth block.
        """
        if len(block_outputs) == 0:
            return current_x

        # Stack all prior block outputs: [N, B, T, D]
        V = torch.stack(block_outputs, dim=0)
        N, B, T, D = V.shape

        # Compute keys via RMSNorm.
        # WanRMSNorm expects [B, L, C], so reshape [N, B, T, D] -> [N*B, T, D]
        V_flat = V.reshape(N * B, T, D)
        K_flat = self.norm(V_flat)
        K = K_flat.reshape(N, B, T, D)

        # Compute attention logits: pseudo_query dot each key position
        # pseudo_query: [D], K: [N, B, T, D]
        # logits: [N, B, T] -- one scalar weight per block per token per batch
        logits = torch.einsum('d, nbtd -> nbt', self.pseudo_query, K)

        # Softmax over the block dimension (dim=0) -- normalized weights
        weights = torch.softmax(logits, dim=0)  # [N, B, T]

        # Weighted sum of block values
        h = torch.einsum('nbt, nbtd -> btd', weights, V)  # [B, T, D]

        return h
