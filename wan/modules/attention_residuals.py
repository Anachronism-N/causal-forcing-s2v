"""
Attention Residuals (AttnRes) for lazy/collapsed heads.

Based on the Kimi AttnRes paper (arXiv:2603.15031): replaces collapsed attention
heads with a weighted combination of the same head position from preceding layers.

This module is completely self-contained and opt-in. When not enabled,
no model code paths are affected.

v2 improvements for DMD (few-step diffusion) models:
  - Soft blending: alpha * replacement + (1-alpha) * original, default alpha=0.3
  - Severity filter: only replace heads below a z-score threshold
  - Layer fraction cap: skip layers where too many heads are collapsed
  - Timestep gating: only apply at low-noise timesteps (t <= threshold)

Usage:
    from wan.modules.attention_residuals import AttentionResidualManager

    mgr = AttentionResidualManager.from_lazy_heads_json(
        "lazy_heads.json",
        alpha=0.3,
        min_zscore=-2.0,
        max_layer_fraction=0.34,
        min_timestep=500,
    )
    model.enable_attn_residuals(mgr)
    # ... run inference ...
    model.disable_attn_residuals()
"""

import json
import torch
from collections import defaultdict


class AttentionResidualManager:
    """
    Manages per-layer storage and lazy-head replacement logic.

    For each forward pass through the transformer blocks (layer 0 -> N-1),
    call in order:
        1. attn_out = mgr.apply(layer_idx, attn_out)   # replace lazy heads
        2. mgr.store(layer_idx, attn_out)               # save for future layers

    The manager keeps a ring buffer of the last `num_preceding_layers` layers'
    per-head outputs. When `apply` is called on a layer that contains lazy heads,
    it blends a uniform-weighted average of the same head position from the
    buffered preceding layers into the lazy head's output.
    """

    def __init__(self, lazy_heads_by_layer, num_preceding_layers=3,
                 alpha=0.3, min_timestep=500, num_heads=12):
        """
        Args:
            lazy_heads_by_layer: dict mapping layer_idx (int) to list of head
                indices (int) that are lazy/collapsed in that layer.
            num_preceding_layers: how many preceding layers to average over.
            alpha: blending weight for replacement. 0.0 = no change, 1.0 = full
                replacement. Default 0.3 for safe soft blending.
            min_timestep: only apply replacement when current timestep <= this
                value. At high-noise steps (t=1000, 750), the model's behavior
                is very different and replacement is harmful.
                Set to None or 9999 to always apply.
            num_heads: total number of attention heads per layer.
        """
        self.lazy_heads_by_layer = lazy_heads_by_layer
        self.num_preceding_layers = num_preceding_layers
        self.alpha = alpha
        self.min_timestep = min_timestep
        self.num_heads = num_heads

        # Current timestep — set externally before each forward pass
        self._current_timestep = None

        # Ring buffer: stores (layer_idx, attn_output_detached)
        self._buffer = []

        # Pre-compute which heads need to be stored at each layer
        self._heads_to_store = self._compute_heads_to_store()

    def _compute_heads_to_store(self):
        """Figure out which heads need storing at each layer."""
        heads_to_store = defaultdict(set)
        for target_layer, head_list in self.lazy_heads_by_layer.items():
            for src_layer in range(
                max(0, target_layer - self.num_preceding_layers), target_layer
            ):
                for h in head_list:
                    heads_to_store[src_layer].add(h)
        return dict(heads_to_store)

    def reset(self):
        """Clear buffer between forward passes."""
        self._buffer.clear()

    def set_timestep(self, timestep):
        """Set the current denoising timestep (called before each forward pass)."""
        if isinstance(timestep, torch.Tensor):
            self._current_timestep = timestep.flatten()[0].item()
        else:
            self._current_timestep = timestep

    def _should_apply(self):
        """Check if replacement should be applied at the current timestep."""
        if self.min_timestep is None:
            return True
        if self._current_timestep is None:
            # No timestep info available — apply conservatively
            return True
        return self._current_timestep <= self.min_timestep

    def store(self, layer_idx, attn_out):
        """
        Store relevant head outputs from this layer for future reference.

        Args:
            layer_idx: current layer index
            attn_out: attention output tensor [B, L, num_heads, head_dim]
        """
        heads_needed = self._heads_to_store.get(layer_idx)
        if heads_needed is None:
            return

        stored = {}
        for h in heads_needed:
            stored[h] = attn_out[:, :, h, :].detach()

        self._buffer.append((layer_idx, stored))

        max_keep = self.num_preceding_layers + 2
        if len(self._buffer) > max_keep:
            self._buffer = self._buffer[-max_keep:]

    def apply(self, layer_idx, attn_out):
        """
        Blend lazy heads in this layer with averaged prior-layer outputs.

        Args:
            layer_idx: current layer index
            attn_out: attention output [B, L, num_heads, head_dim]

        Returns:
            Modified attn_out (cloned only when needed)
        """
        lazy_heads = self.lazy_heads_by_layer.get(layer_idx)
        if lazy_heads is None or len(lazy_heads) == 0:
            return attn_out

        # Timestep gating: skip at high-noise steps
        if not self._should_apply():
            return attn_out

        # Collect preceding layers from buffer
        preceding = []
        min_layer = max(0, layer_idx - self.num_preceding_layers)
        for buf_layer, buf_heads in self._buffer:
            if min_layer <= buf_layer < layer_idx:
                preceding.append((buf_layer, buf_heads))

        if len(preceding) == 0:
            return attn_out

        modified = attn_out.clone()

        for h in lazy_heads:
            head_outputs = []
            for _, buf_heads in preceding:
                if h in buf_heads:
                    head_outputs.append(buf_heads[h])

            if len(head_outputs) == 0:
                continue

            # Uniform-weighted average of preceding layers
            avg = torch.stack(head_outputs, dim=0).mean(dim=0)  # [B, L, D]

            # Soft blending instead of hard replacement
            modified[:, :, h, :] = (
                (1.0 - self.alpha) * attn_out[:, :, h, :] + self.alpha * avg
            )

        return modified

    @classmethod
    def from_lazy_heads_json(cls, json_path, num_preceding_layers=3,
                             types=("collapsed",),
                             alpha=0.3,
                             min_zscore=None,
                             max_layer_fraction=None,
                             min_timestep=500,
                             num_heads=12):
        """
        Load lazy heads config from a diagnostic JSON file with filtering.

        Args:
            json_path: path to lazy_heads.json from attention analysis
            num_preceding_layers: number of preceding layers to average
            types: which types of lazy heads to include (default: collapsed only)
            alpha: blending weight (0=no change, 1=full replacement)
            min_zscore: only include heads with z_score <= this value.
                More negative = more collapsed = more confidently lazy.
                E.g., -2.0 keeps only the most severely collapsed heads.
                None = no filter (keep all).
            max_layer_fraction: skip layers where the fraction of collapsed
                heads exceeds this. E.g., 0.34 means if >4/12 heads are
                collapsed in a layer, skip that entire layer.
                None = no filter.
            min_timestep: only apply at timesteps <= this value.
                For DMD [1000,750,500,250], use 500 to skip the two
                highest-noise steps. None = always apply.
            num_heads: total heads per layer (for fraction calculation)

        Returns:
            AttentionResidualManager instance
        """
        with open(json_path) as f:
            heads_list = json.load(f)

        by_layer = defaultdict(list)
        for entry in heads_list:
            if entry.get("type", "collapsed") not in types:
                continue
            if min_zscore is not None and entry.get("z_score", 0) > min_zscore:
                continue
            by_layer[entry["layer"]].append(entry["head"])

        # Filter out layers with too many collapsed heads
        if max_layer_fraction is not None:
            max_heads = int(num_heads * max_layer_fraction)
            filtered = {}
            skipped_layers = []
            for layer, heads in by_layer.items():
                if len(heads) > max_heads:
                    skipped_layers.append((layer, len(heads)))
                else:
                    filtered[layer] = heads
            if skipped_layers:
                for layer, count in sorted(skipped_layers):
                    print(f"  [TF-1] Skipping layer {layer}: "
                          f"{count}/{num_heads} heads collapsed "
                          f"(> max_layer_fraction={max_layer_fraction})")
            by_layer = filtered

        return cls(dict(by_layer), num_preceding_layers=num_preceding_layers,
                   alpha=alpha, min_timestep=min_timestep, num_heads=num_heads)

    @classmethod
    def from_dict(cls, lazy_heads_by_layer, num_preceding_layers=3,
                  alpha=0.3, min_timestep=500, num_heads=12):
        """Create from a dict of {layer_idx: [head_indices]}."""
        return cls(lazy_heads_by_layer, num_preceding_layers=num_preceding_layers,
                   alpha=alpha, min_timestep=min_timestep, num_heads=num_heads)

    def summary(self):
        """Return a human-readable summary."""
        total = sum(len(v) for v in self.lazy_heads_by_layer.values())
        layers = sorted(self.lazy_heads_by_layer.keys())
        if not layers:
            return "AttentionResidualManager: 0 lazy heads (all filtered out)"
        return (
            f"AttentionResidualManager: {total} heads across "
            f"{len(layers)} layers ({layers[0]}-{layers[-1]}), "
            f"alpha={self.alpha}, min_timestep={self.min_timestep}, "
            f"averaging over {self.num_preceding_layers} preceding layers"
        )
