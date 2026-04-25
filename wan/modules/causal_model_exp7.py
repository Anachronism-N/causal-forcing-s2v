"""
EXP-7: Deep Sink (Causal Forcing)

Training-free inference modification that uses a much larger sink window
(~50% of cache capacity) compared to the default 3-frame sink.

Rationale: With only 3 sink frames, the model quickly loses access to early
context. By keeping 10+ frames as sinks, the model retains a richer summary
of the video's beginning, improving temporal coherence in long generations.

Since a larger sink still suffers from temporal RoPE position mismatch after
eviction, this experiment combines Deep Sink with EXP-1's Sink RoPE
Re-alignment to keep the enlarged sink keys properly aligned.

This module is a thin wrapper around EXP-1 — the only difference is the
default sink_size (10 vs 3).
"""
from wan.modules.causal_model_exp1 import apply_exp1


def apply_exp7(model, sink_size=10, local_attn_size=24):
    """
    EXP-7: Deep Sink — same mechanism as EXP-1 but with a much larger sink_size.

    By default uses sink_size=10 (~50% of a 21-frame window), keeping more
    initial context alive throughout generation. RoPE re-alignment from EXP-1
    ensures the enlarged sink keys stay temporally coherent after eviction.

    Args:
        model: CausalWanModel instance (already loaded with weights)
        sink_size: number of frames to keep as sink (default 10)
        local_attn_size: local attention window in frames (default 12)
    """
    print(f"[EXP-7] Deep Sink: sink_size={sink_size}, local_attn_size={local_attn_size}")
    apply_exp1(model, sink_size=sink_size, local_attn_size=local_attn_size)
    print(f"[EXP-7] Applied Deep Sink (reuses EXP-1 Sink RoPE Re-alignment)")
