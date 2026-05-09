"""
Attention Pattern Diagnostic Dashboard for Causal Forcing I2V.

Supports three model types:
  1. Non-causal bidirectional models (Wan2.1-I2V-14B, Wan2.1-Fun-1.3B-InP)
  2. Causal models with stage3 checkpoint

Runs a single forward pass with analysis mode, collecting per-layer per-head
attention entropy, temporal decay curves, and cross-layer similarity.

All three models are I2V type and require:
  - clip_fea: real CLIP image features from a reference image
  - y: real VAE-encoded image latent + mask

Usage examples:
  # (A) Wan2.1-I2V-14B bidirectional baseline
  python scripts/attention_analysis.py \
      --model_dir wan_models/Wan2.1-I2V-14B-480P \
      --ref_image /path/to/reference.jpg \
      --output_dir outputs/attn_analysis_14B

  # (B) Wan2.1-Fun-1.3B-InP bidirectional baseline
  python scripts/attention_analysis.py \
      --model_dir wan_models/Wan2.1-Fun-1.3B-InP \
      --ref_image /path/to/reference.jpg \
      --output_dir outputs/attn_analysis_1.3B

  # (C) Stage3 causal checkpoint (1+4*5 = 21 frames)
  python scripts/attention_analysis.py \
      --model_dir wan_models/Wan2.1-Fun-1.3B-InP \
      --checkpoint_path /path/to/stage3/model.pt \
      --ref_image /path/to/reference.jpg \
      --causal --output_dir outputs/attn_analysis_stage3
"""

import argparse
import json
import math
import os
import sys

# Add project root to sys.path so 'wan' package is importable
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

import torch
import numpy as np

from wan.modules.attention_utils import (
    identify_lazy_heads,
    compute_cross_layer_similarity,
)


# ---- Visualization ----

def save_heatmap(data, title, xlabel, ylabel, output_path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(max(8, data.shape[1] * 0.5), max(6, data.shape[0] * 0.25)))
        im = ax.imshow(data, aspect='auto', cmap='viridis')
        ax.set_title(title, fontsize=14)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"  Saved: {output_path}")
    except ImportError:
        np.save(output_path.replace('.png', '.npy'), data)
        print(f"  [WARN] matplotlib not available, saved .npy instead")


def save_line_plot(data_dict, title, xlabel, ylabel, output_path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))
        for label, values in data_dict.items():
            ax.plot(values, label=label, alpha=0.7)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8, ncol=2)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"  Saved: {output_path}")
    except ImportError:
        pass


# ---- Model Loading ----

def load_noncausal_model(model_dir, device, dtype=torch.bfloat16):
    """Load a non-causal WanModel from pretrained directory."""
    from wan.modules.model import WanModel
    print(f"Loading non-causal WanModel from {model_dir}...")
    model = WanModel.from_pretrained(model_dir)
    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model


def load_causal_model(model_dir, checkpoint_path, device, dtype=torch.bfloat16):
    """Load a causal CausalWanModel + stage3 checkpoint."""
    from wan.modules.causal_model import CausalWanModel
    print(f"Loading CausalWanModel from {model_dir}...")
    model = CausalWanModel.from_pretrained(model_dir)

    if checkpoint_path:
        print(f"Loading stage3 checkpoint from {checkpoint_path}...")
        sd = torch.load(checkpoint_path, map_location="cpu")
        key = 'generator'
        if key not in sd:
            key = 'generator_ema' if 'generator_ema' in sd else None
        gen_sd = sd[key] if key else sd

        # Strip wrapper prefix if present
        fixed = {}
        for k, v in gen_sd.items():
            k_clean = k.replace("model._fsdp_wrapped_module.", "model.", 1)
            # Remove "model." prefix since we're loading into the model directly
            if k_clean.startswith("model."):
                k_clean = k_clean[len("model."):]
            fixed[k_clean] = v
        model.load_state_dict(fixed, strict=False)

    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model


# ---- Text Encoding ----

def encode_prompts(prompts, model_dir, device, dtype=torch.bfloat16):
    """Encode text prompts using the T5 encoder bundled with the model.

    Returns:
        list of [L, C] tensors (one per prompt), on the target device.
    """
    from utils.wan_wrapper import WanTextEncoder
    print("Loading text encoder...")
    text_encoder = WanTextEncoder()
    text_encoder = text_encoder.to(device=device, dtype=dtype)
    text_encoder.eval()

    all_embeds = []
    for prompt in prompts:
        with torch.no_grad():
            out = text_encoder([prompt])  # {"prompt_embeds": [1, L, C]}
            # Extract tensor list: model expects list of [L, C]
            embeds = [e for e in out["prompt_embeds"]]  # list of [L, C]
        all_embeds.append(embeds)

    # Offload to save memory
    text_encoder.cpu()
    torch.cuda.empty_cache()
    return all_embeds


# ---- I2V Condition Encoding ----

def load_reference_image(image_path, target_h=480, target_w=832):
    """Load a reference image and preprocess to [-1, 1] range.

    Returns:
        [1, 3, H, W] tensor on CPU, dtype float32
    """
    from torchvision import transforms
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((target_h, target_w), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),       # [0, 1]
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # [-1, 1]
    ])
    img_tensor = transform(img).unsqueeze(0)  # [1, 3, H, W]
    return img_tensor


def encode_i2v_conditions(ref_image, model_dir, num_frames, device, dtype=torch.bfloat16):
    """Encode a real reference image into clip_fea and y using CLIP and VAE encoders.

    This mirrors the encode_i2v_conditions in model/base.py but is standalone —
    only loads CLIP encoder and VAE, no training infrastructure.

    Args:
        ref_image: [1, 3, H, W] tensor, range [-1, 1]
        model_dir: path to model directory (contains CLIP weights and VAE)
        num_frames: number of latent frames
        device: torch device
        dtype: computation dtype

    Returns:
        clip_fea: [1, 257, 1280] — real CLIP visual features
        y: list of [20, F_lat, lat_h, lat_w] — real mask + VAE-encoded image latent
    """
    from utils.wan_wrapper import WanCLIPEncoder, WanVAEWrapper
    import torch.nn.functional as TF_func

    # --- Step 1: CLIP encoding ---
    print("  Loading CLIP encoder...")
    clip_encoder = WanCLIPEncoder(model_dir=model_dir)
    clip_encoder.eval()
    ref_on_device = ref_image.to(device=device, dtype=torch.float16)
    with torch.no_grad():
        clip_fea = clip_encoder(ref_on_device)  # [1, 257, 1280]
    clip_fea = clip_fea.to(dtype=dtype)
    # Offload CLIP
    del clip_encoder
    torch.cuda.empty_cache()

    # --- Step 2: VAE encoding to get image latent ---
    print("  Loading VAE encoder...")
    vae = WanVAEWrapper()
    vae = vae.to(device=device, dtype=dtype)
    vae.eval()

    _, _, H_pixel, W_pixel = ref_image.shape
    lat_h, lat_w = H_pixel // 8, W_pixel // 8
    F_pixel = (num_frames - 1) * 4 + 1  # pixel frames from latent frames

    # Construct video: first frame = reference image, rest = zeros
    video_frames = torch.zeros(3, F_pixel, H_pixel, W_pixel,
                                device=device, dtype=dtype)
    video_frames[:, 0] = ref_image[0].to(device=device, dtype=dtype)

    with torch.no_grad():
        scale = [vae.mean.to(device=device, dtype=dtype),
                 (1.0 / vae.std).to(device=device, dtype=dtype)]
        img_latent = vae.model.encode(
            video_frames.unsqueeze(0), scale
        ).float().squeeze(0)  # [16, F_lat, lat_h, lat_w]

    # --- Step 3: Construct mask (same as model/base.py) ---
    msk = torch.ones(1, F_pixel, lat_h, lat_w, device=device, dtype=dtype)
    msk[:, 1:] = 0
    msk = torch.concat([
        torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1),
        msk[:, 1:]
    ], dim=1)
    msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
    msk = msk.transpose(1, 2)[0]  # [4, F_lat, lat_h, lat_w]

    # y = concat(mask[4ch], latent[16ch]) = [20, F_lat, lat_h, lat_w]
    y = torch.concat([msk, img_latent.to(dtype=dtype)])

    # Offload VAE
    del vae
    torch.cuda.empty_cache()

    print(f"  clip_fea: {clip_fea.shape}, y: {y.shape}")
    return clip_fea, [y]


# ---- Single Forward Analysis ----

def run_single_forward_analysis(model, text_embeds, clip_fea, y, device,
                                 num_frames=21, is_causal=False):
    """
    Run a single forward pass through the model with random noise and
    collect attention stats. This does NOT run the full denoising loop —
    we only need one forward pass to capture the attention patterns.

    Args:
        model: WanModel or CausalWanModel (already on device)
        text_embeds: list of [L, C] tensors (text embeddings for one prompt)
        clip_fea: [1, 257, 1280] real CLIP features (or None for T2V)
        y: list of [20, F_lat, lat_h, lat_w] real image condition (or None for T2V)
        device: torch device
        num_frames: number of video frames (latent)
        is_causal: whether this is a CausalWanModel

    Returns:
        dict with 'entropy' and 'temporal_stats'
    """
    model.enable_analysis_mode()

    # Determine model dimensions from config
    patch_size = model.patch_size
    model_type = getattr(model, 'model_type', 't2v')
    lat_h, lat_w = 60, 104  # standard 480x832 / 8
    dtype = model.patch_embedding.weight.dtype

    # x is always 16-channel random noise (the noisy video latent)
    video_ch = 16
    x = [torch.randn(video_ch, num_frames, lat_h, lat_w,
                      device=device, dtype=dtype)]

    # Build I2V kwargs with real encoded conditions
    i2v_kwargs = {}
    if model_type == 'i2v':
        assert clip_fea is not None and y is not None, \
            "I2V model requires --ref_image to provide real clip_fea and y"
        i2v_kwargs['clip_fea'] = clip_fea.to(device=device, dtype=dtype)
        i2v_kwargs['y'] = [yi.to(device=device, dtype=dtype) for yi in y]

    # Sequence length
    F_pat = num_frames // patch_size[0]

    # Timestep (mid-range for representative attention patterns)
    # CausalWanModel._forward_train expects t shape [B, num_frames] (per-frame timesteps)
    # Non-causal WanModel expects t shape [B]
    if is_causal:
        t = torch.full((1, F_pat), 500, device=device, dtype=torch.long)
    else:
        t = torch.tensor([500], device=device, dtype=torch.long)
    H_pat = lat_h // patch_size[1]
    W_pat = lat_w // patch_size[2]
    seq_len = F_pat * H_pat * W_pat

    with torch.no_grad():
        if is_causal:
            # CausalWanModel: use _forward_train path (no kv_cache → training path)
            from wan.modules.causal_model import CausalWanModel
            model.block_mask = CausalWanModel._prepare_blockwise_causal_attn_mask(
                device=device,
                num_frames=F_pat,
                frame_seqlen=H_pat * W_pat,
                num_frame_per_block=1,
            )
            _ = model(x, t=t, context=text_embeds, seq_len=seq_len,
                      **i2v_kwargs)
            model.block_mask = None
        else:
            _ = model(x, t=t, context=text_embeds, seq_len=seq_len,
                      **i2v_kwargs)

    stats = model.collect_attention_stats()
    model.disable_analysis_mode()

    return stats


# ---- Report Generation ----

def generate_report(results, output_dir, model_name=""):
    """Generate all analysis outputs."""
    os.makedirs(output_dir, exist_ok=True)
    avg_entropy = results['avg_entropy']
    num_layers, num_heads = avg_entropy.shape

    print(f"\n{'='*60}")
    print(f"Model: {model_name} ({num_layers} layers x {num_heads} heads)")
    print(f"Analyzed {len(results['prompts'])} prompts")
    print(f"{'='*60}")

    # 1. Entropy heatmap
    print("\n[1/5] Entropy Heatmap")
    save_heatmap(
        avg_entropy.numpy(),
        title=f"Attention Entropy: {model_name}\n(higher = more uniform / 'lazy')",
        xlabel="Head Index", ylabel="Layer Index",
        output_path=os.path.join(output_dir, "entropy_heatmap.png"),
    )

    # 2. Lazy heads
    print("\n[2/5] Lazy Head Identification")
    lazy_heads = identify_lazy_heads(avg_entropy, method='zscore', threshold=1.5)
    print(f"  Found {len(lazy_heads)} anomalous heads:")
    for lh in lazy_heads[:15]:
        print(f"    Layer {lh['layer']:2d}, Head {lh['head']:2d}: "
              f"ent={lh['entropy']:.4f}, z={lh['z_score']:.2f}, type={lh['type']}")
    with open(os.path.join(output_dir, "lazy_heads.json"), 'w') as f:
        json.dump(lazy_heads, f, indent=2)

    # 3. Per-layer entropy curve
    print("\n[3/5] Layer Entropy Curve")
    layer_avg = avg_entropy.mean(dim=1).numpy()
    save_line_plot(
        {"Avg Entropy": layer_avg.tolist()},
        title=f"Average Attention Entropy per Layer: {model_name}",
        xlabel="Layer Index", ylabel="Entropy",
        output_path=os.path.join(output_dir, "layer_entropy_curve.png"),
    )

    # 4. Cross-layer similarity
    print("\n[4/5] Cross-Layer Similarity")
    layer_ents = [avg_entropy[l] for l in range(num_layers)]
    sim = compute_cross_layer_similarity(layer_ents)
    save_heatmap(
        sim.numpy(),
        title=f"Cross-Layer Similarity: {model_name}",
        xlabel="Layer", ylabel="Layer",
        output_path=os.path.join(output_dir, "cross_layer_similarity.png"),
    )

    # 5. Temporal decay
    print("\n[5/5] Temporal Attention Decay")
    last_temporal = results['temporal_stats'][-1]
    temporal_lines = {}
    for layer_idx, t_stats in enumerate(last_temporal):
        if t_stats is not None and t_stats.get('per_head_per_frame') is not None:
            per_head = t_stats['per_head_per_frame']
            avg_heads = per_head.mean(dim=0).cpu().numpy()
            if layer_idx % max(1, num_layers // 6) == 0:
                temporal_lines[f"Layer {layer_idx}"] = avg_heads.tolist()
    if temporal_lines:
        save_line_plot(
            temporal_lines,
            title=f"Temporal Attention Decay: {model_name}",
            xlabel="KV Frame Index", ylabel="Avg Attention Weight",
            output_path=os.path.join(output_dir, "temporal_decay_curves.png"),
        )

    # 6. Prompt sensitivity
    if len(results['per_prompt_entropy']) > 1:
        diffs = []
        for i in range(len(results['per_prompt_entropy'])):
            for j in range(i+1, len(results['per_prompt_entropy'])):
                d = (results['per_prompt_entropy'][i] - results['per_prompt_entropy'][j]).abs().mean().item()
                diffs.append(d)
        avg_diff = sum(diffs) / len(diffs)
        avg_ent = avg_entropy.mean().item()
        ratio = avg_diff / (avg_ent + 1e-8)
        print(f"\n  Prompt sensitivity: avg_entropy={avg_ent:.4f}, "
              f"cross-prompt_diff={avg_diff:.4f}, ratio={ratio:.4f}")
        print(f"  -> {'LOW (self-attn is prompt-agnostic)' if ratio < 0.05 else 'MODERATE'}")

    # 7. Full report
    report = {
        'model_name': model_name,
        'num_layers': num_layers,
        'num_heads': num_heads,
        'num_prompts': len(results['prompts']),
        'prompts': results['prompts'],
        'avg_entropy_per_layer': avg_entropy.mean(dim=1).tolist(),
        'avg_entropy_per_head': avg_entropy.mean(dim=0).tolist(),
        'global_avg_entropy': avg_entropy.mean().item(),
        'num_lazy_heads': len(lazy_heads),
        'lazy_heads': lazy_heads[:20],
    }
    if 'ref_image' in results:
        report['ref_image'] = results['ref_image']
    report_path = os.path.join(output_dir, "full_report.json")
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\n  Full report: {report_path}")
    print(f"\n{'='*60}\n")


# ---- Default prompts ----

DEFAULT_PROMPTS = [
    "A person walking slowly in a park with trees swaying in the wind.",
    "A cat sitting still on a windowsill watching rain fall outside.",
    "A fast car racing through city streets at night with neon lights.",
]


# ---- Main ----

def main():
    parser = argparse.ArgumentParser(
        description="Attention Pattern Diagnostic for Wan2.1 models")
    parser.add_argument("--model_dir", type=str, required=True,
                        help="Path to pretrained model directory (e.g. wan_models/Wan2.1-Fun-1.3B-InP)")
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Optional: stage3 checkpoint .pt file to load on top of base model")
    parser.add_argument("--causal", action="store_true",
                        help="Load as CausalWanModel (required for stage3 checkpoints)")
    parser.add_argument("--ref_image", type=str, required=True,
                        help="Path to reference image for I2V condition encoding (CLIP + VAE)")
    parser.add_argument("--output_dir", type=str, default="outputs/attention_analysis")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Single text prompt (alternative to --prompts_file)")
    parser.add_argument("--prompts_file", type=str, default=None,
                        help="JSON file with prompt list, or .txt file with one prompt")
    parser.add_argument("--num_frames", type=int, default=21,
                        help="Number of latent frames (default 21)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_name", type=str, default=None,
                        help="Friendly name for reports (auto-detected if not given)")
    args = parser.parse_args()

    from utils.misc import set_seed
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)

    # Auto-detect model name
    if args.model_name is None:
        args.model_name = os.path.basename(args.model_dir.rstrip('/'))
        if args.checkpoint_path:
            ckpt_name = os.path.basename(os.path.dirname(args.checkpoint_path))
            args.model_name = f"{args.model_name} ({ckpt_name})"

    # Load prompts
    if args.prompt:
        prompts = [args.prompt]
    elif args.prompts_file and os.path.exists(args.prompts_file):
        if args.prompts_file.endswith('.json'):
            with open(args.prompts_file) as f:
                prompts = json.load(f)
        else:
            with open(args.prompts_file) as f:
                prompts = [f.read().strip()]
    else:
        prompts = DEFAULT_PROMPTS
    print(f"Using {len(prompts)} prompts")

    # --- Encode I2V conditions from real reference image ---
    print(f"\nEncoding reference image: {args.ref_image}")
    ref_image = load_reference_image(args.ref_image)
    clip_fea, y = encode_i2v_conditions(
        ref_image, args.model_dir, args.num_frames, device)

    # --- Load model ---
    if args.causal:
        model = load_causal_model(args.model_dir, args.checkpoint_path, device)
    else:
        model = load_noncausal_model(args.model_dir, device)

    # --- Encode text prompts ---
    text_embeds_list = encode_prompts(prompts, args.model_dir, device)

    # --- Run analysis per prompt ---
    all_entropies = []
    all_temporal = []
    for idx, prompt in enumerate(prompts):
        print(f"\n[{idx+1}/{len(prompts)}] {prompt[:80]}...")
        stats = run_single_forward_analysis(
            model, text_embeds_list[idx], clip_fea, y, device,
            num_frames=args.num_frames, is_causal=args.causal,
        )
        all_entropies.append(stats['entropy'].cpu())
        all_temporal.append(stats['temporal_stats'])
        torch.cuda.empty_cache()

    avg_entropy = torch.stack(all_entropies).mean(dim=0)

    results = {
        'avg_entropy': avg_entropy,
        'per_prompt_entropy': all_entropies,
        'temporal_stats': all_temporal,
        'prompts': prompts,
        'ref_image': os.path.abspath(args.ref_image),
    }

    generate_report(results, args.output_dir, model_name=args.model_name)


if __name__ == "__main__":
    main()
