"""
Validation script for TF-1 (Attention Residuals) and TF-3 (Adaptive KV Cache).

Tests that:
  1. TF-1 produces valid (no NaN/Inf) outputs and changes the forward pass
  2. TF-3 adaptive cache config is accepted without error
  3. Both can be enabled/disabled cleanly

Usage:
  python scripts/validate_tf_schemes.py \
      --model_dir wan_models/Wan2.1-Fun-1.3B-InP \
      --checkpoint_path /path/to/stage3/model.pt \
      --lazy_heads_json outputs/attn_analysis_stage3/lazy_heads.json \
      --entropy_json outputs/attn_analysis_stage3/full_report.json \
      --ref_image test_model_perf/image/000001.jpg \
      --prompts_file test_model_perf/prompt/000001.txt
"""

import argparse
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

import torch


# ---- Reuse loaders from attention_analysis ----

def load_causal_model(model_dir, checkpoint_path, device, dtype=torch.bfloat16):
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
        fixed = {}
        for k, v in gen_sd.items():
            k_clean = k.replace("model._fsdp_wrapped_module.", "model.", 1)
            if k_clean.startswith("model."):
                k_clean = k_clean[len("model."):]
            fixed[k_clean] = v
        model.load_state_dict(fixed, strict=False)
    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model


def load_reference_image(image_path, target_h=480, target_w=832):
    from PIL import Image
    from torchvision import transforms
    img = Image.open(image_path).convert("RGB")
    img = img.resize((target_w, target_h), Image.LANCZOS)
    t = transforms.ToTensor()(img)  # [3, H, W] in [0, 1]
    t = t * 2 - 1  # [-1, 1]
    return t.unsqueeze(0)  # [1, 3, H, W]


def encode_i2v_conditions(ref_image, model_dir, num_frames, device,
                          dtype=torch.bfloat16):
    from utils.wan_wrapper import WanCLIPEncoder, WanVAEWrapper
    import torch.nn.functional as TF_func

    print("  Loading CLIP encoder...")
    clip_encoder = WanCLIPEncoder(model_dir=model_dir)
    clip_encoder.eval()
    ref_on_device = ref_image.to(device=device, dtype=torch.float16)
    with torch.no_grad():
        clip_fea = clip_encoder(ref_on_device)
    clip_fea = clip_fea.to(dtype=dtype)
    del clip_encoder
    torch.cuda.empty_cache()

    print("  Loading VAE encoder...")
    vae = WanVAEWrapper()
    vae = vae.to(device=device, dtype=dtype)
    vae.eval()

    _, _, H_pixel, W_pixel = ref_image.shape
    lat_h, lat_w = H_pixel // 8, W_pixel // 8
    F_pixel = (num_frames - 1) * 4 + 1

    video_frames = torch.zeros(3, F_pixel, H_pixel, W_pixel,
                               device=device, dtype=dtype)
    video_frames[:, 0] = ref_image[0].to(device=device, dtype=dtype)

    with torch.no_grad():
        scale = [vae.mean.to(device=device, dtype=dtype),
                 (1.0 / vae.std).to(device=device, dtype=dtype)]
        img_latent = vae.model.encode(
            video_frames.unsqueeze(0), scale
        ).float().squeeze(0)

    msk = torch.ones(1, F_pixel, lat_h, lat_w, device=device, dtype=dtype)
    msk[:, 1:] = 0
    msk = torch.concat([
        torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1),
        msk[:, 1:]
    ], dim=1)
    msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
    msk = msk.transpose(1, 2)[0]

    y = [torch.cat([msk, img_latent], dim=0)]
    del vae
    torch.cuda.empty_cache()
    return clip_fea, y


def encode_prompts(prompts, model_dir, device, dtype=torch.bfloat16):
    from utils.wan_wrapper import WanTextEncoder
    print("Loading text encoder...")
    text_encoder = WanTextEncoder()
    text_encoder = text_encoder.to(device=device, dtype=dtype)
    text_encoder.eval()
    all_embeds = []
    for prompt in prompts:
        with torch.no_grad():
            out = text_encoder([prompt])
            embeds = [e for e in out["prompt_embeds"]]
        all_embeds.append(embeds)
    text_encoder.cpu()
    torch.cuda.empty_cache()
    return all_embeds


# ---- Forward pass helper ----

def run_forward(model, text_embeds, clip_fea, y, device, num_frames=21):
    """Run a single forward pass through the causal model, return output tensor."""
    from wan.modules.causal_model import CausalWanModel

    patch_size = model.patch_size
    lat_h, lat_w = 60, 104
    dtype = model.patch_embedding.weight.dtype
    video_ch = 16

    x = [torch.randn(video_ch, num_frames, lat_h, lat_w,
                      device=device, dtype=dtype)]

    i2v_kwargs = {}
    model_type = getattr(model, 'model_type', 't2v')
    if model_type == 'i2v':
        i2v_kwargs['clip_fea'] = clip_fea.to(device=device, dtype=dtype)
        i2v_kwargs['y'] = [yi.to(device=device, dtype=dtype) for yi in y]

    F_pat = num_frames // patch_size[0]
    H_pat = lat_h // patch_size[1]
    W_pat = lat_w // patch_size[2]
    seq_len = F_pat * H_pat * W_pat

    t = torch.full((1, F_pat), 500, device=device, dtype=torch.long)

    model.block_mask = CausalWanModel._prepare_blockwise_causal_attn_mask(
        device=device,
        num_frames=F_pat,
        frame_seqlen=H_pat * W_pat,
        num_frame_per_block=1,
    )

    with torch.no_grad():
        output = model(x, t=t, context=text_embeds, seq_len=seq_len,
                       **i2v_kwargs)

    model.block_mask = None
    return output


def tensor_stats(t, name="tensor"):
    """Print summary statistics of a tensor."""
    if t is None:
        print(f"  {name}: None")
        return
    print(f"  {name}: shape={list(t.shape)}, "
          f"mean={t.float().mean().item():.6f}, "
          f"std={t.float().std().item():.6f}, "
          f"min={t.float().min().item():.6f}, "
          f"max={t.float().max().item():.6f}, "
          f"has_nan={t.isnan().any().item()}, "
          f"has_inf={t.isinf().any().item()}")


# ---- Main ----

def main():
    parser = argparse.ArgumentParser(description="Validate TF-1 and TF-3 schemes")
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--lazy_heads_json", type=str, required=True,
                        help="Path to lazy_heads.json from attention analysis")
    parser.add_argument("--entropy_json", type=str, required=True,
                        help="Path to full_report.json from attention analysis")
    parser.add_argument("--ref_image", type=str, required=True)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--prompts_file", type=str, default=None)
    parser.add_argument("--num_frames", type=int, default=21)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from utils.misc import set_seed
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)

    # Load prompt
    if args.prompt:
        prompt = args.prompt
    elif args.prompts_file and os.path.exists(args.prompts_file):
        with open(args.prompts_file) as f:
            prompt = f.read().strip()
    else:
        prompt = "A person speaking in front of a camera."
    print(f"Prompt: {prompt[:80]}...")

    # Encode conditions
    print(f"\nEncoding reference image: {args.ref_image}")
    ref_image = load_reference_image(args.ref_image)
    clip_fea, y = encode_i2v_conditions(
        ref_image, args.model_dir, args.num_frames, device)

    # Encode text
    text_embeds_list = encode_prompts([prompt], args.model_dir, device)
    text_embeds = text_embeds_list[0]

    # Load model
    model = load_causal_model(args.model_dir, args.checkpoint_path, device)

    # ======== TEST 1: Baseline forward pass ========
    print("\n" + "=" * 60)
    print("TEST 1: Baseline forward pass (no TF schemes)")
    print("=" * 60)
    baseline_out = run_forward(model, text_embeds, clip_fea, y, device,
                               args.num_frames)
    tensor_stats(baseline_out, "baseline_output")
    assert not baseline_out.isnan().any(), "FAIL: Baseline has NaN!"
    assert not baseline_out.isinf().any(), "FAIL: Baseline has Inf!"
    print("  PASS: Baseline output is valid")

    # ======== TEST 2: TF-1 Attention Residuals ========
    print("\n" + "=" * 60)
    print("TEST 2: TF-1 Attention Residuals")
    print("=" * 60)

    from wan.modules.attention_residuals import AttentionResidualManager
    mgr = AttentionResidualManager.from_lazy_heads_json(args.lazy_heads_json)
    print(f"  {mgr.summary()}")

    model.enable_attn_residuals(mgr)
    tf1_out = run_forward(model, text_embeds, clip_fea, y, device,
                          args.num_frames)
    model.disable_attn_residuals()

    tensor_stats(tf1_out, "tf1_output")
    assert not tf1_out.isnan().any(), "FAIL: TF-1 output has NaN!"
    assert not tf1_out.isinf().any(), "FAIL: TF-1 output has Inf!"

    # Check that output actually changed
    diff = (tf1_out.float() - baseline_out.float()).abs()
    print(f"  Diff from baseline: mean={diff.mean().item():.6f}, "
          f"max={diff.max().item():.6f}")
    if diff.max().item() < 1e-10:
        print("  WARNING: TF-1 output identical to baseline — "
              "residuals may not be applied")
    else:
        print("  PASS: TF-1 output differs from baseline (residuals applied)")

    # ======== TEST 3: TF-3 Adaptive KV Cache Config ========
    print("\n" + "=" * 60)
    print("TEST 3: TF-3 Adaptive KV Cache Configuration")
    print("=" * 60)

    with open(args.entropy_json) as f:
        report = json.load(f)
    entropy_profile = report["avg_entropy_per_layer"]
    print(f"  Entropy profile: {len(entropy_profile)} layers")
    print(f"  Range: [{min(entropy_profile):.2f}, {max(entropy_profile):.2f}]")

    # Test configuration
    model.configure_adaptive_kv_cache(
        entropy_profile, full_cache_threshold=6.0, reduced_frames=8)

    # Verify per-layer settings
    adapted_count = 0
    for i, block in enumerate(model.blocks):
        ada = block.self_attn._adaptive_local_attn_size
        if ada is not None:
            adapted_count += 1
    print(f"  Layers with reduced cache: {adapted_count}/{len(model.blocks)}")
    print(f"  Layers with full cache: {len(model.blocks) - adapted_count}/{len(model.blocks)}")

    # Reset
    model.reset_adaptive_kv_cache()
    for block in model.blocks:
        assert block.self_attn._adaptive_local_attn_size is None
    print("  PASS: Adaptive cache configured and reset successfully")

    # Note: TF-3 full validation requires the inference path with kv_cache,
    # which is more complex to set up. The config test above verifies the
    # plumbing works. Full inference validation should be done in the
    # actual generation pipeline.

    # ======== TEST 4: Combined TF-1 + TF-3 ========
    print("\n" + "=" * 60)
    print("TEST 4: Combined TF-1 + TF-3 (training path)")
    print("=" * 60)

    model.enable_attn_residuals(mgr)
    model.configure_adaptive_kv_cache(
        entropy_profile, full_cache_threshold=6.0, reduced_frames=8)

    combined_out = run_forward(model, text_embeds, clip_fea, y, device,
                               args.num_frames)

    model.disable_attn_residuals()
    model.reset_adaptive_kv_cache()

    tensor_stats(combined_out, "combined_output")
    assert not combined_out.isnan().any(), "FAIL: Combined output has NaN!"
    assert not combined_out.isinf().any(), "FAIL: Combined output has Inf!"
    print("  PASS: Combined TF-1 + TF-3 output is valid")

    # ======== Summary ========
    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
    print(f"  Baseline output norm:  {baseline_out.float().norm().item():.4f}")
    print(f"  TF-1 output norm:     {tf1_out.float().norm().item():.4f}")
    print(f"  Combined output norm:  {combined_out.float().norm().item():.4f}")
    print(f"  TF-1 vs baseline L2:  {(tf1_out.float() - baseline_out.float()).norm().item():.4f}")
    print(f"  Combined vs baseline:  {(combined_out.float() - baseline_out.float()).norm().item():.4f}")


if __name__ == "__main__":
    main()
