"""
Automated evaluation metrics for long video generation experiments.

Metrics (no ground truth required):
1. Temporal Consistency (TC): average SSIM between consecutive frames
2. CLIP-Text Score (CTS): average CLIP cosine similarity between frames and text prompt
3. Color Drift (CD): std of per-frame mean RGB over time (lower = less drift)
4. Motion Magnitude (MM): average optical flow magnitude between consecutive frames
5. Frame Quality Variance (FQV): std of per-frame CLIP-IQA scores (lower = more stable quality)

Usage:
    python eval_metrics.py --video_dir outputs/exp1_42f --prompt_dir /path/to/prompts
    python eval_metrics.py --video_dir outputs/exp1_42f outputs/baseline_sink_42f --prompt_dir /path/to/prompts --compare
"""

import argparse
import os
import glob
import json
import torch
import numpy as np
from pathlib import Path

# ──────────────────────── helpers ────────────────────────

def load_video_frames(video_path, max_frames=None):
    """Load video as numpy array [T, H, W, 3] uint8."""
    import decord
    decord.bridge.set_bridge("native")
    vr = decord.VideoReader(video_path)
    total = len(vr)
    if max_frames and total > max_frames:
        indices = np.linspace(0, total - 1, max_frames, dtype=int)
    else:
        indices = np.arange(total)
    frames = vr.get_batch(indices).asnumpy()  # [T, H, W, 3]
    return frames


def frames_to_tensor(frames, size=224):
    """Convert numpy frames to normalized torch tensor for CLIP."""
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                             (0.26862954, 0.26130258, 0.27577711)),
    ])
    tensors = []
    for f in frames:
        tensors.append(transform(f))
    return torch.stack(tensors)


# ──────────────────────── metric 1: temporal consistency ────────────────────────

def compute_temporal_consistency(frames):
    """
    Average SSIM between consecutive frames.
    frames: [T, H, W, 3] uint8 numpy array
    Returns: mean SSIM, list of per-pair SSIM values
    """
    from skimage.metrics import structural_similarity as ssim
    ssim_values = []
    for i in range(len(frames) - 1):
        val = ssim(frames[i], frames[i + 1], channel_axis=2, data_range=255)
        ssim_values.append(val)
    return float(np.mean(ssim_values)), ssim_values


# ──────────────────────── metric 2: CLIP-text score ────────────────────────

@torch.no_grad()
def compute_clip_text_score(frames, prompt, device="cuda"):
    """
    Average CLIP cosine similarity between sampled frames and text prompt.
    Samples up to 16 frames uniformly.
    """
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model.eval()

    # Sample frames
    n = min(16, len(frames))
    indices = np.linspace(0, len(frames) - 1, n, dtype=int)
    sampled = frames[indices]

    img_tensors = frames_to_tensor(sampled).to(device)
    text_tokens = tokenizer([prompt]).to(device)

    img_features = model.encode_image(img_tensors)
    text_features = model.encode_text(text_tokens)

    img_features = img_features / img_features.norm(dim=-1, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    similarities = (img_features @ text_features.T).squeeze(-1)  # [n]
    return float(similarities.mean().cpu()), similarities.cpu().tolist()


# ──────────────────────── metric 3: color drift ────────────────────────

def compute_color_drift(frames):
    """
    Measure color drift: std of per-frame mean RGB over time.
    Lower = more color-stable.
    frames: [T, H, W, 3] uint8
    Returns: scalar (mean of R/G/B stds), per-channel stds, per-frame means
    """
    # Per-frame mean color [T, 3]
    per_frame_mean = frames.astype(np.float32).mean(axis=(1, 2))  # [T, 3]
    # Std over time for each channel
    channel_stds = per_frame_mean.std(axis=0)  # [3]
    return float(channel_stds.mean()), channel_stds.tolist(), per_frame_mean.tolist()


# ──────────────────────── metric 4: motion magnitude ────────────────────────

def compute_motion_magnitude(frames):
    """
    Average optical flow magnitude between consecutive frames using Farneback.
    frames: [T, H, W, 3] uint8
    Returns: mean flow magnitude, list of per-pair magnitudes
    """
    import cv2
    magnitudes = []
    # Downsample for speed
    h, w = frames.shape[1], frames.shape[2]
    scale = min(1.0, 480.0 / max(h, w))
    new_h, new_w = int(h * scale), int(w * scale)

    prev_gray = cv2.cvtColor(cv2.resize(frames[0], (new_w, new_h)), cv2.COLOR_RGB2GRAY)
    for i in range(1, len(frames)):
        curr_gray = cv2.cvtColor(cv2.resize(frames[i], (new_w, new_h)), cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2).mean()
        magnitudes.append(float(mag))
        prev_gray = curr_gray
    return float(np.mean(magnitudes)), magnitudes


# ──────────────────────── metric 5: temporal quality stability ────────────────────────

@torch.no_grad()
def compute_quality_stability(frames, device="cuda"):
    """
    Measure quality consistency: compute CLIP image quality proxy per frame,
    report std (lower = more stable quality).
    Uses CLIP image self-similarity as a quality proxy.
    Samples up to 32 frames.
    """
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
    )
    model.eval()

    n = min(32, len(frames))
    indices = np.linspace(0, len(frames) - 1, n, dtype=int)
    sampled = frames[indices]

    img_tensors = frames_to_tensor(sampled).to(device)
    features = model.encode_image(img_tensors)
    features = features / features.norm(dim=-1, keepdim=True)

    # Per-frame quality proxy: norm of features (before normalization indicates richness)
    # Alternative: cosine sim with first frame as reference
    ref = features[0:1]
    sims = (features @ ref.T).squeeze(-1)  # [n]
    sims_list = sims.cpu().tolist()
    return float(np.std(sims_list)), sims_list


# ──────────────────────── main evaluation ────────────────────────

def evaluate_video(video_path, prompt=None, device="cuda"):
    """Run all metrics on a single video."""
    frames = load_video_frames(video_path)
    results = {"video": os.path.basename(video_path), "num_frames": len(frames)}

    # 1. Temporal consistency
    tc_mean, tc_vals = compute_temporal_consistency(frames)
    results["temporal_consistency"] = tc_mean
    results["tc_first_half"] = float(np.mean(tc_vals[:len(tc_vals)//2])) if len(tc_vals) > 1 else tc_mean
    results["tc_second_half"] = float(np.mean(tc_vals[len(tc_vals)//2:])) if len(tc_vals) > 1 else tc_mean

    # 2. Color drift
    cd_mean, cd_channels, _ = compute_color_drift(frames)
    results["color_drift"] = cd_mean
    results["color_drift_rgb"] = cd_channels

    # 3. Motion magnitude
    mm_mean, mm_vals = compute_motion_magnitude(frames)
    results["motion_magnitude"] = mm_mean
    results["motion_first_half"] = float(np.mean(mm_vals[:len(mm_vals)//2])) if len(mm_vals) > 1 else mm_mean
    results["motion_second_half"] = float(np.mean(mm_vals[len(mm_vals)//2:])) if len(mm_vals) > 1 else mm_mean

    # 4. CLIP-text score (if prompt available)
    if prompt:
        cts_mean, _ = compute_clip_text_score(frames, prompt, device=device)
        results["clip_text_score"] = cts_mean

    # 5. Quality stability
    qs_std, qs_vals = compute_quality_stability(frames, device=device)
    results["quality_stability_std"] = qs_std
    results["ref_similarity_trend"] = qs_vals

    return results


def evaluate_directory(video_dir, prompt_dir=None, device="cuda"):
    """Evaluate all videos in a directory."""
    video_files = sorted(glob.glob(os.path.join(video_dir, "*.mp4")))
    if not video_files:
        print(f"No .mp4 files found in {video_dir}")
        return []

    # Load prompts if available
    prompts = {}
    if prompt_dir:
        prompt_files = sorted(glob.glob(os.path.join(prompt_dir, "prompt", "*.txt")))
        for pf in prompt_files:
            idx = Path(pf).stem
            with open(pf, 'r') as f:
                prompts[idx] = f.read().strip()

    all_results = []
    for vf in video_files:
        print(f"  Evaluating: {os.path.basename(vf)}")
        # Try to match prompt by filename
        prompt = None
        if prompts:
            # Try to match by index in filename
            for idx, p in prompts.items():
                if idx in os.path.basename(vf):
                    prompt = p
                    break
            # Fallback: use first prompt
            if prompt is None and prompts:
                prompt = list(prompts.values())[0]

        try:
            result = evaluate_video(vf, prompt=prompt, device=device)
            all_results.append(result)
        except Exception as e:
            print(f"  ERROR evaluating {vf}: {e}")
            all_results.append({"video": os.path.basename(vf), "error": str(e)})

    return all_results


def summarize_results(results, label=""):
    """Print summary statistics for a set of video results."""
    valid = [r for r in results if "error" not in r]
    if not valid:
        print(f"  {label}: No valid results")
        return {}

    summary = {"label": label, "num_videos": len(valid)}
    for key in ["temporal_consistency", "tc_first_half", "tc_second_half",
                "color_drift", "motion_magnitude", "motion_first_half",
                "motion_second_half", "clip_text_score", "quality_stability_std"]:
        vals = [r[key] for r in valid if key in r]
        if vals:
            summary[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    return summary


def print_comparison_table(summaries):
    """Print a comparison table across experiments."""
    metrics = ["temporal_consistency", "tc_first_half", "tc_second_half",
               "color_drift", "motion_magnitude", "clip_text_score",
               "quality_stability_std"]
    metric_labels = ["TC (SSIM)", "TC 1st-half", "TC 2nd-half",
                     "Color Drift", "Motion Mag", "CLIP Score",
                     "Quality Std"]
    directions = ["↑", "↑", "↑", "↓", "—", "↑", "↓"]

    # Header
    header = f"{'Metric':<16} {'Dir':>3}"
    for s in summaries:
        header += f" | {s['label']:>18}"
    print(header)
    print("-" * len(header))

    for metric, label, direction in zip(metrics, metric_labels, directions):
        row = f"{label:<16} {direction:>3}"
        for s in summaries:
            if metric in s and isinstance(s[metric], dict):
                val = s[metric]["mean"]
                row += f" | {val:>18.4f}"
            else:
                row += f" | {'N/A':>18}"
        print(row)


# ──────────────────────── CLI ────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate long video generation quality")
    parser.add_argument("--video_dir", type=str, nargs="+", required=True,
                        help="One or more video directories to evaluate")
    parser.add_argument("--prompt_dir", type=str, default=None,
                        help="Path to test data (containing prompt/ subdirectory)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON file for detailed results")
    parser.add_argument("--compare", action="store_true",
                        help="Print comparison table across directories")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for CLIP computation")
    args = parser.parse_args()

    all_summaries = []
    all_detailed = {}

    for vdir in args.video_dir:
        label = os.path.basename(vdir.rstrip("/"))
        print(f"\n{'='*60}")
        print(f"Evaluating: {label} ({vdir})")
        print(f"{'='*60}")

        results = evaluate_directory(vdir, prompt_dir=args.prompt_dir, device=args.device)
        summary = summarize_results(results, label=label)
        all_summaries.append(summary)
        all_detailed[label] = results

        # Print per-video results
        for r in results:
            if "error" in r:
                print(f"  {r['video']}: ERROR - {r['error']}")
            else:
                tc = r.get("temporal_consistency", 0)
                cd = r.get("color_drift", 0)
                mm = r.get("motion_magnitude", 0)
                print(f"  {r['video']}: TC={tc:.4f} CD={cd:.2f} MM={mm:.2f}")

    if args.compare and len(all_summaries) > 1:
        print(f"\n{'='*60}")
        print("COMPARISON TABLE")
        print(f"{'='*60}")
        print_comparison_table(all_summaries)

    if args.output:
        output_data = {"summaries": all_summaries, "detailed": all_detailed}
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"\nDetailed results saved to: {args.output}")
