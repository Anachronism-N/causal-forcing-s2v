"""InfiniteTalk 模型的 WanDiffusionWrapper 兼容封装。

将 InfiniteTalk 的 WanModel（含音频 cross-attention）封装为与
WanDiffusionWrapper 相同的接口，使其可以作为 DMD 的 real_score 教师模型。
"""

import json
import os
import logging
import torch
import torch.nn as nn
from typing import Optional, List

from safetensors.torch import load_file
from utils.scheduler import FlowMatchScheduler

logger = logging.getLogger(__name__)


class InfiniteTalkWrapper(nn.Module):
    """将 InfiniteTalk 模型封装为与 WanDiffusionWrapper 兼容的接口。
    
    作为 DMD 的 real_score（教师模型）使用。
    先加载 Wan2.1-I2V-14B-480P 的 7 个 shard，再用 InfiniteTalk 权重覆盖。
    """

    def __init__(
        self,
        base_model_dir: str,
        infinitetalk_weight: str,
        timestep_shift: float = 5.0,
    ):
        super().__init__()

        from infinitetalk.multitalk_model import WanModel as MultiTalkWanModel

        config_path = os.path.join(base_model_dir, "config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"找不到模型配置: {config_path}")

        with open(config_path, "r") as f:
            wan_config = json.load(f)

        keys_to_remove = ["_class_name", "_diffusers_version", "_name_or_path"]
        for k in keys_to_remove:
            wan_config.pop(k, None)

        logger.info(f"[InfiniteTalk] 创建 MultiTalk WanModel: {wan_config}")

        self.model = MultiTalkWanModel(weight_init=False, **wan_config)

        # Load weights: base model shards + InfiniteTalk delta
        merged_state_dict = {}

        weight_files = sorted([
            os.path.join(base_model_dir, f)
            for f in os.listdir(base_model_dir)
            if f.endswith(".safetensors")
        ])
        logger.info(f"[InfiniteTalk] Loading {len(weight_files)} base model shards...")
        import time as _time
        _t0 = _time.time()
        for i, wf in enumerate(weight_files):
            _ts = _time.time()
            sd = load_file(wf)
            merged_state_dict.update(sd)
            _elapsed = _time.time() - _ts
            logger.info(f"  [{i+1}/{len(weight_files)}] {os.path.basename(wf)}: {len(sd)} keys, {_elapsed:.1f}s")
        logger.info(f"[InfiniteTalk] Base model loaded in {_time.time()-_t0:.1f}s")

        if os.path.exists(infinitetalk_weight):
            _ts = _time.time()
            it_sd = load_file(infinitetalk_weight)
            merged_state_dict.update(it_sd)
            logger.info(f"[InfiniteTalk] Audio weights loaded: {len(it_sd)} keys, {_time.time()-_ts:.1f}s")
        else:
            raise FileNotFoundError(f"InfiniteTalk weights not found: {infinitetalk_weight}")

        logger.info(f"[InfiniteTalk] Loading state dict ({len(merged_state_dict)} keys)...")
        _ts = _time.time()
        missing, unexpected = self.model.load_state_dict(merged_state_dict, strict=False)
        logger.info(f"[InfiniteTalk] State dict loaded in {_time.time()-_ts:.1f}s")
        if missing:
            logger.warning(f"[InfiniteTalk] Missing {len(missing)} keys: {missing[:5]}...")
        if unexpected:
            logger.warning(f"[InfiniteTalk] Unexpected {len(unexpected)} keys: {unexpected[:5]}...")

        self.model.eval().requires_grad_(False)

        self.uniform_timestep = True

        self.scheduler = FlowMatchScheduler(
            shift=timestep_shift, sigma_min=0.0, extra_one_step=True
        )
        self.scheduler.set_timesteps(1000, training=True)

        self.seq_len = 32760

        self.model.disable_teacache()

        logger.info("[InfiniteTalk] Teacher model initialized")

    def get_scheduler(self):
        return self.scheduler

    def enable_gradient_checkpointing(self):
        self.model.gradient_checkpointing = True

    def forward(
        self,
        noisy_image_or_video: torch.Tensor,
        conditional_dict: dict,
        timestep: torch.Tensor,
        kv_cache: Optional[dict] = None,
        crossattn_cache: Optional[dict] = None,
        current_start: Optional[int] = None,
        classify_mode: Optional[bool] = False,
        concat_time_embeddings: Optional[bool] = False,
        clean_x: Optional[torch.Tensor] = None,
        aug_t: Optional[torch.Tensor] = None,
        cache_start: Optional[int] = None,
    ) -> torch.Tensor:
        prompt_embeds = conditional_dict["prompt_embeds"]
        clip_fea = conditional_dict.get("clip_fea", None)
        y = conditional_dict.get("y", None)

        if self.uniform_timestep:
            input_timestep = timestep[:, 0]
        else:
            input_timestep = timestep

        i2v_kwargs = {}
        if clip_fea is not None:
            i2v_kwargs["clip_fea"] = clip_fea
        if y is not None:
            if isinstance(y, torch.Tensor):
                i2v_kwargs["y"] = [u for u in y]
            else:
                i2v_kwargs["y"] = y

        # Audio handling
        num_latent_frames = noisy_image_or_video.shape[1]
        num_video_frames = (num_latent_frames - 1) * 4 + 1
        audio_window = getattr(self.model, 'audio_window', 5)

        audio_emb_it = conditional_dict.get("audio_emb_it", None)
        if audio_emb_it is not None:
            i2v_kwargs["audio"] = audio_emb_it[:1]
        else:
            zero_audio = torch.zeros(
                1, num_video_frames, audio_window, 12, 768,
                device=noisy_image_or_video.device,
                dtype=noisy_image_or_video.dtype
            )
            i2v_kwargs["audio"] = zero_audio

        lat_h = noisy_image_or_video.shape[3]
        lat_w = noisy_image_or_video.shape[4]
        ref_target_masks = torch.ones(
            1, lat_h, lat_w,
            device=noisy_image_or_video.device,
            dtype=noisy_image_or_video.dtype
        )
        i2v_kwargs["ref_target_masks"] = ref_target_masks

        x_list = [noisy_image_or_video[i].permute(1, 0, 2, 3) for i in range(noisy_image_or_video.shape[0])]
        context_list = [prompt_embeds[i] for i in range(prompt_embeds.shape[0])]

        flow_pred = self.model(
            x_list,
            t=input_timestep,
            context=context_list,
            seq_len=self.seq_len,
            **i2v_kwargs
        )
        flow_pred = flow_pred.permute(0, 2, 1, 3, 4)

        x0_pred = self._convert_flow_pred_to_x0(
            flow_pred=flow_pred.flatten(0, 1),
            xt=noisy_image_or_video.flatten(0, 1),
            timestep=timestep.flatten(0, 1)
        ).unflatten(0, noisy_image_or_video.shape[:2])

        return flow_pred, x0_pred

    def _convert_flow_pred_to_x0(
        self,
        flow_pred: torch.Tensor,
        xt: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        sigma = timestep.float() / 1000.0
        sigma = sigma.view(-1, *([1] * (xt.dim() - 1)))
        x0 = xt - sigma * flow_pred
        return x0

    @staticmethod
    def _convert_x0_to_flow_pred(
        scheduler,
        x0_pred: torch.Tensor,
        xt: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        sigma = timestep.float() / 1000.0
        sigma = sigma.view(-1, *([1] * (xt.dim() - 1)))
        flow_pred = (xt - x0_pred) / sigma.clamp(min=1e-8)
        return flow_pred
