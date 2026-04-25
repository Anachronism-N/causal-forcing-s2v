import gc
import logging
import numpy as np
from utils.dataset import cycle
from utils.dataset import TextDataset
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from utils.misc import set_seed
import torch.distributed as dist
from omegaconf import OmegaConf
from model.dmd_s2v import DMD
import torch
import wandb
import time
import os


def debug_log(message, rank=None):
    resolved_rank = os.environ.get("RANK", "?") if rank is None else rank
    print(
        f"[{time.strftime('%F %T')}] [distillation pid={os.getpid()} rank={resolved_rank}] {message}",
        flush=True,
    )


class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed training environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.causal = config.causal
        self.disable_wandb = config.disable_wandb

        # use a random seed for the training
        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        if self.is_main_process and not self.disable_wandb:
            wandb.login(host=config.wandb_host, key=config.wandb_key)
            wandb.init(
                config=OmegaConf.to_container(config, resolve=True),
                name=config.config_name,
                mode="online",
                entity=config.wandb_entity,
                project=config.wandb_project,
                dir=config.wandb_save_dir
            )

        self.output_path = config.logdir

        # Step 2: Initialize the model and optimizer
        if config.distribution_loss == "dmd":
            self.model = DMD(config, device=self.device)
        else:
            raise ValueError("Invalid distribution matching loss")

        # Save pretrained model state_dicts to CPU
        self.fake_score_state_dict_cpu = self.model.fake_score.state_dict()

        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy,
            cpu_offload=False
        )

        # S2V: 在 FSDP 包装前保存教师模型的音频编码器引用
        # FSDP 包装后可能无法直接访问 WanS2VWrapper 的自定义方法
        self._teacher_encode_audio = None
        if hasattr(self.model.real_score, 'encode_audio'):
            self._teacher_encode_audio = self.model.real_score.encode_audio

        self.model.real_score = fsdp_wrap(
            self.model.real_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.real_score_fsdp_wrap_strategy,
            cpu_offload=False
        )

        self.model.fake_score = fsdp_wrap(
            self.model.fake_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.fake_score_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "fake_score_cpu_offload", False)
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", False)
        )

        # I2V: 将 CLIP 编码器移到 GPU（不需要训练，不需要 FSDP）
        if self.model.clip_encoder is not None:
            self.model.clip_encoder = self.model.clip_encoder.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

        # [EXP3] fake_score 随机扰动初始化：在 FSDP 包装后对 fake_score 添加随机扰动
        perturb_scale = getattr(config, 'exp_perturb_fake_score', 0.0)
        if perturb_scale > 0:
            debug_log(f"[EXP3] 对 fake_score 添加 {perturb_scale} 幅度的随机扰动...")
            with torch.no_grad():
                for name, param in self.model.fake_score.named_parameters():
                    if param.requires_grad:
                        noise = torch.randn_like(param) * perturb_scale * param.abs().mean().clamp(min=1e-8)
                        param.add_(noise)
            debug_log(f"[EXP3] fake_score 扰动完成")

        if not config.no_visualize or config.load_raw_video or getattr(config, 'i2v', False):
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters()
             if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        # Exp D: add feat_align_proj params to generator optimizer
        if hasattr(self.model, 'feat_align_proj'):
            self.model.feat_align_proj = self.model.feat_align_proj.to(
                device=self.device,
                dtype=torch.bfloat16 if config.mixed_precision else torch.float32
            )
            feat_proj_params = list(self.model.feat_align_proj.parameters())
            self.generator_optimizer.add_param_group({
                'params': feat_proj_params,
                'lr': config.lr
            })
            debug_log(f"[Exp D] feat_align_proj added to generator optimizer: "
                      f"{sum(p.numel() for p in feat_proj_params)} params")

        self.critic_optimizer = torch.optim.AdamW(
            [param for param in self.model.fake_score.parameters()
             if param.requires_grad],
            lr=config.lr_critic if hasattr(config, "lr_critic") else config.lr,
            betas=(config.beta1_critic, config.beta2_critic),
            weight_decay=config.weight_decay
        )

        # Step 3: Initialize the dataloader
        if getattr(config, 'use_audio', False):
            # S2V 模式：使用音频+参考图像数据集（JSONL 格式）
            data_config = getattr(config, 'data', None)
            if data_config is not None:
                from utils.dataset_s2v import TextVideoAudioPairDataset
                dataset = TextVideoAudioPairDataset(
                    path=data_config.get('path', getattr(config, 'data_path', '')),
                    wav2vec_path=data_config.get('wav2vec_path', getattr(config, 'wav2vec_path', 'facebook/wav2vec2-base-960h')),
                    target_area=data_config.get('target_area', [832, 480]),
                    teacher_len=data_config.get('teacher_len', 21),
                    fps=data_config.get('fps', 16),
                    audio_drop_ratio=data_config.get('audio_drop_ratio', 0.1),
                )
            else:
                from utils.dataset_s2v import TextVideoAudioPairDataset
                dataset = TextVideoAudioPairDataset(
                    path=getattr(config, 'data_path', ''),
                    wav2vec_path=getattr(config, 'wav2vec_path', 'facebook/wav2vec2-base-960h'),
                    teacher_len=21,
                    fps=16,
                )
        elif getattr(config, 'i2v', False):
            # I2V 模式：需要参考图像，使用 LatentLMDB 或 TextImagePair 数据集
            from utils.dataset import LatentLMDBDataset
            dataset = LatentLMDBDataset(config.data_path)
        else:
            dataset = TextDataset(config.data_path)
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, shuffle=True, drop_last=True)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=8)

        if dist.get_rank() == 0:
            print("DATASET SIZE %d" % len(dataset))
        self.dataloader = cycle(dataloader)

        ##############################################################################################################
        # 6. Set up EMA parameter containers
        rename_param = (
            lambda name: name.replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", "")
        )
        self.name_to_trainable_params = {}
        for n, p in self.model.generator.named_parameters():
            if not p.requires_grad:
                continue

            renamed_n = rename_param(n)
            self.name_to_trainable_params[renamed_n] = p
        ema_weight = config.ema_weight
        self.generator_ema = None
        if (ema_weight is not None) and (ema_weight > 0.0):
            print(f"Setting up EMA with weight {ema_weight}")
            self.generator_ema = EMA_FSDP(self.model.generator, decay=ema_weight)

        ##############################################################################################################
        # 7. (If resuming) Load the model and optimizer, lr_scheduler, ema's statedicts
        if getattr(config, "generator_ckpt", False):
            print(f"Loading pretrained generator from {config.generator_ckpt}")
            state_dict = torch.load(config.generator_ckpt, map_location="cpu")
            if "generator" in state_dict:
                state_dict = state_dict["generator"]
                fixed = {}
                for k, v in state_dict.items():
                    if k.startswith("model._fsdp_wrapped_module."):
                        k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                    fixed[k] = v
                state_dict = fixed
            elif "model" in state_dict:
                state_dict = state_dict["model"]
            elif "generator_ema" in state_dict:
                gen_sd = state_dict["generator_ema"]
                fixed = {}
                for k, v in gen_sd.items():
                    if k.startswith("model._fsdp_wrapped_module."):
                        k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                    fixed[k] = v
                state_dict = fixed
            # S2V: 加载 Stage 3 权重时允许缺少音频模块（strict=False）
            use_audio = getattr(config, 'use_audio', False)
            missing, unexpected = self.model.generator.load_state_dict(
                state_dict, strict=not use_audio
            )
            if use_audio and missing:
                print(f"[S2V] Generator 加载时缺少的 keys（音频模块将随机初始化）: {missing}")
            if unexpected:
                print(f"[S2V] Generator 加载时多余的 keys: {unexpected}")

            # S2V: 从 InfiniteTalk 权重初始化 AudioProjModel
            # AudioProjModel 的维度与模型主维度无关（output_dim=768, context_tokens=32），
            # 因此 1.3B/14B 学生模型都可以直接加载 InfiniteTalk 的 audio_proj 权重
            if use_audio and missing:
                infinitetalk_weight = getattr(config, 'infinitetalk_weight', None)
                if infinitetalk_weight and os.path.exists(infinitetalk_weight):
                    from safetensors.torch import load_file as safe_load_file
                    it_sd = safe_load_file(infinitetalk_weight)
                    gen_model = self.model.generator.model

                    # 收集所有可从 InfiniteTalk 加载的音频相关 key
                    audio_sd = {}
                    skipped_keys = []
                    student_dim = getattr(gen_model, 'dim', None)
                    it_dim = 5120  # InfiniteTalk 14B 的 dim

                    for k, v in it_sd.items():
                        # audio_proj: 维度与主模型 dim 无关，1.3B/14B 均可加载
                        if k.startswith('audio_proj.'):
                            audio_sd[k] = v
                        # audio_cross_attn + norm_x: 仅当学生 dim == InfiniteTalk dim (5120) 时可加载
                        elif ('audio_cross_attn' in k or 'norm_x' in k) and k.startswith('blocks.'):
                            if student_dim == it_dim:
                                # InfiniteTalk 40 层，学生可能只有 30 层 — 只加载学生存在的层
                                block_idx = int(k.split('.')[1])
                                num_student_blocks = len(gen_model.blocks) if hasattr(gen_model, 'blocks') else 0
                                if block_idx < num_student_blocks:
                                    audio_sd[k] = v
                                else:
                                    skipped_keys.append(k)
                            else:
                                skipped_keys.append(k)

                    if audio_sd:
                        ld_missing, ld_unexpected = gen_model.load_state_dict(
                            audio_sd, strict=False
                        )
                        # 统计实际加载的音频 key（排除 ld_missing 中属于 audio_sd 的）
                        actually_loaded = [k for k in audio_sd if k not in ld_missing]
                        n_proj = sum(1 for k in actually_loaded if 'audio_proj' in k)
                        n_attn = sum(1 for k in actually_loaded if 'audio_cross_attn' in k)
                        n_norm = sum(1 for k in actually_loaded if 'norm_x' in k)
                        print(f"[S2V] 从 InfiniteTalk 加载音频权重: "
                              f"audio_proj={n_proj}, audio_cross_attn={n_attn}, norm_x={n_norm}, "
                              f"共 {len(actually_loaded)} keys")
                        # 报告未能加载的音频 key
                        real_missing = [k for k in ld_missing if any(
                            t in k for t in ('audio_proj', 'audio_cross_attn', 'norm_x'))]
                        if real_missing:
                            print(f"[S2V] 音频权重仍缺少: {real_missing}")

                    if student_dim != it_dim:
                        print(f"[S2V] 学生模型 dim={student_dim} != InfiniteTalk dim={it_dim}，"
                              f"audio_cross_attn/norm_x 权重无法加载（维度不匹配），保持随机初始化")
                    if skipped_keys:
                        print(f"[S2V] 跳过 {len(skipped_keys)} 个 InfiniteTalk keys（维度不匹配或超出学生层数）")
                else:
                    print(f"[S2V] 未找到 InfiniteTalk 权重文件，音频模块保持随机初始化")

        ##############################################################################################################

        # Let's delete EMA params for early steps to save some computes at training and inference
        if self.step < config.ema_start_step:
            self.generator_ema = None

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)
        self.max_iters = int(config.max_iters) if getattr(config, "max_iters", None) is not None else None
        self.previous_time = None

        # ===== 模型初始化摘要 =====
        if self.is_main_process:
            self._print_model_summary()

    def _print_model_summary(self):
        """打印模型初始化摘要，便于确认配置正确。"""
        def _count_params(model, trainable_only=False):
            if trainable_only:
                return sum(p.numel() for p in model.parameters() if p.requires_grad)
            return sum(p.numel() for p in model.parameters())

        debug_log("="*70)
        debug_log("S2V Stage 4 Model Summary")
        debug_log("="*70)
        gen_total = _count_params(self.model.generator)
        gen_train = _count_params(self.model.generator, trainable_only=True)
        debug_log(f"Generator:    {gen_total/1e6:.1f}M total, {gen_train/1e6:.1f}M trainable")

        real_total = _count_params(self.model.real_score)
        real_train = _count_params(self.model.real_score, trainable_only=True)
        debug_log(f"Real Score:   {real_total/1e6:.1f}M total, {real_train/1e6:.1f}M trainable (should be 0)")

        fake_total = _count_params(self.model.fake_score)
        fake_train = _count_params(self.model.fake_score, trainable_only=True)
        debug_log(f"Fake Score:   {fake_total/1e6:.1f}M total, {fake_train/1e6:.1f}M trainable")

        debug_log(f"Text Encoder: {_count_params(self.model.text_encoder)/1e6:.1f}M (frozen)")
        if self.model.clip_encoder is not None:
            debug_log(f"CLIP Encoder: {_count_params(self.model.clip_encoder)/1e6:.1f}M (frozen)")

        use_audio = getattr(self.config, 'use_audio', False)
        debug_log(f"use_audio={use_audio}")
        if use_audio:
            gen_model = self.model.generator.model
            if hasattr(gen_model, 'audio_proj'):
                ap = _count_params(gen_model.audio_proj)
                debug_log(f"  Generator audio_proj: {ap/1e6:.2f}M")
            aca_count = sum(1 for n, _ in gen_model.named_modules() if 'audio_cross_attn' in n)
            debug_log(f"  Generator audio_cross_attn blocks: {aca_count}")
            if self.model.audio_encoder is not None:
                debug_log(f"  Audio Encoder (wav2vec2): {_count_params(self.model.audio_encoder)/1e6:.1f}M (frozen)")

        debug_log(f"EMA: weight={self.config.ema_weight}, start_step={self.config.ema_start_step}")
        debug_log(f"LR: generator={self.config.lr}, critic={getattr(self.config, 'lr_critic', 'N/A')}")
        debug_log(f"Max iters: {self.max_iters}")

        # GPU 显存
        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            debug_log(f"GPU Memory: allocated={alloc:.2f}GB, reserved={reserved:.2f}GB")
        debug_log("="*70)

    def save(self):
        print("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(
            self.model.generator)
        critic_state_dict = fsdp_state_dict(
            self.model.fake_score)

        # 始终保存 generator 原始权重
        state_dict = {
            "generator": generator_state_dict,
        }
        # 如果 EMA 已初始化，同时保存 EMA 权重
        if self.generator_ema is not None and self.config.ema_start_step < self.step:
            state_dict["generator_ema"] = self.generator_ema.state_dict()
            debug_log(f"step={self.step} | SAVE | 同时保存 generator + generator_ema")
        else:
            debug_log(f"step={self.step} | SAVE | 仅保存 generator（EMA 未初始化或未达到 ema_start_step）")

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))

    def save_critic(self):
        print("Start gathering distributed model states...")
        
        critic_state_dict = fsdp_state_dict(
            self.model.fake_score)

        
        state_dict = critic_state_dict

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))
            
    @torch.no_grad()
    def _convert_audio_to_infinitetalk_format(self, audio_emb):
        """将 dataset 输出的音频转换为 InfiniteTalk 教师模型期望的格式。
        
        InfiniteTalk 期望: [num_humans, F_video, window_size, 12, 768]
        其中 F_video = 像素帧数，window_size = audio_window = 5
        
        Dataset 输出: [B, T_audio, 12, 768]
        其中 T_audio = 1 + 4*(N_t-1)，N_t = latent 帧数
        
        转换逻辑：
        1. 将 T_audio 个音频帧视为像素帧级别的音频（每个 latent 帧对应 4 个像素帧）
        2. 首帧对应 1 个音频帧，后续每个 latent 帧对应 4 个音频帧
        3. 总像素帧数 F_video = 1 + 4*(N_t-1) = T_audio
        4. 为每个像素帧构造 window_size=5 的滑动窗口
        
        Args:
            audio_emb: [B, T_audio, 12, 768]
        
        Returns:
            audio_it: [B, F_video, window_size, 12, 768]
        """
        B, T_audio, blocks, channels = audio_emb.shape
        audio_window = 5
        F_video = T_audio  # 像素帧数 = T_audio
        
        # 为每个像素帧构造 window_size=5 的滑动窗口
        # 使用 padding 处理边界
        half_window = audio_window // 2  # 2
        
        # 在时间维度上 pad（前后各 half_window 帧）
        audio_padded = torch.nn.functional.pad(
            audio_emb, (0, 0, 0, 0, half_window, half_window), mode='constant', value=0
        )  # [B, T_audio + 2*half_window, 12, 768]
        
        # 使用 unfold 构造滑动窗口
        # audio_padded: [B, T_padded, 12, 768]
        # unfold(dim=1, size=audio_window, step=1) -> [B, F_video, 12, 768, audio_window]
        audio_windows = audio_padded.unfold(1, audio_window, 1)
        # [B, F_video, 12, 768, audio_window] -> [B, F_video, audio_window, 12, 768]
        audio_windows = audio_windows.permute(0, 1, 4, 2, 3)
        
        return audio_windows

    @torch.no_grad()
    def _build_audio_windows(self, audio_emb, audio_window=5):
        """将 wav2vec2 hidden states 构建为滑动窗口格式（纯张量操作，不含可学习参数）。
        
        Args:
            audio_emb: [B, T_audio, 12, 768]
                T_audio = 1 + 4 * (num_latent_frames - 1)
            audio_window: 滑动窗口大小（默认 5，对齐 InfiniteTalk）
        
        Returns:
            first_frame_padded: [B, 1, audio_window, 12, 768]
            latter_windows: [B, N_t-1, seq_len_vf, 12, 768]
        """
        B, T_audio, blocks, channels = audio_emb.shape
        vae_scale = 4  # VAE 时间下采样倍率
        
        # 音频帧格式: 首帧 1 个 + 后续每个 latent 帧 4 个
        # T_audio = 1 + 4 * (N_t - 1)
        first_frame_audio = audio_emb[:, :1, :, :]  # [B, 1, blocks, channels]
        latter_frame_audio = audio_emb[:, 1:, :, :]  # [B, 4*(N_t-1), blocks, channels]
        
        N_t_minus_1 = latter_frame_audio.shape[1] // vae_scale
        
        # 后续帧 reshape: [B, N_t-1, vae_scale, blocks, channels]
        latter_frame_audio = latter_frame_audio.view(B, N_t_minus_1, vae_scale, blocks, channels)
        
        # 构造首帧的滑动窗口
        # 首帧窗口大小 = audio_window (5)，首帧只有 1 个音频帧，需要 padding
        middle_index = audio_window // 2  # 2
        
        first_frame_padded = torch.zeros(
            B, 1, audio_window, blocks, channels,
            device=audio_emb.device, dtype=audio_emb.dtype)
        first_frame_padded[:, :, middle_index:middle_index+1, :, :] = first_frame_audio.unsqueeze(2)
        
        # 后续帧的滑动窗口
        # 窗口大小 = audio_window + vae_scale - 1 = 8
        seq_len_vf = audio_window + vae_scale - 1  # 8
        
        latter_windows = torch.zeros(
            B, N_t_minus_1, seq_len_vf, blocks, channels,
            device=audio_emb.device, dtype=audio_emb.dtype)
        
        # 将 vae_scale 个音频帧放在窗口中间
        start_pos = (seq_len_vf - vae_scale) // 2  # (8-4)//2 = 2
        latter_windows[:, :, start_pos:start_pos + vae_scale, :, :] = latter_frame_audio
        
        # 填充相邻帧的音频（滑动窗口上下文）
        for t_idx in range(N_t_minus_1):
            # 前面的 padding: 从前一个 latent 帧借用
            if t_idx > 0:
                prev_audio = latter_frame_audio[:, t_idx - 1, -start_pos:, :, :]
                latter_windows[:, t_idx, :start_pos, :, :] = prev_audio
            elif first_frame_audio.shape[1] > 0:
                # 第一个后续帧，从首帧借用
                latter_windows[:, t_idx, start_pos - 1:start_pos, :, :] = first_frame_audio
            
            # 后面的 padding: 从下一个 latent 帧借用
            remaining = seq_len_vf - start_pos - vae_scale
            if remaining > 0 and t_idx < N_t_minus_1 - 1:
                next_audio = latter_frame_audio[:, t_idx + 1, :remaining, :, :]
                latter_windows[:, t_idx, start_pos + vae_scale:start_pos + vae_scale + remaining, :, :] = next_audio
        
        return first_frame_padded, latter_windows

    def _convert_audio_to_proj_tokens(self, audio_emb):
        """将 wav2vec2 hidden states 转换为 AudioProjModel 的 cross-attention tokens。
        
        注意：此函数需要梯度（AudioProjModel 参数需要被训练），
        滑动窗口构建在 _build_audio_windows 中用 no_grad 完成。
        
        Args:
            audio_emb: [B, T_audio, 12, 768]
        
        Returns:
            audio_proj_tokens: [B, N_t, context_tokens, output_dim]
        """
        B, T_audio, blocks, channels = audio_emb.shape
        
        # 获取学生模型的 AudioProjModel（通过 FSDP 包装后需要特殊访问）
        generator = self.model.generator
        if hasattr(generator, '_fsdp_wrapped_module'):
            model = generator._fsdp_wrapped_module.model
        elif hasattr(generator, 'model'):
            model = generator.model
        else:
            model = generator
        
        if hasattr(model, '_fsdp_wrapped_module'):
            model = model._fsdp_wrapped_module
        
        audio_proj = model.audio_proj
        audio_window = audio_proj.seq_len  # 5
        
        # Step 1: 构建滑动窗口（no_grad，纯张量操作）
        first_frame_padded, latter_windows = self._build_audio_windows(audio_emb, audio_window)
        
        # Step 2: 通过 AudioProjModel 投影（需要梯度，audio_proj 参数在此更新）
        audio_proj_tokens = audio_proj(first_frame_padded, latter_windows)
        # audio_proj_tokens: [B, N_t, context_tokens, output_dim]
        
        return audio_proj_tokens

    def fwdbwd_one_step(self, batch, train_generator, clean_latent=None):
        self.model.eval()  # prevent any randomness (e.g. dropout)
        step_t0 = time.time()

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        # === 训练日志：batch 内容 ===
        if self.is_main_process and self.step % 50 == 0:
            batch_keys = list(batch.keys())
            debug_log(f"step={self.step} | BATCH | keys={batch_keys} | "
                      f"mode={'GEN' if train_generator else 'CRITIC'}")
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    debug_log(f"  {k}: shape={list(v.shape)}, dtype={v.dtype}")
                elif isinstance(v, list) and len(v) > 0:
                    debug_log(f"  {k}: list[{len(v)}], first={type(v[0]).__name__}")

        # Step 1: Get the next batch of text prompts
        text_prompts = batch["prompts"]
        if self.config.i2v:
            # I2V 模式：从 clean_latent 获取首帧作为 initial_latent
            clean_latent_for_init = batch.get("clean_latent", None)
            if clean_latent_for_init is not None:
                clean_latent_for_init = clean_latent_for_init.to(
                    device=self.device, dtype=self.dtype)
                image_latent = clean_latent_for_init[:, 0:1, ]
            else:
                image_latent = None
        else:
            image_latent = None

        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size

        # 初始化音频相关变量（use_audio=False 时不影响后续逻辑）
        audio_emb_raw = None

        # Step 2: Extract the conditional infos
        audio_only_cfg = getattr(self.config, 'audio_only_cfg', False)
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts)

            if audio_only_cfg:
                # audio_only_cfg 模式：unconditional 保留真实文本，只 drop 音频
                # 不缓存，因为每个 batch 的文本可能不同
                unconditional_dict = {k: v.clone().detach()
                                      for k, v in conditional_dict.items()}
            elif not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach()
                                      for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict  # cache the unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict

            # Exp G: Cache negative_prompt embeddings for dual-CFG
            # When audio_only_cfg=True, unconditional_dict has real text, but
            # dual-CFG needs negative_prompt text separately for pred_no_text
            self._negative_prompt_embeds = None
            if getattr(self.config, 'teacher_dual_cfg', False):
                if not hasattr(self, '_cached_neg_prompt_embeds'):
                    neg_dict = self.model.text_encoder(
                        text_prompts=[self.config.negative_prompt] * batch_size)
                    self._cached_neg_prompt_embeds = neg_dict['prompt_embeds'].detach()
                self._negative_prompt_embeds = self._cached_neg_prompt_embeds

            # I2V: 编码 CLIP 特征并构造 y (image latent + mask)
            if self.config.i2v and self.model.clip_encoder is not None:
                # 从 batch 中获取参考图像
                ref_image = batch.get("image", None)
                # S2V 模式：从 ref_pixel_values 获取参考图像
                if ref_image is None:
                    ref_pixel_values = batch.get("ref_pixel_values", None)
                    if ref_pixel_values is not None:
                        # ref_pixel_values: [B, 3, 1, H, W] -> [B, 3, H, W]
                        ref_image = ref_pixel_values.squeeze(2) if ref_pixel_values.dim() == 5 else ref_pixel_values
                        ref_image = ref_image.to(device=self.device, dtype=self.dtype)
                else:
                    ref_image = ref_image.to(device=self.device, dtype=self.dtype)
                if ref_image is None and clean_latent_for_init is not None:
                    # 没有原始图像时，从 clean_latent 首帧解码获取
                    first_frame_latent = clean_latent_for_init[:, 0:1]  # [B, 1, C, H, W]
                    first_frame_pixel = self.model.vae.decode_to_pixel(
                        first_frame_latent).to(self.dtype)  # [B, 1, 3, H, W]
                    ref_image = first_frame_pixel[:, 0]  # [B, 3, H, W]
                
                if ref_image is not None:
                    clip_fea, y_list = self.model.encode_i2v_conditions(
                        ref_image=ref_image,
                        image_or_video_shape=image_or_video_shape,
                        batch_size=batch_size
                    )
                    conditional_dict["clip_fea"] = clip_fea
                    conditional_dict["y"] = y_list
                    unconditional_dict["clip_fea"] = clip_fea
                    unconditional_dict["y"] = y_list

                    # S2V: 为教师模型准备 ref_latents [C, 1, lat_h, lat_w] per sample
                    # 教师模型 WanModel_S2V 需要参考图像的 VAE latent
                    if getattr(self.config, 'use_audio', False):
                        lat_h, lat_w = image_or_video_shape[3], image_or_video_shape[4]
                        H_pixel, W_pixel = lat_h * 8, lat_w * 8
                        ref_resized = torch.nn.functional.interpolate(
                            ref_image, size=(H_pixel, W_pixel), mode='bicubic')
                        # [B, 3, H, W] -> [B, 3, 1, H, W] -> VAE encode_to_latent -> [B, 1, 16, lat_h, lat_w]
                        ref_videos = ref_resized.unsqueeze(2)  # [B, 3, 1, H, W]
                        ref_latents = self.model.vae.encode_to_latent(ref_videos)  # [B, 1, 16, lat_h, lat_w]
                        # 转为 list of [16, 1, lat_h, lat_w]
                        ref_latents_list = [ref_latents[b].permute(1, 0, 2, 3) for b in range(batch_size)]
                        conditional_dict["ref_latents"] = ref_latents_list
                        unconditional_dict["ref_latents"] = ref_latents_list

            # S2V: 为教师模型 (InfiniteTalk) 准备 audio_emb_it（no_grad，纯张量操作）
            if getattr(self.config, 'use_audio', False):
                audio_emb_raw = batch.get("audio_emb", None)
                if audio_emb_raw is not None:
                    audio_emb_raw = audio_emb_raw.to(device=self.device, dtype=self.dtype)
                    try:
                        audio_emb_it = self._convert_audio_to_infinitetalk_format(audio_emb_raw)
                        conditional_dict["audio_emb_it"] = audio_emb_it
                        unconditional_dict["audio_emb_it"] = torch.zeros_like(audio_emb_it)
                    except Exception as e:
                        print(f"[S2V] WARNING: InfiniteTalk 音频格式转换失败: {e}，使用零值")
                        conditional_dict["audio_emb_it"] = None
                        unconditional_dict["audio_emb_it"] = None
                else:
                    audio_emb_raw = None
                    conditional_dict["audio_emb_it"] = None
                    unconditional_dict["audio_emb_it"] = None

        # S2V: 将原始 wav2vec2 特征传入 conditional_dict["audio_emb_raw"]
        # AudioProjModel 的 forward 将在 WanDiffusionWrapper.forward 内（FSDP 上下文中）执行，
        # 确保 FSDP all-gather 正确重建 audio_proj 的完整参数，梯度也能正常反传
        if getattr(self.config, 'use_audio', False):
            if audio_emb_raw is not None:
                conditional_dict["audio_emb_raw"] = audio_emb_raw
                # unconditional: 音频置零（no_grad）
                unconditional_dict["audio_emb_raw"] = torch.zeros_like(audio_emb_raw).detach()
                # === 训练日志：音频数据 ===
                if self.is_main_process and self.step % 50 == 0:
                    debug_log(f"step={self.step} | AUDIO | audio_emb_raw: {list(audio_emb_raw.shape)}, "
                              f"dtype={audio_emb_raw.dtype}, "
                              f"abs_mean={audio_emb_raw.abs().mean().item():.6f}")
                    if "audio_emb_it" in conditional_dict and conditional_dict["audio_emb_it"] is not None:
                        debug_log(f"  audio_emb_it: {list(conditional_dict['audio_emb_it'].shape)}")
            else:
                conditional_dict["audio_emb_raw"] = None
                unconditional_dict["audio_emb_raw"] = None

        # Step 3: Store gradients for the generator (if training the generator)
        if train_generator:
            generator_loss, generator_log_dict = self.model.generator_loss(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict,
                clean_latent=clean_latent,
                initial_latent=image_latent if self.config.i2v else None,
                negative_prompt_embeds=getattr(self, '_negative_prompt_embeds', None),
            )
           
            generator_loss.backward()
            generator_grad_norm = self.model.generator.clip_grad_norm_(
                self.max_grad_norm_generator)

            generator_log_dict.update({"generator_loss": generator_loss,
                                       "generator_grad_norm": generator_grad_norm})

            # === 训练日志：fwdbwd 耗时 + 显存 ===
            if self.is_main_process and self.step % 50 == 0:
                elapsed = time.time() - step_t0
                mem_alloc = torch.cuda.memory_allocated() / 1e9
                mem_peak = torch.cuda.max_memory_allocated() / 1e9
                debug_log(f"step={self.step} | GEN fwdbwd: {elapsed:.2f}s | "
                          f"GPU mem: alloc={mem_alloc:.2f}GB peak={mem_peak:.2f}GB")

            return generator_log_dict
        else:
            generator_log_dict = {}

        # Step 4: Store gradients for the critic (if training the critic)
        critic_loss, critic_log_dict = self.model.critic_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            initial_latent=image_latent if self.config.i2v else None
        )

        critic_loss.backward()
        critic_grad_norm = self.model.fake_score.clip_grad_norm_(
            self.max_grad_norm_critic)

        critic_log_dict.update({"critic_loss": critic_loss,
                                "critic_grad_norm": critic_grad_norm})

        # === 训练日志：critic fwdbwd 耗时 + 显存 ===
        if self.is_main_process and self.step % 50 == 0:
            elapsed = time.time() - step_t0
            mem_alloc = torch.cuda.memory_allocated() / 1e9
            mem_peak = torch.cuda.max_memory_allocated() / 1e9
            debug_log(f"step={self.step} | CRITIC fwdbwd: {elapsed:.2f}s | "
                      f"GPU mem: alloc={mem_alloc:.2f}GB peak={mem_peak:.2f}GB")

        return critic_log_dict


    def train(self):
        start_step = self.step
        if self.is_main_process:
            debug_log(f"===== S2V Stage 4 Training Start (step={start_step}, max_iters={self.max_iters}) =====")
            debug_log(f"dfake_gen_update_ratio={self.config.dfake_gen_update_ratio} "
                      f"(generator updates every {self.config.dfake_gen_update_ratio} steps)")
       
        while True:
            iter_t0 = time.time()
            TRAIN_GENERATOR = self.step % self.config.dfake_gen_update_ratio == 0

            # Train the generator
            if TRAIN_GENERATOR:
                self.generator_optimizer.zero_grad(set_to_none=True)
                
                batch = next(self.dataloader)
                generator_log_dict = self.fwdbwd_one_step(batch, True)

                self.generator_optimizer.step()
                if self.generator_ema is not None:
                    self.generator_ema.update(self.model.generator)
                
                # 训练日志：generator 更新
                if self.is_main_process and self.step % 10 == 0:
                    gen_loss = generator_log_dict["generator_loss"].mean().item()
                    gen_grad = generator_log_dict["generator_grad_norm"].mean().item()
                    dmd_grad = generator_log_dict["dmdtrain_gradient_norm"].mean().item()
                    debug_log(f"step={self.step} | GEN_UPDATE | loss={gen_loss:.6f} grad_norm={gen_grad:.4f} dmd_grad_norm={dmd_grad:.6f}")

            # Train the critic
            self.critic_optimizer.zero_grad(set_to_none=True)
            batch = next(self.dataloader)
            critic_log_dict = self.fwdbwd_one_step(batch, False)
                
            self.critic_optimizer.step()

            # 训练日志：critic 更新
            if self.is_main_process and self.step % 10 == 0:
                crit_loss = critic_log_dict["critic_loss"].mean().item()
                crit_grad = critic_log_dict["critic_grad_norm"].mean().item()
                debug_log(f"step={self.step} | CRITIC_UPDATE | loss={crit_loss:.6f} grad_norm={crit_grad:.4f}")

            # Increment the step since we finished gradient update
            self.step += 1

            # === 训练日志：每步耗时 ===
            if self.is_main_process and (self.step % 10 == 0 or self.step <= 5):
                iter_elapsed = time.time() - iter_t0
                mem_alloc = torch.cuda.memory_allocated() / 1e9
                mem_peak = torch.cuda.max_memory_allocated() / 1e9
                debug_log(f"step={self.step} | ITER {iter_elapsed:.2f}s | "
                          f"GPU: alloc={mem_alloc:.2f}GB peak={mem_peak:.2f}GB | "
                          f"gen_update={'Y' if TRAIN_GENERATOR else 'N'}")

            # Create EMA params (if not already created)
            if (self.step >= self.config.ema_start_step) and \
                    (self.generator_ema is None) and (self.config.ema_weight > 0):
                self.generator_ema = EMA_FSDP(self.model.generator, decay=self.config.ema_weight)

            # Save the model
            if (not self.config.no_save) and (self.step - start_step) > 0 and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            # Logging
            if self.is_main_process:
                wandb_loss_dict = {}
                if TRAIN_GENERATOR:
                    wandb_loss_dict.update(
                        {
                            "generator_loss": generator_log_dict["generator_loss"].mean().item(),
                            "generator_grad_norm": generator_log_dict["generator_grad_norm"].mean().item(),
                            "dmdtrain_gradient_norm": generator_log_dict["dmdtrain_gradient_norm"].mean().item()
                        }
                    )
                    # Log audio losses if present
                    if 'audio_cfg_loss' in generator_log_dict:
                        wandb_loss_dict['audio_cfg_loss'] = generator_log_dict['audio_cfg_loss'].mean().item()
                    if 'audio_feat_align_loss' in generator_log_dict:
                        wandb_loss_dict['audio_feat_align_loss'] = generator_log_dict['audio_feat_align_loss'].mean().item()
                    if 'output_distill_loss' in generator_log_dict:
                        wandb_loss_dict['output_distill_loss'] = generator_log_dict['output_distill_loss'].mean().item()

                wandb_loss_dict.update(
                    {
                        "critic_loss": critic_log_dict["critic_loss"].mean().item(),
                        "critic_grad_norm": critic_log_dict["critic_grad_norm"].mean().item()
                    }
                )

                if not self.disable_wandb:
                    wandb.log(wandb_loss_dict, step=self.step)

            if self.step % self.config.gc_interval == 0:
                if dist.get_rank() == 0:
                    logging.info("DistGarbageCollector: Running GC.")
                gc.collect()
                torch.cuda.empty_cache()

            if self.is_main_process:
                current_time = time.time()
                if self.previous_time is None:
                    self.previous_time = current_time
                else:
                    if not self.disable_wandb:
                        wandb.log({"per iteration time": current_time - self.previous_time}, step=self.step)
                    self.previous_time = current_time

            if self.max_iters is not None and self.step >= self.max_iters:
                should_save_final = (not self.config.no_save) and (self.step - start_step) > 0 and self.step % self.config.log_iters != 0
                if should_save_final:
                    torch.cuda.empty_cache()
                    self.save()
                    torch.cuda.empty_cache()
                break
