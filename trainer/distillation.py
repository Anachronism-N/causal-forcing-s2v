import gc
import logging
import numpy as np
from contextlib import contextmanager, nullcontext
from utils.dataset import cycle
from utils.dataset import TextDataset
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from utils.misc import set_seed
import torch.distributed as dist
from omegaconf import OmegaConf
from model import DMD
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


@contextmanager
def activation_offload_context():
    """将 autograd 保存的中间张量 offload 到 CPU，backward 时再搬回 GPU。

    适用于显存紧张但 CPU RAM 充足的场景（如 3×14B DMD 训练）。
    只 offload 大张量（>100K 元素, ~200KB+）以避免小张量频繁搬运的开销。
    KV cache 张量（4D, shape[1] > 10000）跳过 offload，保持在 GPU 上。

    backward() 应在此 context 内部调用，这样 gradient checkpointing 重算时
    产生的中间张量也会被 offload 到 CPU，大幅降低 backward 显存峰值。

    注意：FSDP CPU offload 下部分 tensor 可能处于特殊状态（已 reshard / 被释放），
    此时 .to("cpu") 会报 CUDA error: invalid argument。对这类 tensor 跳过 offload。
    """
    _offload_count = [0]
    _skip_count = [0]

    def pack_hook(tensor):
        # Skip KV cache tensors: 4D shape [B, cache_size, heads, head_dim]
        # These are large (26.8 GB total) and must stay on GPU to avoid OOM during unpack
        if tensor.ndim == 4 and tensor.shape[1] > 10000:
            _skip_count[0] += 1
            return (None, tensor)
        # Offload tensors with >1M elements to CPU
        # 无 gradient checkpointing 时, forward 的所有 save_for_backward 都会被拦截
        # 不需要过度激进的阈值, >1M 足够且传输开销最小
        if tensor.numel() > 1000000 and tensor.is_cuda:
            try:
                _offload_count[0] += 1
                return (tensor.device, tensor.to("cpu", non_blocking=True))
            except RuntimeError:
                # FSDP managed tensor 可能在 reshard 状态，无法安全搬运，跳过
                return (None, tensor)
        return (None, tensor)

    def unpack_hook(packed):
        device, tensor = packed
        if device is not None:
            # 使用同步传输避免 GPU 上累积 async transfer buffers
            # (non_blocking=True 会在 GPU 上保留临时缓冲区直到传输完成)
            return tensor.to(device, non_blocking=False)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
        yield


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

        # Load generator checkpoint BEFORE FSDP wrapping (only on rank 0).
        # FSDP sync_module_states=True will broadcast rank 0's weights to all ranks,
        # avoiding 32 ranks reading a 65 GB file from CephFS simultaneously.
        if getattr(config, "generator_ckpt", False):
            rank = dist.get_rank() if dist.is_initialized() else 0
            if rank == 0:
                print(f"[Rank 0] Loading pretrained generator from {config.generator_ckpt}")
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
                self.model.generator.load_state_dict(state_dict, strict=True)
                del state_dict
                print(f"[Rank 0] Generator checkpoint loaded successfully")
            if dist.is_initialized():
                dist.barrier()

        # Materialize all model params into RAM to eliminate CephFS mmap page faults
        # during FSDP wrap. On rank 0, clone params (real data). On other ranks,
        # replace with zeros (FSDP sync_module_states will broadcast rank 0's values).
        # This prevents the NCCL timeout caused by slow mmap faults on CephFS.
        #
        # Optimization: fake_score uses same pretrained model as real_score,
        # so on rank 0 we copy real_score's already-cloned params instead of
        # re-reading from CephFS (which can hang on page faults for hours).
        rank = dist.get_rank() if dist.is_initialized() else 0
        models_to_materialize = [
            ("generator", self.model.generator),
            ("real_score", self.model.real_score),
            ("fake_score", self.model.fake_score),
            ("text_encoder", self.model.text_encoder),
        ]
        for model_name, module in models_to_materialize:
            materialize_start = time.time()
            param_count = sum(1 for _ in module.parameters())
            if rank == 0:
                # Optimization: fake_score is same architecture/weights as real_score.
                # Copy from already-materialized real_score to avoid CephFS re-read.
                if model_name == "fake_score" and hasattr(self.model, 'real_score'):
                    debug_log(f"[MATERIALIZE] Rank 0: copying {model_name} from real_score (skip CephFS)...")
                    for p_fake, p_real in zip(module.parameters(), self.model.real_score.parameters()):
                        p_fake.data = p_real.data.clone()
                else:
                    debug_log(f"[MATERIALIZE] Rank 0: cloning {model_name} ({param_count} params) into RAM...")
                    for param in module.parameters():
                        param.data = param.data.clone()
            else:
                debug_log(f"[MATERIALIZE] Rank {rank}: zeroing {model_name} ({param_count} params)...")
                for param in module.parameters():
                    param.data = torch.zeros_like(param.data)
            materialize_elapsed = time.time() - materialize_start
            debug_log(f"[MATERIALIZE] {model_name} done in {materialize_elapsed:.1f}s")
        if dist.is_initialized():
            dist.barrier()
            debug_log("[MATERIALIZE] All ranks synchronized after materialization")

        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "generator_cpu_offload", False),
            sync_module_states=True
        )

        self.model.real_score = fsdp_wrap(
            self.model.real_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.real_score_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "real_score_cpu_offload", False),
            sync_module_states=True
        )

        self.model.fake_score = fsdp_wrap(
            self.model.fake_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.fake_score_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "fake_score_cpu_offload", False),
            sync_module_states=True
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", False),
            sync_module_states=True
        )

        # I2V: CLIP 编码器设备管理
        # clip_encoder_cpu_offload=true 时保持在 CPU，forward 时临时搬到 GPU
        # 否则常驻 GPU
        self._clip_on_cpu = getattr(config, "clip_encoder_cpu_offload", False)
        if self.model.clip_encoder is not None:
            clip_dtype = torch.bfloat16 if config.mixed_precision else torch.float32
            if self._clip_on_cpu:
                self.model.clip_encoder = self.model.clip_encoder.to(dtype=clip_dtype)
                debug_log("[MEM] CLIP encoder stays on CPU, will be moved to GPU on demand")
            else:
                self.model.clip_encoder = self.model.clip_encoder.to(
                    device=self.device, dtype=clip_dtype)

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

        # VAE 设备管理
        self._vae_on_cpu = getattr(config, "vae_cpu_offload", False)
        if not config.no_visualize or config.load_raw_video or getattr(config, 'i2v', False):
            vae_dtype = torch.bfloat16 if config.mixed_precision else torch.float32
            if self._vae_on_cpu:
                self.model.vae = self.model.vae.to(dtype=vae_dtype)
                debug_log("[MEM] VAE stays on CPU, will be moved to GPU on demand")
            else:
                self.model.vae = self.model.vae.to(
                    device=self.device, dtype=vae_dtype)

        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters()
             if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        self.critic_optimizer = torch.optim.AdamW(
            [param for param in self.model.fake_score.parameters()
             if param.requires_grad],
            lr=config.lr_critic if hasattr(config, "lr_critic") else config.lr,
            betas=(config.beta1_critic, config.beta2_critic),
            weight_decay=config.weight_decay
        )

        # Step 3: Initialize the dataloader
        if getattr(config, 'i2v', False):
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
        # 7. Generator checkpoint already loaded before FSDP wrapping (see above)

        ##############################################################################################################

        # Let's delete EMA params for early steps to save some computes at training and inference
        if self.step < config.ema_start_step:
            self.generator_ema = None

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)
        self.max_iters = int(config.max_iters) if getattr(config, "max_iters", None) is not None else None
        self.previous_time = None
        self.activation_offload = getattr(config, "generator_activation_offload", False)
        if self.activation_offload:
            debug_log("[MEM] Generator activation offload enabled: saved tensors will be offloaded to CPU")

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
            
    def fwdbwd_one_step(self, batch, train_generator, clean_latent=None):
        self.model.eval()  # prevent any randomness (e.g. dropout)

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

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

        # Step 2: Extract the conditional infos
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts)

            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach()
                                      for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict  # cache the unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict

            # I2V: 编码 CLIP 特征并构造 y (image latent + mask)
            if self.config.i2v and self.model.clip_encoder is not None:
                # CPU offload: 临时将 CLIP/VAE 搬到 GPU 进行编码，完成后搬回 CPU
                if self._clip_on_cpu:
                    self.model.clip_encoder = self.model.clip_encoder.to(self.device)
                if self._vae_on_cpu:
                    self.model.vae = self.model.vae.to(self.device)

                # 从 batch 中获取参考图像
                ref_image = batch.get("image", None)
                if ref_image is not None:
                    ref_image = ref_image.to(device=self.device, dtype=self.dtype)
                elif clean_latent_for_init is not None:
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

                # 编码完成，将 CLIP/VAE 搬回 CPU 释放显存
                if self._clip_on_cpu:
                    self.model.clip_encoder = self.model.clip_encoder.to("cpu")
                    torch.cuda.empty_cache()
                if self._vae_on_cpu:
                    self.model.vae = self.model.vae.to("cpu")
                    torch.cuda.empty_cache()

        # Step 3: Store gradients for the generator (if training the generator)
        if train_generator:
            # activation offload 现在通过 checkpoint 的 context_fn 参数实现
            # 不再使用外层 activation_offload_context (避免嵌套 hooks 导致 CheckpointError)
            # context_fn 为 forward 和 recompute 各提供独立的 activation_offload_context
            import time as _time
            _t0 = _time.time()

            if self.is_main_process:
                _alloc = torch.cuda.memory_allocated() / 1e9
                _res = torch.cuda.memory_reserved() / 1e9
                print(f"[MEM DEBUG] Before generator_loss forward: allocated={_alloc:.2f} GB, reserved={_res:.2f} GB, offload_enabled={self.activation_offload}", flush=True)

            generator_loss, generator_log_dict = self.model.generator_loss(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict,
                clean_latent=clean_latent,
                initial_latent=image_latent if self.config.i2v else None
            )

            _t1 = _time.time()
            if self.is_main_process:
                _alloc = torch.cuda.memory_allocated() / 1e9
                _res = torch.cuda.memory_reserved() / 1e9
                _peak = torch.cuda.max_memory_allocated() / 1e9
                print(f"[MEM DEBUG] After forward, before backward: allocated={_alloc:.2f} GB, reserved={_res:.2f} GB, peak={_peak:.2f} GB, time={_t1-_t0:.1f}s", flush=True)

            # 释放 PyTorch reserved-but-unallocated 显存
            torch.cuda.empty_cache()

            if self.is_main_process:
                _alloc2 = torch.cuda.memory_allocated() / 1e9
                _res2 = torch.cuda.memory_reserved() / 1e9
                print(f"[MEM DEBUG] After empty_cache, before backward: allocated={_alloc2:.2f} GB, reserved={_res2:.2f} GB", flush=True)

            generator_loss.backward()

            _t2 = _time.time()
            if self.is_main_process:
                _mem2 = torch.cuda.max_memory_allocated() / 1e9
                print(f"[TIMING] generator_loss backward: {_t2-_t1:.1f}s, peak_mem: {_mem2:.2f} GB", flush=True)
                print(f"[TIMING] generator step total (fwd+bwd): {_t2-_t0:.1f}s", flush=True)

            # After backward completes, clean up entropy reg state
            # (must stay enabled through backward for gradient checkpointing consistency)
            if self.model.entropy_reg_enabled:
                self.model.generator.model.disable_entropy_reg()

            generator_grad_norm = self.model.generator.clip_grad_norm_(
                self.max_grad_norm_generator)

            generator_log_dict.update({"generator_loss": generator_loss,
                                       "generator_grad_norm": generator_grad_norm})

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

        return critic_log_dict


    def train(self):
        start_step = self.step
        import gc

        while True:
            TRAIN_GENERATOR = self.step % self.config.dfake_gen_update_ratio == 0

            # 每步开始前清理 CPU RAM (释放上一步 offload 到 CPU 的张量残留)
            gc.collect()
            torch.cuda.empty_cache()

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
            # 释放 generator step 残留的显存（KV cache 等）
            torch.cuda.empty_cache()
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
                    # Log entropy regularization metrics (if present)
                    if "entropy_reg_loss" in generator_log_dict:
                        wandb_loss_dict["entropy_reg_loss"] = generator_log_dict["entropy_reg_loss"].mean().item()
                        wandb_loss_dict["entropy_reg_mean"] = generator_log_dict["entropy_reg_mean"].mean().item()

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
