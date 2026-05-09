"""
Streaming Distillation Trainer for Stage 3.5.

This trainer extends the existing ScoreDistillationTrainer with streaming
training support. It manages the training loop for streaming long-time
extrapolation, where the model generates long sequences chunk by chunk
with persistent KV cache.

Reference: LongLive's trainer/distillation.py (fwdbwd_one_step_streaming)
"""

import gc
import logging

from utils.dataset import TextDataset, ShardingLMDBDataset
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from utils.misc import set_seed, merge_dict_list
import torch.distributed as dist
from omegaconf import OmegaConf
from model.dmd import DMD
import torch
from torch.utils.tensorboard import SummaryWriter
import time
import os

from model.streaming_dmd import StreamingDMDModel


class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed training environment
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0

        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        if self.is_main_process:
            self.writer = SummaryWriter(
                log_dir=os.path.join(config.logdir, "tensorboard"),
                flush_secs=10
            )

        self.output_path = config.logdir

        # Step 2: Initialize the DMD model
        self.model = DMD(config, device=self.device)

        # Save pretrained critic state dict
        self.fake_score_state_dict_cpu = self.model.fake_score.state_dict()

        # FSDP wrapping
        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy
        )

        self.model.real_score = fsdp_wrap(
            self.model.real_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.real_score_fsdp_wrap_strategy
        )

        self.model.fake_score = fsdp_wrap(
            self.model.fake_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.fake_score_fsdp_wrap_strategy
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", False)
        )

        if not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(
                device=self.device,
                dtype=torch.bfloat16 if config.mixed_precision else torch.float32
            )

        # Optimizers
        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters() if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        self.critic_optimizer = torch.optim.AdamW(
            [param for param in self.model.fake_score.parameters() if param.requires_grad],
            lr=config.lr_critic if hasattr(config, "lr_critic") else config.lr,
            betas=(config.beta1_critic, config.beta2_critic),
            weight_decay=config.weight_decay
        )

        # Step 3: Initialize the dataloader
        if getattr(config, 'i2v', False) or os.path.isdir(config.data_path):
            dataset = ShardingLMDBDataset(config.data_path, max_pair=int(1e8))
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
        from utils.dataset import cycle
        self.dataloader = cycle(dataloader)

        # Step 4: EMA setup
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

        # Step 5: Load checkpoint
        if getattr(config, "generator_ckpt", False):
            print(f"Loading pretrained generator from {config.generator_ckpt}")
            state_dict = torch.load(config.generator_ckpt, map_location="cpu")
            if "generator" in state_dict:
                state_dict = state_dict["generator"]
            elif "model" in state_dict:
                state_dict = state_dict["model"]
            self.model.generator.load_state_dict(state_dict, strict=True)

        if self.step < config.ema_start_step:
            self.generator_ema = None

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)
        self.max_iters = int(config.max_iters) if getattr(config, "max_iters", None) is not None else None
        self.previous_time = None

        # Step 6: Initialize the streaming model
        self.streaming_model = StreamingDMDModel(self.model, config)
        self.streaming_active = False
        self.gradient_accumulation_steps = getattr(config, "gradient_accumulation_steps", 1)

    def start_new_sequence(self):
        """Start a new streaming sequence with a fresh prompt."""
        batch = next(self.dataloader)
        text_prompts = batch["prompts"]
        batch_size = len(text_prompts)

        # Extract image_latent for I2V: last denoising step, first frame
        image_latent = None
        if getattr(self.config, 'i2v', False) and "ode_latent" in batch:
            image_latent = batch["ode_latent"][:, -1][:, 0:1].to(
                device=self.device, dtype=self.dtype)

        with torch.no_grad():
            conditional_dict = self.model.text_encoder(text_prompts=text_prompts)
            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach() for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict

            # I2V: encode CLIP features and construct y (image latent + mask)
            if getattr(self.config, 'i2v', False) and self.model.clip_encoder is not None and image_latent is not None:
                # Decode first frame latent to pixel for CLIP/VAE encoding
                first_frame_pixel = self.model.vae.decode_to_pixel(
                    image_latent).to(self.dtype)  # [B, 1, 3, H, W]
                ref_image = first_frame_pixel[:, 0]  # [B, 3, H, W]
                
                image_or_video_shape = list(self.config.image_or_video_shape)
                image_or_video_shape[0] = batch_size
                clip_fea, y_list = self.model.encode_i2v_conditions(
                    ref_image=ref_image,
                    image_or_video_shape=image_or_video_shape,
                    batch_size=batch_size
                )
                conditional_dict["clip_fea"] = clip_fea
                conditional_dict["y"] = y_list
                unconditional_dict["clip_fea"] = clip_fea
                unconditional_dict["y"] = y_list

        # Randomly choose a max length for this sequence (diversity)
        max_len = self.streaming_model.max_length
        if dist.is_initialized():
            if dist.get_rank() == 0:
                import random
                # Sample from a range of lengths for training diversity
                possible_lengths = list(range(
                    self.streaming_model.chunk_size * 2,
                    max_len + 1,
                    self.streaming_model.min_new_frame
                ))
                if not possible_lengths:
                    possible_lengths = [max_len]
                temp_max_length = random.choice(possible_lengths)
            else:
                temp_max_length = 0
            temp_tensor = torch.tensor(temp_max_length, device=self.device, dtype=torch.int32)
            dist.broadcast(temp_tensor, src=0)
            temp_max_length = temp_tensor.item()
        else:
            temp_max_length = max_len

        self.streaming_model.setup_sequence(
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            temp_max_length=temp_max_length,
            image_latent=image_latent,
        )
        self.streaming_active = True

        if self.is_main_process:
            i2v_info = " (I2V)" if image_latent is not None else ""
            print(f"[StreamingTrainer] New sequence started: max_length={temp_max_length}{i2v_info}")

    def save(self):
        print("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(self.model.generator)
        critic_state_dict = fsdp_state_dict(self.model.fake_score)

        state_dict = {
            "generator": generator_state_dict,
            "critic": critic_state_dict,
        }
        if self.generator_ema is not None and self.config.ema_start_step < self.step:
            state_dict["generator_ema"] = self.generator_ema.state_dict()

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))

    def fwdbwd_one_step_streaming(self, train_generator):
        """Forward/backward pass for one streaming chunk.

        Either trains the generator or the critic on a single chunk
        from the current streaming sequence.
        """
        self.model.eval()  # prevent dropout etc.

        if self.step % 5 == 0:
            torch.cuda.empty_cache()

        # Start new sequence if needed
        if not self.streaming_active:
            self.start_new_sequence()

        if not self.streaming_model.can_generate_more():
            self.streaming_active = False
            self.start_new_sequence()

        train_first_chunk = getattr(self.config, "train_first_chunk", False)

        if train_generator:
            if train_first_chunk:
                generated_chunk, chunk_info = self.streaming_model.generate_next_chunk(requires_grad=True)
            else:
                current_seq_length = self.streaming_model.state.get("current_length")
                if current_seq_length == 0:
                    # First chunk: no gradients, just build context
                    self.streaming_model.generate_next_chunk(requires_grad=False)
                generated_chunk, chunk_info = self.streaming_model.generate_next_chunk(requires_grad=True)

            generator_loss, generator_log_dict = self.streaming_model.compute_generator_loss(
                chunk=generated_chunk,
                chunk_info=chunk_info
            )

            scaled_loss = generator_loss / self.gradient_accumulation_steps
            scaled_loss.backward()

            generator_log_dict.update({
                "generator_loss": generator_loss,
                "generator_grad_norm": torch.tensor(0.0, device=self.device),
            })
            return generator_log_dict
        else:
            if train_first_chunk:
                generated_chunk, chunk_info = self.streaming_model.generate_next_chunk(requires_grad=False)
            else:
                current_seq_length = self.streaming_model.state.get("current_length")
                if current_seq_length == 0:
                    self.streaming_model.generate_next_chunk(requires_grad=False)
                generated_chunk, chunk_info = self.streaming_model.generate_next_chunk(requires_grad=False)

            if generated_chunk.requires_grad:
                generated_chunk = generated_chunk.detach()

            critic_loss, critic_log_dict = self.streaming_model.compute_critic_loss(
                chunk=generated_chunk,
                chunk_info=chunk_info
            )

            scaled_loss = critic_loss / self.gradient_accumulation_steps
            scaled_loss.backward()

            critic_log_dict.update({
                "critic_loss": critic_loss,
                "critic_grad_norm": torch.tensor(0.0, device=self.device),
            })
            return critic_log_dict

    def train(self):
        start_step = self.step

        while True:
            TRAIN_GENERATOR = self.step % self.config.dfake_gen_update_ratio == 0

            # Zero gradients
            if TRAIN_GENERATOR:
                self.generator_optimizer.zero_grad(set_to_none=True)
            self.critic_optimizer.zero_grad(set_to_none=True)

            # Gradient accumulation loop
            accumulated_generator_logs = []
            accumulated_critic_logs = []

            for accumulation_step in range(self.gradient_accumulation_steps):
                # Train generator (if needed)
                if TRAIN_GENERATOR:
                    extra_gen = self.fwdbwd_one_step_streaming(True)
                    accumulated_generator_logs.append(extra_gen)

                # Train critic
                extra_crit = self.fwdbwd_one_step_streaming(False)
                accumulated_critic_logs.append(extra_crit)

            # Clip gradients and step optimizers
            if TRAIN_GENERATOR:
                generator_grad_norm = self.model.generator.clip_grad_norm_(
                    self.max_grad_norm_generator)
                generator_log_dict = merge_dict_list(accumulated_generator_logs)
                generator_log_dict["generator_grad_norm"] = generator_grad_norm
                self.generator_optimizer.step()
                if self.generator_ema is not None:
                    self.generator_ema.update(self.model.generator)
            else:
                generator_log_dict = {}

            critic_grad_norm = self.model.fake_score.clip_grad_norm_(
                self.max_grad_norm_critic)
            critic_log_dict = merge_dict_list(accumulated_critic_logs)
            critic_log_dict["critic_grad_norm"] = critic_grad_norm
            self.critic_optimizer.step()

            self.step += 1

            # Create EMA if needed
            if (self.step >= self.config.ema_start_step) and \
                    (self.generator_ema is None) and (self.config.ema_weight > 0):
                self.generator_ema = EMA_FSDP(
                    self.model.generator, decay=self.config.ema_weight)

            # Save checkpoint
            if (not self.config.no_save) and (self.step - start_step) > 0 and \
                    self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            # Logging
            if self.is_main_process:
                if TRAIN_GENERATOR:
                    self.writer.add_scalar(
                        "generator_loss",
                        generator_log_dict["generator_loss"].mean().item(),
                        self.step
                    )
                    self.writer.add_scalar(
                        "generator_grad_norm",
                        generator_log_dict["generator_grad_norm"].mean().item(),
                        self.step
                    )
                    if "dmdtrain_gradient_norm" in generator_log_dict:
                        self.writer.add_scalar(
                            "dmdtrain_gradient_norm",
                            generator_log_dict["dmdtrain_gradient_norm"].mean().item(),
                            self.step
                        )

                self.writer.add_scalar(
                    "critic_loss",
                    critic_log_dict["critic_loss"].mean().item(),
                    self.step
                )
                self.writer.add_scalar(
                    "critic_grad_norm",
                    critic_log_dict["critic_grad_norm"].mean().item(),
                    self.step
                )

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
                    seq_info = ""
                    if self.streaming_active and hasattr(self, 'streaming_model'):
                        cur_len = self.streaming_model.state.get("current_length", 0)
                        max_len = self.streaming_model.state.get("temp_max_length", 0)
                        seq_info = f" | Seq: {cur_len}/{max_len}"
                    self.writer.add_scalar(
                        "per iteration time",
                        current_time - self.previous_time,
                        self.step
                    )
                    print(
                        f"Step {self.step} | "
                        f"Iteration time: {current_time - self.previous_time:.2f}s"
                        f"{seq_info}"
                    )
                    self.previous_time = current_time

            if self.max_iters is not None and self.step >= self.max_iters:
                should_save_final = (not self.config.no_save) and \
                    (self.step - start_step) > 0 and \
                    self.step % self.config.log_iters != 0
                if should_save_final:
                    torch.cuda.empty_cache()
                    self.save()
                    torch.cuda.empty_cache()
                break
