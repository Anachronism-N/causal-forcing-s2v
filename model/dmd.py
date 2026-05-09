from pipeline import SelfForcingTrainingPipeline
import torch.nn.functional as F
from typing import Optional, Tuple
import torch
import os
import time

from model.base import SelfForcingModel


def dmd_log(message, rank=None):
    """DMD 诊断日志：只在 rank 0 打印"""
    resolved_rank = os.environ.get("RANK", "?") if rank is None else rank
    if str(resolved_rank) == "0":
        print(
            f"[{time.strftime('%F %T')}] [DMD-DIAG] {message}",
            flush=True,
        )


class DMD(SelfForcingModel):
    def __init__(self, args, device):
        """
        Initialize the DMD (Distribution Matching Distillation) module.
        This class is self-contained and compute generator and fake score losses
        in the forward pass.
        """
        super().__init__(args, device)
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.same_step_across_blocks = getattr(args, "same_step_across_blocks", True)
        self.num_training_frames = getattr(args, "num_training_frames", 21)

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

        self.independent_first_frame = getattr(args, "independent_first_frame", False)
        if self.independent_first_frame:
            self.generator.model.independent_first_frame = True
        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()
            self.fake_score.enable_gradient_checkpointing()

        # 实验控制标记
        self.exp_disable_dmd_loss = getattr(args, 'exp_disable_dmd_loss', False)
        self.exp_perturb_fake_score = getattr(args, 'exp_perturb_fake_score', 0.0)
        self._diag_counter = 0  # 诊断日志计数器
        self._diag_interval = 5  # 每 5 步打印一次详细诊断

        # Score models 的 I2V 条件控制模式
        # - None / "full": 完整传递 clip_fea + y（默认，原始行为）
        # - "zero_all": clip_fea 全零 + y 全零（保持 in_dim=36 架构但无 I2V 信息）
        # - "clip_only": 只传 clip_fea，y 全零（只有语义级条件）
        # - "noisy_y": 传 clip_fea + 加噪的 y（削弱像素级锚定）
        self.score_i2v_mode = getattr(args, 'score_i2v_mode', None)
        self.score_y_noise_scale = getattr(args, 'score_y_noise_scale', 0.8)
        if self.score_i2v_mode:
            dmd_log(f"[R4] Score I2V 条件模式: {self.score_i2v_mode}, y_noise_scale={self.score_y_noise_scale}")

        if self.exp_disable_dmd_loss:
            dmd_log("[EXP] DMD loss 已禁用，generator 只使用 regression loss")
        if self.exp_perturb_fake_score > 0:
            dmd_log(f"[EXP] fake_score 将在 FSDP 包装后添加 {self.exp_perturb_fake_score} 幅度的随机扰动")

        # Entropy regularization config
        self.entropy_reg_enabled = getattr(args, 'entropy_reg', False)
        self.entropy_reg_lambda = getattr(args, 'entropy_reg_lambda', 0.01)
        self.entropy_reg_sample_q = getattr(args, 'entropy_reg_sample_q', 256)
        self.entropy_reg_max_kv = getattr(args, 'entropy_reg_max_kv', 4096)
        if self.entropy_reg_enabled:
            dmd_log(f"[ENTROPY-REG] Attention entropy regularization enabled, "
                    f"lambda={self.entropy_reg_lambda}, sample_q={self.entropy_reg_sample_q}, "
                    f"max_kv={self.entropy_reg_max_kv}")

        # Block Attention Residuals config
        self.block_attn_res_enabled = getattr(args, 'block_attn_res', False)
        self.block_attn_res_depth_block_size = getattr(args, 'block_attn_res_depth_block_size', 6)
        if self.block_attn_res_enabled:
            self.generator.model.enable_block_attn_res(
                depth_block_size=self.block_attn_res_depth_block_size
            )
            dmd_log(f"[BLOCK-ATTN-RES] Depth-dimension Block Attention Residuals enabled, "
                    f"depth_block_size={self.block_attn_res_depth_block_size}")

        # this will be init later with fsdp-wrapped modules
        self.inference_pipeline: SelfForcingTrainingPipeline = None

        # Step 2: Initialize all dmd hyperparameters
        self.num_train_timestep = args.num_train_timestep
        self.min_step = int(0.02 * self.num_train_timestep)
        self.max_step = int(0.98 * self.num_train_timestep)
        if hasattr(args, "real_guidance_scale"):
            self.real_guidance_scale = args.real_guidance_scale
            self.fake_guidance_scale = args.fake_guidance_scale
        else:
            self.real_guidance_scale = args.guidance_scale
            self.fake_guidance_scale = 0.0
        self.timestep_shift = getattr(args, "timestep_shift", 1.0)
        self.ts_schedule = getattr(args, "ts_schedule", True)
        self.ts_schedule_max = getattr(args, "ts_schedule_max", False)
        self.min_score_timestep = getattr(args, "min_score_timestep", 0)

        if getattr(self.scheduler, "alphas_cumprod", None) is not None:
            self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
        else:
            self.scheduler.alphas_cumprod = None
        


    def _zero_i2v_conditions(self, conditional_dict: dict, zero_clip=True, zero_y=True) -> dict:
        """将条件字典中的 I2V 条件置零。
        
        Args:
            conditional_dict: 原始条件字典
            zero_clip: 是否将 clip_fea 置零
            zero_y: 是否将 y 置零
        Returns:
            新的条件字典（浅拷贝）
        """
        score_dict = dict(conditional_dict)
        if zero_clip:
            clip_fea = score_dict.get("clip_fea", None)
            if clip_fea is not None:
                score_dict["clip_fea"] = torch.zeros_like(clip_fea)
        if zero_y:
            y = score_dict.get("y", None)
            if y is not None:
                if isinstance(y, list):
                    score_dict["y"] = [torch.zeros_like(yi) for yi in y]
                else:
                    score_dict["y"] = torch.zeros_like(y)
        return score_dict

    def _prepare_score_conditional_dict(self, conditional_dict: dict) -> dict:
        """根据 score_i2v_mode 处理传给 score models 的条件字典。
        
        Generator 始终接收完整的 I2V 条件，但 score models 可以接收不同程度的条件：
        - full/None: 完整条件（原始行为）
        - zero_all: clip_fea 全零 + y 全零
        - clip_only: 只传 clip_fea，y 全零
        - noisy_y: 传 clip_fea + 加噪的 y
        - asymmetric: 此模式在 _compute_kl_grad 中特殊处理，此方法不处理
        """
        if self.score_i2v_mode is None or self.score_i2v_mode == "full" or self.score_i2v_mode == "asymmetric":
            return conditional_dict
        
        # 浅拷贝，避免修改原始 dict（generator 还需要用）
        score_dict = dict(conditional_dict)
        
        clip_fea = score_dict.get("clip_fea", None)
        y = score_dict.get("y", None)
        
        if self.score_i2v_mode == "zero_all":
            # clip_fea 全零 + y 全零
            if clip_fea is not None:
                score_dict["clip_fea"] = torch.zeros_like(clip_fea)
            if y is not None:
                if isinstance(y, list):
                    score_dict["y"] = [torch.zeros_like(yi) for yi in y]
                else:
                    score_dict["y"] = torch.zeros_like(y)
                    
        elif self.score_i2v_mode == "clip_only":
            # 保留 clip_fea，y 全零
            if y is not None:
                if isinstance(y, list):
                    score_dict["y"] = [torch.zeros_like(yi) for yi in y]
                else:
                    score_dict["y"] = torch.zeros_like(y)
                    
        elif self.score_i2v_mode == "noisy_y":
            # 保留 clip_fea，对 y 中的 image_latent（后 16 通道）加噪
            if y is not None:
                noisy_y_list = []
                y_items = y if isinstance(y, list) else [y[b] for b in range(y.shape[0])]
                for yi in y_items:
                    # yi: [20, F, H, W] = [4ch mask + 16ch latent]
                    yi_noisy = yi.clone()
                    # 只对后 16 通道（image_latent）加噪，保留前 4 通道（mask）
                    latent_part = yi_noisy[4:]  # [16, F, H, W]
                    noise = torch.randn_like(latent_part)
                    # 线性插值: noisy = (1-scale)*latent + scale*noise
                    yi_noisy[4:] = (1 - self.score_y_noise_scale) * latent_part + self.score_y_noise_scale * noise
                    noisy_y_list.append(yi_noisy)
                score_dict["y"] = noisy_y_list
        else:
            dmd_log(f"[WARNING] 未知的 score_i2v_mode: {self.score_i2v_mode}，使用原始条件")
        
        return score_dict

    def _compute_kl_grad(
        self, noisy_image_or_video: torch.Tensor,
        estimated_clean_image_or_video: torch.Tensor,
        timestep: torch.Tensor,
        conditional_dict: dict, unconditional_dict: dict,
        normalization: bool = True
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute the KL grad (eq 7 in https://arxiv.org/abs/2311.18828).
        Input:
            - noisy_image_or_video: a tensor with shape [B, F, C, H, W] where the number of frame is 1 for images.
            - estimated_clean_image_or_video: a tensor with shape [B, F, C, H, W] representing the estimated clean image or video.
            - timestep: a tensor with shape [B, F] containing the randomly generated timestep.
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - normalization: a boolean indicating whether to normalize the gradient.
        Output:
            - kl_grad: a tensor representing the KL grad.
            - kl_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        # [R4] 根据 score_i2v_mode 处理传给 score models 的条件
        if self.score_i2v_mode == "asymmetric":
            # 非对称模式: fake_score 接收完整 I2V 条件，real_score 接收全零 I2V 条件
            fake_cond_dict = conditional_dict  # 完整条件
            fake_uncond_dict = unconditional_dict
            real_cond_dict = self._zero_i2v_conditions(conditional_dict, zero_clip=True, zero_y=True)
            real_uncond_dict = self._zero_i2v_conditions(unconditional_dict, zero_clip=True, zero_y=True)
        else:
            # 对称模式: real_score 和 fake_score 接收相同的处理后条件
            fake_cond_dict = self._prepare_score_conditional_dict(conditional_dict)
            fake_uncond_dict = self._prepare_score_conditional_dict(unconditional_dict)
            real_cond_dict = fake_cond_dict
            real_uncond_dict = fake_uncond_dict

        # Step 1: Compute the fake score
        _, pred_fake_image_cond = self.fake_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=fake_cond_dict,
            timestep=timestep
        )

        if self.fake_guidance_scale != 0.0:
            _, pred_fake_image_uncond = self.fake_score(
                noisy_image_or_video=noisy_image_or_video,
                conditional_dict=fake_uncond_dict,
                timestep=timestep
            )
            pred_fake_image = pred_fake_image_cond + (
                pred_fake_image_cond - pred_fake_image_uncond
            ) * self.fake_guidance_scale
        else:
            pred_fake_image = pred_fake_image_cond

        # Step 2: Compute the real score
        # We compute the conditional and unconditional prediction
        # and add them together to achieve cfg (https://arxiv.org/abs/2207.12598)
        _, pred_real_image_cond = self.real_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=real_cond_dict,
            timestep=timestep
        )

        _, pred_real_image_uncond = self.real_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=real_uncond_dict,
            timestep=timestep
        )

        pred_real_image = pred_real_image_cond + (
            pred_real_image_cond - pred_real_image_uncond
        ) * self.real_guidance_scale

        # Step 3: Compute the DMD gradient (DMD paper eq. 7).
        grad = (pred_fake_image - pred_real_image)

        # ===== DMD 诊断日志 =====
        if self._diag_counter % self._diag_interval == 0:
            with torch.no_grad():
                diff = (pred_fake_image - pred_real_image).abs()
                # 整体统计
                dmd_log(f"step={self._diag_counter} | t={timestep[0,0].item():.0f} | "
                        f"pred_real: mean={pred_real_image.mean().item():.6f} std={pred_real_image.std().item():.6f} | "
                        f"pred_fake: mean={pred_fake_image.mean().item():.6f} std={pred_fake_image.std().item():.6f} | "
                        f"diff: mean={diff.mean().item():.6f} max={diff.max().item():.6f}")
                # 逐帧统计
                num_frames = diff.shape[1]
                frame_diffs = [diff[:, f].mean().item() for f in range(num_frames)]
                dmd_log(f"  per-frame diff: " + " ".join([f"f{i}={d:.5f}" for i, d in enumerate(frame_diffs)]))
                # grad 统计
                dmd_log(f"  grad (before norm): mean={grad.mean().item():.6f} std={grad.std().item():.6f} "
                        f"abs_mean={grad.abs().mean().item():.6f}")

        # TODO: Change the normalizer for causal teacher
        if normalization:
            # Step 4: Gradient normalization (DMD paper eq. 8).
            p_real = (estimated_clean_image_or_video - pred_real_image)
            normalizer = torch.abs(p_real).mean(dim=[1, 2, 3, 4], keepdim=True)
            grad = grad / normalizer

            if self._diag_counter % self._diag_interval == 0:
                dmd_log(f"  normalizer={normalizer.mean().item():.6f} | "
                        f"grad (after norm): mean={grad.mean().item():.6f} abs_mean={grad.abs().mean().item():.6f}")

        grad = torch.nan_to_num(grad)

        return grad, {
            "dmdtrain_gradient_norm": torch.mean(torch.abs(grad)).detach(),
            "timestep": timestep.detach()
        }

    def compute_distribution_matching_loss(
        self,
        image_or_video: torch.Tensor,
        conditional_dict: dict,
        unconditional_dict: dict,
        gradient_mask: Optional[torch.Tensor] = None,
        denoised_timestep_from: int = 0,
        denoised_timestep_to: int = 0
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute the DMD loss (eq 7 in https://arxiv.org/abs/2311.18828).
        Input:
            - image_or_video: a tensor with shape [B, F, C, H, W] where the number of frame is 1 for images.
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - gradient_mask: a boolean tensor with the same shape as image_or_video indicating which pixels to compute loss .
        Output:
            - dmd_loss: a scalar tensor representing the DMD loss.
            - dmd_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        original_latent = image_or_video

        batch_size, num_frame = image_or_video.shape[:2]

        with torch.no_grad():
            # Step 1: Randomly sample timestep based on the given schedule and corresponding noise
            min_timestep = denoised_timestep_to if self.ts_schedule and denoised_timestep_to is not None else self.min_score_timestep
            max_timestep = denoised_timestep_from if self.ts_schedule_max and denoised_timestep_from is not None else self.num_train_timestep
            timestep = self._get_timestep(
                min_timestep,
                max_timestep,
                batch_size,
                num_frame,
                self.num_frame_per_block,
                uniform_timestep=True
            )

            # TODO:should we change it to `timestep = self.scheduler.timesteps[timestep]`?
            if self.timestep_shift > 1:
                timestep = self.timestep_shift * \
                    (timestep / 1000) / \
                    (1 + (self.timestep_shift - 1) * (timestep / 1000)) * 1000
            timestep = timestep.clamp(self.min_step, self.max_step)

            noise = torch.randn_like(image_or_video)
            noisy_latent = self.scheduler.add_noise(
                image_or_video.flatten(0, 1),
                noise.flatten(0, 1),
                timestep.flatten(0, 1)
            ).detach().unflatten(0, (batch_size, num_frame))

            # Step 2: Compute the KL grad
            grad, dmd_log_dict = self._compute_kl_grad(
                noisy_image_or_video=noisy_latent,
                estimated_clean_image_or_video=original_latent,
                timestep=timestep,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict
            )

        if gradient_mask is not None:
            # Useless if we set always 21 latent frames
            dmd_loss = 0.5 * F.mse_loss(original_latent.double(
            )[gradient_mask], (original_latent.double() - grad.double()).detach()[gradient_mask], reduction="mean")
        else:
            dmd_loss = 0.5 * F.mse_loss(original_latent.double(
            ), (original_latent.double() - grad.double()).detach(), reduction="mean")
        return dmd_loss, dmd_log_dict

    def generator_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Generate image/videos from noise and compute the DMD loss.
        The noisy input to the generator is backward simulated.
        This removes the need of any datasets during distillation.
        See Sec 4.5 of the DMD2 paper (https://arxiv.org/abs/2405.14867) for details.
        Input:
            - image_or_video_shape: a list containing the shape of the image or video [B, F, C, H, W].
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - clean_latent: a tensor containing the clean latents [B, F, C, H, W]. Need to be passed when no backward simulation is used.
        Output:
            - loss: a scalar tensor representing the generator loss.
            - generator_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        # Step 1: Unroll generator to obtain fake videos
        # NOTE: entropy_reg_mode must stay enabled until after backward() completes,
        # because gradient checkpointing recomputes forward during backward.
        # Disabling before backward would cause a tensor count mismatch.
        if self.entropy_reg_enabled:
            self.generator.model.enable_entropy_reg(
                sample_q=self.entropy_reg_sample_q,
                max_kv_len=self.entropy_reg_max_kv,
            )
        pred_image, gradient_mask, denoised_timestep_from, denoised_timestep_to = self._run_generator(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            initial_latent=initial_latent
        )
        # Do NOT disable entropy_reg here — it must stay enabled through backward()

        # Step 2: Compute the DMD loss
        self._diag_counter += 1  # 在 generator_loss 中统一递增诊断计数器
        if self.exp_disable_dmd_loss:
            # [EXP4] 禁用 DMD loss，返回零 loss
            dmd_loss = torch.tensor(0.0, device=pred_image.device, dtype=pred_image.dtype, requires_grad=True)
            dmd_log_dict = {
                "dmdtrain_gradient_norm": torch.tensor(0.0),
                "timestep": torch.tensor(0.0)
            }
            if self._diag_counter % self._diag_interval == 0:
                dmd_log(f"[EXP4] DMD loss 已禁用，返回零 loss")
        else:
            dmd_loss, dmd_log_dict = self.compute_distribution_matching_loss(
                image_or_video=pred_image,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict,
                gradient_mask=gradient_mask,
                denoised_timestep_from=denoised_timestep_from,
                denoised_timestep_to=denoised_timestep_to
            )

        # 日志：generator loss 值
        if self._diag_counter % self._diag_interval == 0:
            dmd_log(f"  generator_loss={dmd_loss.item():.6f} | pred_image shape={list(pred_image.shape)} | "
                    f"gradient_mask={'None' if gradient_mask is None else list(gradient_mask.shape)}")

        # Step 3: Add entropy regularization loss (if enabled)
        if self.entropy_reg_enabled:
            entropy_value = self.generator.model.collect_entropy_losses()
            if entropy_value is not None:
                # Negate to maximize entropy: L_entropy = -mean_entropy
                entropy_loss = -entropy_value
                total_loss = dmd_loss + self.entropy_reg_lambda * entropy_loss
                if self._diag_counter % self._diag_interval == 0:
                    dmd_log(f"  entropy_reg: mean_entropy={entropy_value.item():.4f}, "
                            f"entropy_loss={entropy_loss.item():.4f}, "
                            f"lambda={self.entropy_reg_lambda}, "
                            f"contribution={self.entropy_reg_lambda * entropy_loss.item():.6f}")
                dmd_log_dict["entropy_reg_loss"] = entropy_loss.detach()
                dmd_log_dict["entropy_reg_mean"] = entropy_value.detach()
                return total_loss, dmd_log_dict

        return dmd_loss, dmd_log_dict

    def critic_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Generate image/videos from noise and train the critic with generated samples.
        The noisy input to the generator is backward simulated.
        This removes the need of any datasets during distillation.
        See Sec 4.5 of the DMD2 paper (https://arxiv.org/abs/2405.14867) for details.
        Input:
            - image_or_video_shape: a list containing the shape of the image or video [B, F, C, H, W].
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - clean_latent: a tensor containing the clean latents [B, F, C, H, W]. Need to be passed when no backward simulation is used.
        Output:
            - loss: a scalar tensor representing the generator loss.
            - critic_log_dict: a dictionary containing the intermediate tensors for logging.
        """

        # Step 1: Run generator on backward simulated noisy input
        with torch.no_grad():
            generated_image, _, denoised_timestep_from, denoised_timestep_to = self._run_generator(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                initial_latent=initial_latent
            )

        # Step 2: Compute the fake prediction
        min_timestep = denoised_timestep_to if self.ts_schedule and denoised_timestep_to is not None else self.min_score_timestep
        max_timestep = denoised_timestep_from if self.ts_schedule_max and denoised_timestep_from is not None else self.num_train_timestep
        critic_timestep = self._get_timestep(
            min_timestep,
            max_timestep,
            image_or_video_shape[0],
            image_or_video_shape[1],
            self.num_frame_per_block,
            uniform_timestep=True
        )

        if self.timestep_shift > 1:
            critic_timestep = self.timestep_shift * \
                (critic_timestep / 1000) / (1 + (self.timestep_shift - 1) * (critic_timestep / 1000)) * 1000

        critic_timestep = critic_timestep.clamp(self.min_step, self.max_step)

        critic_noise = torch.randn_like(generated_image)
        noisy_generated_image = self.scheduler.add_noise(
            generated_image.flatten(0, 1),
            critic_noise.flatten(0, 1),
            critic_timestep.flatten(0, 1)
        ).unflatten(0, image_or_video_shape[:2])

        # [R4] critic 也使用处理后的条件
        # asymmetric 模式下 fake_score 接收完整条件，其他模式统一处理
        if self.score_i2v_mode == "asymmetric":
            fake_cond_dict = conditional_dict  # 完整条件
        else:
            fake_cond_dict = self._prepare_score_conditional_dict(conditional_dict)
        _, pred_fake_image = self.fake_score(
            noisy_image_or_video=noisy_generated_image,
            conditional_dict=fake_cond_dict,
            timestep=critic_timestep
        )

        # Step 3: Compute the denoising loss for the fake critic
        if self.args.denoising_loss_type == "flow":
            from utils.wan_wrapper import WanDiffusionWrapper
            flow_pred = WanDiffusionWrapper._convert_x0_to_flow_pred(
                scheduler=self.scheduler,
                x0_pred=pred_fake_image.flatten(0, 1),
                xt=noisy_generated_image.flatten(0, 1),
                timestep=critic_timestep.flatten(0, 1)
            )
            pred_fake_noise = None
        else:
            flow_pred = None
            pred_fake_noise = self.scheduler.convert_x0_to_noise(
                x0=pred_fake_image.flatten(0, 1),
                xt=noisy_generated_image.flatten(0, 1),
                timestep=critic_timestep.flatten(0, 1)
            ).unflatten(0, image_or_video_shape[:2])

        denoising_loss = self.denoising_loss_func(
            x=generated_image.flatten(0, 1),
            x_pred=pred_fake_image.flatten(0, 1),
            noise=critic_noise.flatten(0, 1),
            noise_pred=pred_fake_noise,
            alphas_cumprod=self.scheduler.alphas_cumprod,
            timestep=critic_timestep.flatten(0, 1),
            flow_pred=flow_pred
        )

        # Step 5: Debugging Log
        critic_log_dict = {
            "critic_timestep": critic_timestep.detach()
        }

        return denoising_loss, critic_log_dict

    @torch.no_grad()
    def _prepare_generator_input(self, ode_latent: torch.Tensor, tf=False, causal = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Given a tensor containing the whole ODE sampling trajectories,
        randomly choose an intermediate timestep and return the latent as well as the corresponding timestep.
        Input:
            - ode_latent: a tensor containing the whole ODE sampling trajectories [batch_size, num_denoising_steps, num_frames, num_channels, height, width].
        Output:
            - noisy_input: a tensor containing the selected latent [batch_size, num_frames, num_channels, height, width].
            - timestep: a tensor containing the corresponding timestep [batch_size].
        """
        batch_size, num_denoising_steps, num_frames, num_channels, height, width = ode_latent.shape

        # Step 1: Randomly choose a timestep for each frame
        uniform_timestep = tf or (not causal)
        print(f'uniform_timestep is {uniform_timestep}')
        index = self._get_timestep(
            0,
            len(self.denoising_step_list),
            batch_size,
            num_frames,
            self.num_frame_per_block,
            uniform_timestep=uniform_timestep
        )
        print(f'before self._process_timestep(index), index is {index}')
        if self.args.i2v:
            index[:, 0] = len(self.denoising_step_list) - 1

        noisy_input = torch.gather(
            ode_latent, dim=1,
            index=index.reshape(batch_size, 1, num_frames, 1, 1, 1).expand(
                -1, -1, -1, num_channels, height, width).to(self.device)
        ).squeeze(1)

        timestep = self.denoising_step_list[index].to(self.device)
        print(f'index is {index}, timestep is {timestep}')
    

        return noisy_input, timestep