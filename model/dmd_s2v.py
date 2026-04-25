from pipeline import SelfForcingTrainingPipeline
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict
import torch
import os
import time

from model.base_s2v import SelfForcingModel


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

        # 音频模块：已在 CausalWanModel.__init__ 中通过 model_init_kwargs 初始化
        # （AudioProjModel + AudioCrossAttention，对齐 InfiniteTalk 架构）
        self.use_audio = getattr(args, "use_audio", False)
        if self.use_audio:
            model = self.generator.model
            assert hasattr(model, 'audio_proj'), (
                "[S2V] 学生模型缺少 audio_proj 模块！"
                "请确保 model_init_kwargs 中包含 use_audio: true"
            )
            from wan.modules.audio_proj import AudioProjModel
            assert isinstance(model.audio_proj, AudioProjModel), (
                f"[S2V] audio_proj 类型错误: {type(model.audio_proj).__name__}，"
                f"期望 AudioProjModel。请检查 model_init_kwargs 配置。"
            )
            dmd_log(f"[S2V] 音频模块已确认: AudioProjModel + AudioCrossAttention (对齐 InfiniteTalk)")

        # ===== 音频对齐 loss 配置 =====
        # audio_feat_align_weight > 0 时启用中间层特征对齐 loss（L2 蒸馏）
        # audio_cfg_loss_weight > 0 时启用 Audio CFG 方向对齐 loss（cosine similarity）
        # 默认均为 0.0，不影响当前已启动的训练；新实验通过 yaml 开启
        self.audio_feat_align_weight = getattr(args, 'audio_feat_align_weight', 0.0)
        self.audio_cfg_loss_weight = getattr(args, 'audio_cfg_loss_weight', 0.0)
        # 选取 block 4,9,14,19,24,29（共6层，间隔5），覆盖浅/中/深层
        # 参考 FitD / KD 相关工作，避免只取顶层（语义过强）或底层（泛化差）
        self.audio_feat_align_layers = getattr(args, 'audio_feat_align_layers', [4, 9, 14, 19, 24, 29])

        # 用于捕获 audio_cross_attn 输出的 hook 存储（每次 forward 前清空）
        self._student_audio_feats: Dict[int, torch.Tensor] = {}
        self._teacher_audio_feats: Dict[int, torch.Tensor] = {}
        self._student_hooks = []
        self._teacher_hooks = []

        # 仅当两个 loss 均需要时才注册 hook（延迟到 FSDP wrap 后执行，见 _setup_audio_feat_hooks）
        self._audio_hooks_registered = False

        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()
            self.fake_score.enable_gradient_checkpointing()

        # 实验控制标记
        self.exp_disable_dmd_loss = getattr(args, 'exp_disable_dmd_loss', False)
        self.exp_perturb_fake_score = getattr(args, 'exp_perturb_fake_score', 0.0)
        self._diag_counter = 0  # 诊断日志计数器
        self._diag_interval = 5  # 每 5 步打印一次详细诊断

        # Exp C/D: MSE variant of audio_cfg_loss (replaces cosine similarity)
        self.audio_cfg_loss_type = getattr(args, 'audio_cfg_loss_type', 'cosine')  # 'cosine' or 'mse'

        # Exp D: Learnable projection for feat_align (replaces adaptive_avg_pool1d)
        self.use_learnable_feat_proj = getattr(args, 'use_learnable_feat_proj', False)
        if self.use_learnable_feat_proj:
            teacher_dim = getattr(args, 'teacher_dim', 5120)
            student_dim = getattr(args, 'student_dim', 1536)
            self.feat_align_proj = torch.nn.Linear(teacher_dim, student_dim)
            torch.nn.init.xavier_uniform_(self.feat_align_proj.weight)
            torch.nn.init.zeros_(self.feat_align_proj.bias)
            dmd_log(f"[Feat Align] Learnable projection: Linear({teacher_dim}, {student_dim})")

        # Exp F: Teacher pure-audio CFG
        self.teacher_audio_only_cfg = getattr(args, 'teacher_audio_only_cfg', False)

        # Exp G: Teacher dual-CFG
        self.teacher_dual_cfg = getattr(args, 'teacher_dual_cfg', False)
        self.teacher_text_guidance_scale = getattr(args, 'teacher_text_guidance_scale', 3.0)
        self.teacher_audio_guidance_scale = getattr(args, 'teacher_audio_guidance_scale', 3.0)

        # Exp J: Output-level distillation — MSE(student_x0, teacher_x0)
        self.output_distill_weight = getattr(args, 'output_distill_weight', 0.0)
        if self.output_distill_weight > 0:
            dmd_log(f"[Exp J] Output distillation enabled: weight={self.output_distill_weight}")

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
        


    def _setup_audio_feat_hooks(self):
        """在 FSDP wrap 后注册 audio_cross_attn forward hook，捕获指定层的输出。

        由于 FSDP 在 __init__ 之后才 wrap 子模块，hook 必须延迟到第一次 forward
        时才能正确绑定到已 wrap 的模块上。
        仅当 audio_feat_align_weight > 0 时才注册 hook。
        """
        if self._audio_hooks_registered:
            return
        if not self.use_audio or self.audio_feat_align_weight <= 0.0:
            self._audio_hooks_registered = True
            return

        def _make_student_hook(layer_idx):
            def hook(module, input, output):
                # output: [B, L, C]，直接保存
                self._student_audio_feats[layer_idx] = output
            return hook

        def _make_teacher_hook(layer_idx):
            def hook(module, input, output):
                self._teacher_audio_feats[layer_idx] = output
            return hook

        # 学生模型：FSDP wrap 后用 named_modules() 遍历，按名称匹配 blocks.N.audio_cross_attn
        # 不能直接取 .blocks 属性，因为 FSDP 后模块被封装在多层 wrapper 里
        student_registered = 0
        for name, module in self.generator.named_modules():
            # 匹配形如 "blocks.4.audio_cross_attn" 或 "model.blocks.4.audio_cross_attn"
            parts = name.split('.')
            if parts[-1] == 'audio_cross_attn':
                # 找到 blocks.N 中的 N
                for i, p in enumerate(parts):
                    if p == 'blocks' and i + 1 < len(parts) and parts[i+1].isdigit():
                        layer_idx = int(parts[i+1])
                        if layer_idx in self.audio_feat_align_layers:
                            h = module.register_forward_hook(_make_student_hook(layer_idx))
                            self._student_hooks.append(h)
                            student_registered += 1
                        break
        dmd_log(f"[Audio Feat Align] 学生模型 hook 注册完成，目标层: {self.audio_feat_align_layers}，"
                f"实际注册: {student_registered} 个")

        # 教师模型：同样用 named_modules() 遍历
        teacher_registered = 0
        for name, module in self.real_score.named_modules():
            parts = name.split('.')
            if parts[-1] == 'audio_cross_attn':
                for i, p in enumerate(parts):
                    if p == 'blocks' and i + 1 < len(parts) and parts[i+1].isdigit():
                        layer_idx = int(parts[i+1])
                        if layer_idx in self.audio_feat_align_layers:
                            h = module.register_forward_hook(_make_teacher_hook(layer_idx))
                            self._teacher_hooks.append(h)
                            teacher_registered += 1
                        break
        dmd_log(f"[Audio Feat Align] 教师模型 hook 注册完成，实际注册: {teacher_registered} 个")

        self._audio_hooks_registered = True

    def _compute_audio_feat_align_loss(self) -> torch.Tensor:
        """计算学生/教师模型的 audio_cross_attn 输出的特征对齐 loss。

        对 self.audio_feat_align_layers 中所有层的特征取平均 loss。
        use_learnable_feat_proj=True 时使用可学习 Linear 投影（Exp D）；
        否则使用原始 L2 normalize + adaptive_avg_pool1d 方案。

        Returns:
            feat_loss: 标量 tensor
        """
        if not self._student_audio_feats or not self._teacher_audio_feats:
            return torch.tensor(0.0, device=next(self.generator.parameters()).device)

        losses = []
        for layer_idx in self.audio_feat_align_layers:
            s_feat = self._student_audio_feats.get(layer_idx, None)
            t_feat = self._teacher_audio_feats.get(layer_idx, None)
            if s_feat is None or t_feat is None:
                continue

            if self.use_learnable_feat_proj:
                # Exp D: learnable projection, no L2 normalize
                # Run projection in native dtype (bf16) to match Linear weights,
                # then cast to float32 for MSE loss computation
                proj_dtype = next(self.feat_align_proj.parameters()).dtype
                t_feat_proj = t_feat.to(dtype=proj_dtype).detach()  # [B, L_t, C_t]

                # Channel alignment: Linear(C_t -> C_s)
                t_proj = self.feat_align_proj(t_feat_proj)  # [B, L_t, C_s]

                # Cast to float32 for loss
                t_proj = t_proj.float()
                s_feat = s_feat.float()  # [B, L_s, C_s]

                # Sequence alignment: take teacher tokens for student's frame range
                L_s = s_feat.shape[1]
                L_t = t_proj.shape[1]
                if L_s < L_t:
                    # Student processes a causal block (subset of frames)
                    # Take last L_s tokens from teacher (same frame range)
                    t_proj = t_proj[:, L_t - L_s:, :]
                elif L_s > L_t:
                    # Rare fallback: pool to match
                    t_proj = F.adaptive_avg_pool1d(
                        t_proj.transpose(1, 2), L_s).transpose(1, 2)

                losses.append(F.mse_loss(s_feat, t_proj))
            else:
                # Original: L2 normalize + adaptive_avg_pool1d
                # 形状：学生 [B, L_s, C_s]，教师 [B, L_t, C_t]
                s_norm = F.normalize(s_feat.float(), dim=-1)  # [B, L_s, C_s]
                t_norm = F.normalize(t_feat.float().detach(), dim=-1)  # [B, L_t, C_t]

                # Step 1: 对齐通道维度 C_t -> C_s
                if s_norm.shape[-1] != t_norm.shape[-1]:
                    t_norm = F.adaptive_avg_pool1d(t_norm, s_norm.shape[-1])

                # Step 2: 对齐序列维度 L_t -> L_s
                if s_norm.shape[1] != t_norm.shape[1]:
                    t_norm = F.adaptive_avg_pool1d(
                        t_norm.transpose(1, 2), s_norm.shape[1]
                    ).transpose(1, 2)

                losses.append(F.mse_loss(s_norm, t_norm))

        if not losses:
            return torch.tensor(0.0, device=next(self.generator.parameters()).device)
        return torch.stack(losses).mean()

    def _compute_audio_cfg_loss(
        self,
        pred_real_with_audio: torch.Tensor,
        pred_real_no_audio: torch.Tensor,
        pred_fake_with_audio: torch.Tensor,
        pred_fake_no_audio: torch.Tensor,
    ) -> torch.Tensor:
        """计算 Audio CFG 方向对齐 loss（cosine similarity）。

        教师的音频引导方向 = pred_real_with_audio - pred_real_no_audio
        学生的音频引导方向 = pred_fake_with_audio - pred_fake_no_audio

        用 cosine similarity 衡量两个方向的对齐程度，参考 SDXL-Turbo 的 CFG distillation。
        cosine loss = 1 - cosine_similarity，范围 [0, 2]，最小化即对齐方向。

        Args:
            pred_real_with_audio: 教师有音频的 x0 预测 [B, F, C, H, W]
            pred_real_no_audio:   教师无音频的 x0 预测 [B, F, C, H, W]
            pred_fake_with_audio: 学生/critic 有音频的 x0 预测 [B, F, C, H, W]
            pred_fake_no_audio:   学生/critic 无音频的 x0 预测 [B, F, C, H, W]

        Returns:
            cfg_loss: 标量 tensor
        """
        # 计算音频引导方向
        teacher_audio_dir = (pred_real_with_audio - pred_real_no_audio).float()  # [B, F, C, H, W]
        student_audio_dir = (pred_fake_with_audio - pred_fake_no_audio).float()  # [B, F, C, H, W]

        # 展平为 [B, -1]，逐样本计算
        B = teacher_audio_dir.shape[0]
        t_flat = teacher_audio_dir.view(B, -1).detach()  # 教师不参与梯度
        s_flat = student_audio_dir.view(B, -1)

        if self.audio_cfg_loss_type == 'mse':
            # Exp C/D: MSE on L2-normalized directions
            cfg_loss = F.mse_loss(
                F.normalize(s_flat, dim=-1),
                F.normalize(t_flat, dim=-1)
            )
        else:
            # Original: cosine similarity loss
            cos_sim = F.cosine_similarity(s_flat, t_flat, dim=-1)  # [B]
            cfg_loss = (1.0 - cos_sim).mean()
        return cfg_loss

    def _build_no_audio_dict(self, conditional_dict: dict) -> dict:
        """构造无音频条件的 conditional_dict（用于 CFG loss 计算）。

        将 audio_emb_raw / audio_emb_it / audio_emb 均置零或移除，
        其他条件（文本、图像）保持不变。
        """
        no_audio_dict = dict(conditional_dict)
        # 对于学生（WanDiffusionWrapper）：用零值替换原始 wav2vec2 特征
        if 'audio_emb_raw' in no_audio_dict:
            no_audio_dict['audio_emb_raw'] = torch.zeros_like(
                no_audio_dict['audio_emb_raw'])
        # 对于教师（InfiniteTalkWrapper）：用零值替换 InfiniteTalk 格式的音频
        if 'audio_emb_it' in no_audio_dict:
            no_audio_dict['audio_emb_it'] = torch.zeros_like(
                no_audio_dict['audio_emb_it'])
        # 通用音频 embedding（投影后的）
        if 'audio_emb' in no_audio_dict:
            no_audio_dict['audio_emb'] = torch.zeros_like(
                no_audio_dict['audio_emb'])
        return no_audio_dict

    def _build_no_text_dict(self, conditional_dict: dict, negative_prompt_embeds: torch.Tensor) -> dict:
        """构造无真实文本条件的 conditional_dict（用于 dual-CFG pred_no_text 计算）。

        将 prompt_embeds 替换为预计算的 negative_prompt 文本嵌入，
        其他条件（音频、图像）保持不变。

        Args:
            conditional_dict: 包含真实文本 + 真实音频的条件字典
            negative_prompt_embeds: [B, seq_len, dim] negative prompt 文本嵌入
        """
        no_text_dict = dict(conditional_dict)
        no_text_dict['prompt_embeds'] = negative_prompt_embeds
        return no_text_dict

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
        normalization: bool = True,
        compute_audio_cfg: bool = False,
        negative_prompt_embeds: torch.Tensor = None,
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
            - compute_audio_cfg: if True, also compute no-audio predictions for Audio CFG loss.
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

        if self.teacher_dual_cfg:
            # Exp G: Dual-CFG -- 3 teacher forward passes
            assert negative_prompt_embeds is not None, \
                "teacher_dual_cfg requires negative_prompt_embeds"
            # pred_no_text: negative_prompt + real audio
            no_text_dict = self._build_no_text_dict(real_cond_dict, negative_prompt_embeds)
            _, pred_real_no_text = self.real_score(
                noisy_image_or_video=noisy_image_or_video,
                conditional_dict=no_text_dict,
                timestep=timestep
            )
            # pred_no_audio: real text + zeroed audio
            no_audio_dict = self._build_no_audio_dict(real_cond_dict)
            _, pred_real_no_audio = self.real_score(
                noisy_image_or_video=noisy_image_or_video,
                conditional_dict=no_audio_dict,
                timestep=timestep
            )
            pred_real_image = (
                pred_real_image_cond
                + self.teacher_text_guidance_scale * (pred_real_image_cond - pred_real_no_text)
                + self.teacher_audio_guidance_scale * (pred_real_image_cond - pred_real_no_audio)
            )
        elif self.teacher_audio_only_cfg:
            # Exp F: Pure-audio CFG -- teacher unconditional = real text + zeroed audio
            audio_only_uncond_dict = self._build_no_audio_dict(real_cond_dict)
            _, pred_real_image_uncond = self.real_score(
                noisy_image_or_video=noisy_image_or_video,
                conditional_dict=audio_only_uncond_dict,
                timestep=timestep
            )
            pred_real_image = pred_real_image_cond + (
                pred_real_image_cond - pred_real_image_uncond
            ) * self.real_guidance_scale
        else:
            # Original: standard CFG with unconditional_dict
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

        kl_log_dict = {
            "dmdtrain_gradient_norm": torch.mean(torch.abs(grad)).detach(),
            "timestep": timestep.detach()
        }

        # Exp J: store teacher x0 pred + noisy_latent + timestep for output distillation
        if self.output_distill_weight > 0:
            kl_log_dict['_output_distill'] = {
                'teacher_x0': pred_real_image_cond.detach(),
                'noisy_latent': noisy_image_or_video.detach(),
                'timestep': timestep.detach(),
            }

        # ===== Audio CFG 附加推理 =====
        # 注意：audio_cfg_loss 要求 fake_score 也具备音频能力才有意义。
        # 当 fake_score 是 Wan-1.3B（无音频）时，有无音频对其输出无影响，
        # 导致 pred_fake_with_audio ≈ pred_fake_no_audio，student_audio_dir ≈ 0，
        # cosine_similarity(0, teacher_dir) = 0，loss 恒为 1.0，无任何有效梯度。
        # 因此只在 use_teacher_as_critic=True 时（fake_score 有音频能力）才启用此 loss。
        use_teacher_as_critic = getattr(self, 'use_teacher_as_critic', False)
        if compute_audio_cfg and self.audio_cfg_loss_weight > 0.0 and use_teacher_as_critic:
            no_audio_real_dict = self._build_no_audio_dict(real_cond_dict)
            no_audio_fake_dict = self._build_no_audio_dict(fake_cond_dict)
            _, pred_real_no_audio = self.real_score(
                noisy_image_or_video=noisy_image_or_video,
                conditional_dict=no_audio_real_dict,
                timestep=timestep
            )
            _, pred_fake_no_audio = self.fake_score(
                noisy_image_or_video=noisy_image_or_video,
                conditional_dict=no_audio_fake_dict,
                timestep=timestep
            )
            kl_log_dict['_audio_cfg_preds'] = {
                'pred_real_with_audio': pred_real_image_cond,
                'pred_real_no_audio': pred_real_no_audio,
                'pred_fake_with_audio': pred_fake_image_cond,
                'pred_fake_no_audio': pred_fake_no_audio,
            }
        elif compute_audio_cfg and self.audio_cfg_loss_weight > 0.0 and not use_teacher_as_critic:
            dmd_log(f"[Audio CFG] WARNING: fake_score 无音频能力，audio_cfg_loss 已跳过。"
                    f"请设置 use_teacher_as_critic=True 或将 audio_cfg_loss_weight 设为 0.0")

        return grad, kl_log_dict

    def compute_distribution_matching_loss(
        self,
        image_or_video: torch.Tensor,
        conditional_dict: dict,
        unconditional_dict: dict,
        gradient_mask: Optional[torch.Tensor] = None,
        denoised_timestep_from: int = 0,
        denoised_timestep_to: int = 0,
        compute_audio_cfg: bool = False,
        negative_prompt_embeds: torch.Tensor = None,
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
                unconditional_dict=unconditional_dict,
                compute_audio_cfg=compute_audio_cfg,
                negative_prompt_embeds=negative_prompt_embeds,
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
        initial_latent: torch.Tensor = None,
        negative_prompt_embeds: torch.Tensor = None,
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
        # 延迟注册 audio feat hook（需在 FSDP wrap 后、_run_generator 之前执行）
        # 必须在 _run_generator 之前注册，才能捕获 generator forward 中的 student 特征
        if self.use_audio and self.audio_feat_align_weight > 0.0:
            self._setup_audio_feat_hooks()

        # 每次 forward 前清空 hook 缓存
        self._student_audio_feats.clear()
        self._teacher_audio_feats.clear()

        # Step 1: Unroll generator to obtain fake videos
        # _run_generator 执行 student forward，student hooks 在此捕获中间层特征
        pred_image, gradient_mask, denoised_timestep_from, denoised_timestep_to = self._run_generator(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            initial_latent=initial_latent
        )
        # NOTE: _student_audio_feats 在此已被 student hooks 填充，不能再 clear
        # _teacher_audio_feats 将在后续 real_score forward（_compute_kl_grad）中填充

        # Step 2: Compute the DMD loss
        self._diag_counter += 1  # 在 generator_loss 中统一递增诊断计数器
        compute_audio_cfg = (self.use_audio and self.audio_cfg_loss_weight > 0.0)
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
                denoised_timestep_to=denoised_timestep_to,
                compute_audio_cfg=compute_audio_cfg,
                negative_prompt_embeds=negative_prompt_embeds,
            )

        total_loss = dmd_loss

        # ===== 音频特征对齐 loss =====
        if self.use_audio and self.audio_feat_align_weight > 0.0:
            feat_loss = self._compute_audio_feat_align_loss()
            total_loss = total_loss + self.audio_feat_align_weight * feat_loss
            dmd_log_dict['audio_feat_align_loss'] = feat_loss.detach()
            if self._diag_counter % self._diag_interval == 0:
                dmd_log(f"  audio_feat_align_loss={feat_loss.item():.6f} (w={self.audio_feat_align_weight})")

        # ===== Exp J: Output-level distillation loss =====
        if self.output_distill_weight > 0 and '_output_distill' in dmd_log_dict:
            od = dmd_log_dict.pop('_output_distill')
            teacher_x0 = od['teacher_x0']       # [B, F, C, H, W]
            noisy_latent = od['noisy_latent']    # [B, F, C, H, W]
            od_timestep = od['timestep']          # [B, F]
            # Generator forward on the same noisy_latent (with grad)
            _, student_x0 = self.generator(
                noisy_image_or_video=noisy_latent,
                conditional_dict=conditional_dict,
                timestep=od_timestep
            )
            output_distill_loss = F.mse_loss(student_x0.float(), teacher_x0.float())
            total_loss = total_loss + self.output_distill_weight * output_distill_loss
            dmd_log_dict['output_distill_loss'] = output_distill_loss.detach()
            if self._diag_counter % self._diag_interval == 0:
                dmd_log(f"  output_distill_loss={output_distill_loss.item():.6f} (w={self.output_distill_weight})")

        # ===== Audio CFG 方向对齐 loss =====
        if compute_audio_cfg and '_audio_cfg_preds' in dmd_log_dict:
            cfg_preds = dmd_log_dict.pop('_audio_cfg_preds')
            cfg_loss = self._compute_audio_cfg_loss(
                pred_real_with_audio=cfg_preds['pred_real_with_audio'],
                pred_real_no_audio=cfg_preds['pred_real_no_audio'],
                pred_fake_with_audio=cfg_preds['pred_fake_with_audio'],
                pred_fake_no_audio=cfg_preds['pred_fake_no_audio'],
            )
            total_loss = total_loss + self.audio_cfg_loss_weight * cfg_loss
            dmd_log_dict['audio_cfg_loss'] = cfg_loss.detach()
            if self._diag_counter % self._diag_interval == 0:
                dmd_log(f"  audio_cfg_loss={cfg_loss.item():.6f} (w={self.audio_cfg_loss_weight})")

        # 日志：generator loss 值
        if self._diag_counter % self._diag_interval == 0:
            dmd_log(f"  generator_loss={dmd_loss.item():.6f} | total_loss={total_loss.item():.6f} | "
                    f"pred_image shape={list(pred_image.shape)} | "
                    f"gradient_mask={'None' if gradient_mask is None else list(gradient_mask.shape)}")

        return total_loss, dmd_log_dict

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
