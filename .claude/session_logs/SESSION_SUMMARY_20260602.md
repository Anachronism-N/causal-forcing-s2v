# Stage3 DMD 14B Training Session Summary
## 日期: 2026-05-16 ~ 2026-06-02
## Session ID: 8de90d84-07ef-447d-b1d4-b47257fe23a5

## 核心成就

### 解决了 backward OOM 问题（经过 30+ 次尝试）
- **根本原因**: gradient checkpoint recomputation 不触发 `saved_tensors_hooks`，导致 backward 内存从 30 GB 暴涨到 74 GB
- **解决方案**: PyTorch 2.1+ `checkpoint(..., context_fn=...)` 参数
  - `context_fn` 返回 `(activation_offload_context(), activation_offload_context())`
  - forward 和 recompute 都在 offload context 内 → 张量都被 offload 到 CPU
  - GPU backward 峰值: ~43 GB（远低于 80 GB 限制）

### 关键代码改动

#### `wan/modules/causal_model.py`
```python
def _checkpoint_context_fn():
    from trainer.distillation import activation_offload_context
    return activation_offload_context(), activation_offload_context()

x = torch.utils.checkpoint.checkpoint(
    block_forward, x, **kwargs,
    use_reentrant=False,
    context_fn=_checkpoint_context_fn,
    determinism_check="none",
)
```

#### `trainer/distillation.py`
- 移除外层 `activation_offload_context` wrapper（context_fn 已处理）
- 每步添加 `gc.collect()` 清理 CPU RAM
- `activation_offload_context`: KV cache (4D, shape[1]>10000) 跳过 offload

#### `utils/distributed.py`
- NCCL timeout 改为读取 `NCCL_TIMEOUT` env var（默认 86400s = 24h）
- `FSDP backward_prefetch=BACKWARD_POST`

#### `configs/stage3_dmd_14b_multinode_32gpu.yaml`
- `generator_cpu_offload: true`（基础 GPU 占用降至 2.42 GB）
- `grad_blocks: -1`（所有帧有梯度，不牺牲训练质量）
- `gradient_checkpointing: true`

#### `scripts/run_stage3_multinode.sh`
- NCCL_TIMEOUT=86400 所有节点统一
- 排除不稳定的 .87 节点（nvidia-peermem 硬件错误）

## 训练运行历史

| 版本 | 结果 | 根因 |
|------|------|------|
| V7-V12 | OOM/API错误 | KV cache offload, use_reentrant 交互 |
| V13-V16 | OOM/超时 | 24 GPU 不够, CephFS 慢, NCCL timeout |
| V17-V30 | backward OOM 74 GiB | saved_tensors_hooks 不拦截 recompute |
| V31-V32 | CheckpointError | context_fn 格式错误 (nullcontext vs symmetric) |
| V33 | ✅ backward 首次成功！运行 5h+ | context_fn 对称修复 |
| V34-V36 | SIGKILL / NCCL 超时 | CPU RAM 累积 / master 节点超时仍是 21600s |
| V37 | 进行中 | 3节点(排除.87), 统一 86400s 超时 |

## GPU 内存分布

```
Before forward:  allocated=2.42 GB   (generator_cpu_offload 生效)
After forward:   allocated=29.75 GB, peak=35.24 GB
After empty_cache: allocated=29.75 GB
backward 完成:   peak ~43 GB          (context_fn 生效!)
```

## Stage 4 S2V 实验索引

| 实验 | 关键 loss | 验证目标 |
|------|-----------|---------|
| A | Audio CFG cosine(1.0) | 基础音频对齐 |
| B | A + 特征蒸馏(0.5) | 中间层监督价值 |
| C | Audio CFG MSE(0.5) | MSE vs cosine |
| D | C + 可学习投影特征蒸馏 | 异构特征空间对齐 |
| F | 纯音频方向教师 CFG | 干净音频梯度 |
| G | 双重 CFG 教师(文本+音频分离) | 解耦引导 |
| J | C + output_distill(1.0) | 直接 x0 蒸馏 |
| K | J + Exp H 预训练初始化 | 预训练价值(轻度) |
| Q | J + Exp P 15k步初始化 | 预训练价值(充分) |

## 训练/推理命令

### Stage 3 多节点训练
```bash
bash scripts/run_stage3_multinode.sh
```

### Stage 4 Exp J 训练
```bash
bash scripts/train_s2v_stage4_exp_j.sh
# 或
torchrun --nproc_per_node=8 train_s2v.py \
    --config_path configs/s2v_stage4_exp_j_output_distill.yaml \
    --logdir outputs/s2v_stage4_exp_j --disable-wandb
```

### Stage 4 S2V 推理
```bash
python inference_s2v.py \
    --config_path configs/s2v_stage4_exp_j_output_distill.yaml \
    --checkpoint_path outputs/s2v_stage4_exp_j/checkpoint_model_001300/model.pt \
    --data_path /path/to/test_s2v_data/ \
    --output_folder outputs/inference/ \
    --wav2vec_path wan_models/chinese-wav2vec2-base
```

## 数据格式

### Stage 4 训练数据 (metadata.jsonl)
```jsonl
{"video_path": "/path/video.mp4", "audio_path": "/path/audio.wav", "ref_image_path": "/path/ref.jpg", "caption": "..."}
```

### Stage 4 推理数据目录结构
```
data_dir/
├── target_crop_info_16-9.json   # [{"file_name": "x.jpg", "audio_file": "x.wav", "caption": "..."}]
├── 16-9/                        # 参考图像
├── audio/                       # .wav 16kHz 单声道
└── gt_video/                    # GT 视频（评测用）
```
