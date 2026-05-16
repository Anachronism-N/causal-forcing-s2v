# Stage3 DMD 14B Multi-Node Training Guide

## Overview

Stage3 DMD (Distribution Matching Distillation) 训练使用 4 节点 × 8 GPU (32 × A800-SXM4-80GB) 集群，
跳过 Stage2 直接从 Stage1 checkpoint 进行 DMD 蒸馏。

**目的**: 验证是否可以跳过 Stage2（ODE 初始化），直接用 Stage1 的自回归模型作为学生模型进行 DMD 蒸馏。

## 架构

| 组件 | 模型 | 角色 | 可训练 | CPU Offload |
|------|------|------|--------|-------------|
| Generator (student) | Wan2.1-I2V-14B (causal) | 自回归生成 | Yes | No |
| Teacher (real_score) | Wan2.1-I2V-14B (bidirectional) | 提供"真实"分数 | No (frozen) | Yes |
| Critic (fake_score) | Wan2.1-I2V-14B (bidirectional) | 学习生成分布 | Yes | Yes |
| Text Encoder | UMT5-XXL | 文本编码 | No | Yes |
| CLIP Encoder | CLIP | I2V 条件 | No | Yes |
| VAE | Wan VAE | 编解码 | No | Yes |

## 集群信息

- **节点**: 4 × NVIDIA A800-SXM4-80GB (8卡/节点)
- **IP**: 28.216.18.217, 28.216.19.30, 28.216.19.154, 28.216.19.87
- **网络**: RoCE v2 (100Gbps), 接口 bond1
- **文件系统**: CephFS (/apdcephfs_gy2)
- **RAM**: 2TB/节点, 144核 CPU
- **Python 环境**: torch-base (/opt/conda/envs/torch-base), PyTorch 2.9.1, Python 3.12

## 已修复的问题

### 1. Conda 环境问题
**问题**: 原脚本使用 `activate_conda.sh` 激活 `longlive` 环境，但该脚本在非交互式 SSH 中挂起。  
**修复**: 使用节点本地的 `torch-base` 环境（默认已通过 .bashrc 激活），无需额外 activate。

### 2. 数据路径错误
**问题**: `data_path` 指向不存在的 `/apdcephfs/wx_feature/...`。  
**修复**: 改为 `/apdcephfs_gy2/share_302533218/cedricnie/data/lmdb_wan21_t2v`。

### 3. NCCL 网络接口配置
**问题**: `NCCL_SOCKET_IFNAME=bond0,eth0`，但节点 IP 在 `bond1` 接口上。  
**修复**: 改为 `NCCL_SOCKET_IFNAME=bond1`。

### 4. Hostname 冲突导致 init_process_group hang (关键 Bug)
**问题**: 所有4个节点的 hostname 相同（`TENCENT64.site`），但每个节点的 `/etc/hosts` 将其映射到**自己的 IP**。
torchrun rendezvous 后自动设置 `MASTER_ADDR=TENCENT64.site`。当 rank 0 在 node 4 (28.216.19.87) 时，
其他节点尝试连接 `TENCENT64.site:port` 会解析到自己的 IP 而不是 rank 0 的 IP，导致永久 hang。  
**修复**: 在 `utils/distributed.py` 的 `launch_distributed_job()` 中添加了 `_resolve_master_ip()` 函数。
该函数检测 hostname 冲突场景（hostname 解析到本机 IP），通过共享文件系统广播 rank 0 的真实 IP：
- rank 0: 获取本机 bond1 IP，写入共享文件 `$LOGDIR/.rank0_ip_{run_id}_{port}`
- 其他 rank: 等待并读取该文件获取 rank 0 的真实 IP

### 5. Python 依赖缺失
**问题**: 节点上缺少 easydict, ftfy, diffusers, omegaconf, open_clip_torch 等包。  
**修复**: 在所有4个节点上安装了必要的 Python 包。

## 运行方法

### 启动训练

```bash
# SSH 到 master 节点
ssh 28.216.18.217

# 启动训练（后台运行）
cd /apdcephfs_gy2/share_303214315/cedricnie/develop/causal-forcing-it2v
nohup bash scripts/run_stage3_multinode.sh > /tmp/stage3_launch.log 2>&1 &

# 或前台运行（可以看日志）
bash scripts/run_stage3_multinode.sh
```

### 监控训练

```bash
# 查看主日志
tail -f /tmp/stage3_launch.log

# 查看训练日志
tail -f outputs/stage3_dmd_14b_skip_stage2_multinode/train_*.log

# 查看 GPU 使用
nvidia-smi

# 查看各节点状态
for node in 28.216.18.217 28.216.19.30 28.216.19.154 28.216.19.87; do
    echo "=== $node ===";
    ssh $node "nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -2";
done
```

### 手动管理占卡

```bash
bash scripts/manage_testtouch.sh status   # 查看状态
bash scripts/manage_testtouch.sh stop     # 停止占卡
bash scripts/manage_testtouch.sh start    # 启动占卡
```

## 配置文件

- **训练配置**: `configs/stage3_dmd_14b_multinode_32gpu.yaml`
- **启动脚本**: `scripts/run_stage3_multinode.sh`
- **占卡管理**: `scripts/manage_testtouch.sh`

## 关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| generator_ckpt | stage1_1900.pt (62GB) | 学生模型 checkpoint |
| grad_blocks | 1 | 只有最后1个block(4帧)有梯度 |
| batch_size | 1 | 最小化显存 |
| max_iters | 500 | 总训练步数 |
| dfake_gen_update_ratio | 5 | 每5步更新一次生成器 |
| lr | 2e-6 | 生成器学习率 |
| lr_critic | 4e-7 | Critic 学习率 |
| sharding_strategy | full | FSDP full shard |

## 已知限制

1. **模型加载极慢**: 每个进程需要从 CephFS 加载 3×14B 模型 + 62GB checkpoint，
   CephFS 读速度仅 ~14 MB/s，首次启动需要 **1-2 小时** 才能完成模型加载。
2. **A800 80GB vs H20 96GB**: 配置原为 96GB 设计，在 80GB 卡上可能出现 OOM。
   如果 OOM，可尝试降低分辨率或开启 `kv_cache_offload: true`。
3. **无自动 checkpoint resume**: 需手动修改 `generator_ckpt` 路径。

## 修改的文件清单

1. `configs/stage3_dmd_14b_multinode_32gpu.yaml` - 修正数据路径，更新GPU型号注释
2. `scripts/run_stage3_multinode.sh` - 修正环境激活、NCCL配置、添加LOGDIR环境变量
3. `utils/distributed.py` - 添加 `_resolve_master_ip()` 修复 hostname 冲突问题
