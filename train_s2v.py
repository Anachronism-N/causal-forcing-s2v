"""Stage 4 S2V (Speech-to-Video) 训练入口。

使用 distillation_s2v.Trainer 替代默认的 ScoreDistillationTrainer，
加载音频模块和 InfiniteTalk 教师模型进行 DMD 蒸馏。

用法:
    torchrun --nproc_per_node=8 train_s2v.py \
        --config_path configs/s2v_stage4_audio_dmd.yaml \
        --logdir outputs/s2v_stage4 \
        --disable-wandb
"""
import argparse
import os
import time
import torch
from omegaconf import OmegaConf
import wandb


def log(message):
    print(
        f"[{time.strftime('%F %T')}] [train_s2v.py pid={os.getpid()} "
        f"rank={os.environ.get('RANK', '?')} local_rank={os.environ.get('LOCAL_RANK', '?')}] "
        f"{message}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Stage 4 S2V Audio DMD Training")
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--no_visualize", action="store_true")
    parser.add_argument("--logdir", type=str, default="", help="Path to the directory to save logs")
    parser.add_argument("--wandb-save-dir", type=str, default="", help="Path to the directory to save wandb logs")
    parser.add_argument("--disable-wandb", action="store_true")

    args = parser.parse_args()
    log(f"args parsed: config_path={args.config_path}, logdir={args.logdir}, disable_wandb={args.disable_wandb}")

    log(f"loading config from {args.config_path}")
    config = OmegaConf.load(args.config_path)
    log("loading default config from configs/default_config.yaml")
    default_config = OmegaConf.load("configs/default_config.yaml")
    config = OmegaConf.merge(default_config, config)
    log("config merge complete")

    config.no_save = args.no_save
    config.no_visualize = args.no_visualize
    config_name = os.path.basename(args.config_path).split(".")[0]
    config.config_name = config_name
    config.logdir = args.logdir
    config.wandb_save_dir = args.wandb_save_dir
    config.disable_wandb = args.disable_wandb

    # 打印关键配置
    log(f"config_name={config_name}")
    log(f"use_audio={getattr(config, 'use_audio', False)}")
    log(f"i2v={getattr(config, 'i2v', False)}, causal={getattr(config, 'causal', True)}")
    log(f"generator_ckpt={getattr(config, 'generator_ckpt', 'N/A')}")
    log(f"real_name={getattr(config, 'real_name', 'N/A')}, fake_name={getattr(config, 'fake_name', 'N/A')}")
    log(f"real_model_dir={getattr(config, 'real_model_dir', 'N/A')}")
    log(f"infinitetalk_weight={getattr(config, 'infinitetalk_weight', 'N/A')}")
    log(f"wav2vec_path={getattr(config, 'wav2vec_path', 'N/A')}")
    log(f"data_path={getattr(config, 'data_path', 'N/A')}")
    log(f"lr={getattr(config, 'lr', 'N/A')}, lr_critic={getattr(config, 'lr_critic', 'N/A')}, audio_lr={getattr(config, 'audio_lr', 'N/A')}, base_lr={getattr(config, 'base_lr', 'N/A')}")
    log(f"batch_size={config.batch_size}, total_batch_size={config.total_batch_size}")
    log(f"max_iters={getattr(config, 'max_iters', 'N/A')}, log_iters={getattr(config, 'log_iters', 'N/A')}")
    log(f"distribution_loss={getattr(config, 'distribution_loss', 'N/A')}")
    log(f"denoising_step_list={getattr(config, 'denoising_step_list', 'N/A')}")
    log(f"num_frame_per_block={getattr(config, 'num_frame_per_block', 1)}")
    log(f"image_or_video_shape={config.image_or_video_shape}")
    log(f"audio_feat_align_weight={getattr(config, 'audio_feat_align_weight', 0.0)}")
    log(f"audio_cfg_loss_weight={getattr(config, 'audio_cfg_loss_weight', 0.0)}")
    log(f"audio_only_cfg={getattr(config, 'audio_only_cfg', False)}")

    # 检查关键路径是否存在
    _check_paths(config)

    # 使用 S2V distillation trainer 或 audio pretrain trainer
    trainer_type = getattr(config, 'trainer_type', 'distillation')
    if trainer_type == 'audio_pretrain':
        log("importing trainer.audio_pretrain_s35.AudioPretrainTrainer")
        from trainer.audio_pretrain_s35 import AudioPretrainTrainer
        log("constructing AudioPretrainTrainer (Stage 3.5)")
        trainer = AudioPretrainTrainer(config)
    elif trainer_type == 'audio_finetune':
        log("importing trainer.audio_finetune_s35.AudioFinetuneTrainer")
        from trainer.audio_finetune_s35 import AudioFinetuneTrainer
        log("constructing AudioFinetuneTrainer (Stage 3.5 two-phase)")
        trainer = AudioFinetuneTrainer(config)
    else:
        log("importing trainer.distillation_s2v.Trainer")
        from trainer.distillation_s2v import Trainer
        log("constructing S2V Trainer")
        trainer = Trainer(config)

    log("trainer constructed, entering train()")
    trainer.train()
    log("train() finished")

    wandb.finish()
    log("done")


def _check_paths(config):
    """检查关键路径是否存在，提前报错避免等 FSDP 初始化完再挂。"""
    checks = [
        ("generator_ckpt", getattr(config, "generator_ckpt", None)),
        ("data_path", getattr(config, "data_path", None)),
    ]
    # wan_models symlink
    if not os.path.exists("wan_models"):
        log("WARNING: wan_models symlink not found in cwd. "
            "Run: ln -s /apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models ./wan_models")

    for name, path in checks:
        if path and not os.path.exists(path):
            log(f"WARNING: {name} path does not exist: {path}")
        elif path:
            log(f"CHECK OK: {name} = {path}")


if __name__ == "__main__":
    main()
