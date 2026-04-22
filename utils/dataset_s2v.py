"""
S2V (Speech-to-Video) 数据集类。

读取 metadata.jsonl 格式的音频-视频数据集，用于 Stage 4 DMD 蒸馏训练。
支持在线视频编码和音频 Wav2Vec2 特征提取。
也包含 S2V 推理用的 TextImageAudioPairInferenceDataset。
"""

import json
import os
import random
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.io as io
from PIL import Image


class TextVideoAudioPairDataset(Dataset):
    """音频-视频-参考图像 联合数据集。
    
    从 metadata.jsonl 读取数据条目，支持：
    1. 视频加载并 VAE 编码为 latent
    2. 音频 Wav2Vec2 特征提取
    3. 参考图像加载（说话人第一帧）
    4. 音频 drop（CFG 训练）
    
    Args:
        path: metadata.jsonl 文件路径
        wav2vec_path: Wav2Vec2 模型路径
        target_area: [W, H] 目标分辨率
        teacher_len: latent 帧数（默认 21）
        fps: 视频帧率（默认 16）
        audio_drop_ratio: 音频随机置零概率（默认 0.1）
    """
    
    def __init__(
        self,
        path: str,
        wav2vec_path: str = "wan_models/chinese-wav2vec2-base",
        target_area=None,
        teacher_len: int = 21,
        fps: int = 16,
        audio_drop_ratio: float = 0.1,
    ):
        super().__init__()
        self.path = path
        self.wav2vec_path = wav2vec_path
        self.target_area = target_area or [832, 480]
        self.teacher_len = teacher_len
        self.fps = fps
        self.audio_drop_ratio = audio_drop_ratio
        self.vae_scale = 4  # VAE temporal compression
        
        # 计算目标像素帧数
        # latent 帧数 teacher_len=21: 像素帧数 = (21-1)*4+1 = 81
        self.num_pixel_frames = (teacher_len - 1) * self.vae_scale + 1
        # 音频帧数 = 1(首帧) + 4*(teacher_len-1)(后续帧) = 81
        self.num_audio_frames = 1 + self.vae_scale * (teacher_len - 1)
        
        # 加载 metadata
        self.meta = []
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    self.meta.append(json.loads(line))
        
        print(f"[S2V Dataset] Loaded {len(self.meta)} samples from {path}")
        print(f"[S2V Dataset] Target: {self.target_area[0]}x{self.target_area[1]}, "
              f"{teacher_len} latent frames, {self.num_pixel_frames} pixel frames")
        
        # Wav2Vec2 编码器（懒加载）
        self._wav2vec = None
        self._wav_feature_extractor = None
        
        # 图像预处理
        self.img_transform = transforms.Compose([
            transforms.Resize((self.target_area[1], self.target_area[0]),
                            interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
    
    def _ensure_wav2vec(self):
        """懒加载 Wav2Vec2 模型（避免每个 worker 都在 __init__ 时加载）。"""
        if self._wav2vec is None:
            from wan.models.wav2vec import Wav2VecModel
            from transformers import Wav2Vec2FeatureExtractor
            self._wav2vec = Wav2VecModel.from_pretrained(self.wav2vec_path)
            self._wav2vec.feature_extractor._freeze_parameters()
            self._wav2vec.eval()
            self._wav_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
                self.wav2vec_path)
            print(f"[S2V Dataset] Wav2Vec2 loaded from {self.wav2vec_path}")
    
    def _encode_audio(self, audio_path: str) -> torch.Tensor:
        """从音频文件提取 Wav2Vec2 特征。
        
        Args:
            audio_path: WAV 文件路径
            
        Returns:
            audio_emb: [T_audio, 12, 768] — 每帧的 wav2vec2 隐藏状态
        """
        self._ensure_wav2vec()
        
        import soundfile as sf
        
        # 1. 加载音频（16kHz）
        audio, sr = sf.read(audio_path, dtype="float32")
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)  # 多声道转单声道
        
        # 重采样到 16kHz
        if sr != 16000:
            import torchaudio
            audio_tensor = torch.from_numpy(audio).unsqueeze(0)
            audio_tensor = torchaudio.functional.resample(audio_tensor, sr, 16000)
            audio = audio_tensor.squeeze(0).numpy()
            sr = 16000
        
        # 2. Wav2Vec2 特征提取
        inputs = self._wav_feature_extractor(
            audio, sampling_rate=16000, return_tensors="pt")
        input_values = inputs.input_values
        
        with torch.no_grad():
            # seq_len: 目标音频帧数，用于 linear_interpolation 对齐
            outputs = self._wav2vec(
                input_values, seq_len=self.num_audio_frames,
                output_hidden_states=True)
            # hidden_states: tuple of 13 tensors, each [1, T_wav, 768]
            # hidden_states[0] = input embedding, [1:] = 12 transformer layers
            hidden_states = outputs.hidden_states[1:]  # 取 12 个 transformer 层
            
            # Stack: [12, T_wav, 768]
            audio_features = torch.stack(
                [hs.squeeze(0) for hs in hidden_states], dim=0)
            # -> [T_wav, 12, 768]
            audio_features = audio_features.permute(1, 0, 2)
        
        # 3. 插值对齐到目标音频帧数
        # audio_features: [T_wav, 12, 768]
        T_wav = audio_features.shape[0]
        T_target = self.num_audio_frames
        
        if T_wav != T_target:
            # [T_wav, 12, 768] -> [1, 12*768, T_wav] -> interpolate -> [1, 12*768, T_target]
            feat_flat = audio_features.reshape(T_wav, -1).permute(1, 0).unsqueeze(0)
            feat_interp = torch.nn.functional.interpolate(
                feat_flat, size=T_target, mode='linear', align_corners=True)
            audio_features = feat_interp.squeeze(0).permute(1, 0).reshape(T_target, 12, 768)
        
        return audio_features.float()
    
    def _load_video_frames(self, video_path: str) -> torch.Tensor:
        """加载视频并提取指定数量的帧。
        
        Returns:
            frames: [3, T, H, W] — 像素值范围 [-1, 1]
        """
        try:
            video, _, info = io.read_video(
                video_path, pts_unit='sec', output_format='TCHW')
        except Exception:
            # 降级使用 decord
            import decord
            vr = decord.VideoReader(video_path)
            indices = np.linspace(0, len(vr) - 1, self.num_pixel_frames, dtype=int)
            frames = vr.get_batch(indices).asnumpy()  # [T, H, W, C]
            frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
            video = frames
        
        # 采样到目标帧数
        T = video.shape[0]
        if T >= self.num_pixel_frames:
            indices = np.linspace(0, T - 1, self.num_pixel_frames, dtype=int)
            video = video[indices]
        else:
            # 帧数不够，用最后一帧填充
            pad = video[-1:].repeat(self.num_pixel_frames - T, 1, 1, 1)
            video = torch.cat([video, pad], dim=0)
        
        # 归一化到 [-1, 1]
        if video.dtype == torch.uint8:
            video = video.float() / 255.0
        video = video * 2.0 - 1.0
        
        # Resize
        video = torch.nn.functional.interpolate(
            video, size=(self.target_area[1], self.target_area[0]),
            mode='bicubic', align_corners=False)
        
        # [T, C, H, W] -> [C, T, H, W]
        video = video.permute(1, 0, 2, 3)
        return video
    
    def _load_ref_image(self, ref_image_path: str) -> torch.Tensor:
        """加载参考图像。
        
        Returns:
            image: [3, H, W] — 像素值范围 [-1, 1]
        """
        from PIL import Image
        img = Image.open(ref_image_path).convert('RGB')
        img_tensor = transforms.ToTensor()(img)  # [3, H, W] in [0, 1]
        img_tensor = self.img_transform(img_tensor)  # Resize + Normalize to [-1, 1]
        return img_tensor
    
    def __len__(self):
        return len(self.meta)
    
    def __getitem__(self, idx):
        item = self.meta[idx]
        
        try:
            # 1. 加载视频帧
            video_frames = self._load_video_frames(item["video_path"])
            # video_frames: [3, T, H, W], T = num_pixel_frames
            
            # 2. 加载音频特征
            audio_emb = self._encode_audio(item["audio_path"])
            # audio_emb: [T_audio, 12, 768]
            
            # Audio drop for CFG training
            if random.random() < self.audio_drop_ratio:
                audio_emb = torch.zeros_like(audio_emb)
            
            # 3. 加载参考图像
            ref_image = self._load_ref_image(item["ref_image_path"])
            # ref_image: [3, H, W]
            
            # 4. 文本描述
            caption = item.get("caption", "A person is speaking.")
            
            return {
                "video_frames": video_frames,     # [3, T, H, W], pixel [-1, 1]
                "audio_emb": audio_emb,           # [T_audio, 12, 768]
                "ref_pixel_values": ref_image,    # [3, H, W], pixel [-1, 1]
                "prompts": caption,
            }
        
        except Exception as e:
            print(f"[S2V Dataset] Error loading sample {idx}: {e}")
            # 返回下一个样本
            return self.__getitem__((idx + 1) % len(self))


class TextImageAudioPairInferenceDataset(Dataset):
    """S2V 推理数据集：读取 test_s2v_perf/ 格式的数据。
    
    目录结构:
        data_dir/
            target_crop_info_*.json   — 元数据 (file_name, audio_file, caption)
            <aspect>/                 — 参考图像目录 (如 16-9/)
            audio/                    — 音频文件目录 (.wav)
            prompt/                   — 文本提示目录 (.txt, 可选)
            gt_video/                 — GT 视频目录 (.mp4, 可选)
    
    音频使用 wav2vec2 在线编码为 embedding，对齐 AvatarForcing 的帧格式。
    """
    def __init__(
        self,
        data_dir,
        wav2vec_path,
        num_latent_frames=21,
        fps=16,
        transform=None,
    ):
        self.data_dir = Path(data_dir)
        self.wav2vec_path = wav2vec_path
        self.num_latent_frames = num_latent_frames
        self.fps = fps
        self.transform = transform

        # 查找元数据 JSON
        metadata_files = list(self.data_dir.glob('target_crop_info_*.json'))
        if not metadata_files:
            raise FileNotFoundError(f"No metadata file found in {self.data_dir}")
        metadata_path = metadata_files[0]
        aspect_ratio = metadata_path.stem.split('_')[-1]

        self.image_dir = self.data_dir / aspect_ratio
        self.audio_dir = self.data_dir / 'audio'

        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)

        # 验证文件存在
        for item in self.metadata:
            img_path = self.image_dir / item['file_name']
            if not img_path.exists():
                raise FileNotFoundError(f"Image not found: {img_path}")
            audio_path = self.audio_dir / item['audio_file']
            if not audio_path.exists():
                raise FileNotFoundError(f"Audio not found: {audio_path}")

        print(f"[S2V Inference Dataset] Loaded {len(self.metadata)} samples from {self.data_dir}")

        # 加载音频编码器
        from wan.models.wav2vec import Wav2VecModel
        from transformers import Wav2Vec2FeatureExtractor
        self.wav_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.wav2vec_path)
        self.audio_encoder = Wav2VecModel.from_pretrained(self.wav2vec_path)
        self.audio_encoder.feature_extractor._freeze_parameters()
        self.audio_encoder.eval()

    def __len__(self):
        return len(self.metadata)

    def _encode_audio(self, audio_path, num_latent_frames):
        """编码音频为 wav2vec2 embedding（对齐 InfiniteTalk）。
        
        Returns:
            audio_emb: [T, 12, 768] — 对齐 InfiniteTalk 的 AudioProjModel 输入格式
        """
        import soundfile as sf
        audio, sr = sf.read(audio_path, dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != 16000:
            import torchaudio
            audio = torchaudio.functional.resample(
                torch.from_numpy(audio).unsqueeze(0), sr, 16000
            ).squeeze(0).numpy()
            sr = 16000

        # 截取对应长度的音频
        pixel_frames = (num_latent_frames - 1) * 4 + 1
        target_seconds = pixel_frames / self.fps
        max_audio_samples = int(target_seconds * sr)
        audio = audio[:max_audio_samples]

        wav2vec_seq_len = 1 + 4 * (num_latent_frames - 1)

        input_values = np.squeeze(
            self.wav_feature_extractor(audio, sampling_rate=sr).input_values
        )
        input_values = torch.from_numpy(input_values).float().unsqueeze(0)

        with torch.no_grad():
            embeddings = self.audio_encoder(
                input_values, seq_len=wav2vec_seq_len, output_hidden_states=True
            )
            # 对齐 InfiniteTalk: 取 hidden_states[1:] = 12 个 encoder 层
            audio_emb = torch.stack(embeddings.hidden_states[1:], dim=1).squeeze(0)
            audio_emb = audio_emb.permute(1, 0, 2)  # [T, 12, 768]

        return audio_emb

    def __getitem__(self, idx):
        item = self.metadata[idx]

        # 加载参考图像
        image_path = self.image_dir / item['file_name']
        image = Image.open(image_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        # 编码音频
        audio_path = self.audio_dir / item['audio_file']
        audio_emb = self._encode_audio(str(audio_path), self.num_latent_frames)

        return {
            'image': image,
            'prompts': item.get('caption', 'A person is talking.'),
            'audio_emb': audio_emb,  # [1 + 4*(num_latent_frames-1), 12, 768]
            'audio_file': item['audio_file'],
            'file_name': item['file_name'],
            'idx': idx,
        }
