# 架构设计与技术选型说明

## 1. 为什么传统低步快线画质崩坏，而本方案画质跃升？

早期低质快线（如 `448×800` + `π-H3 1.5` 2 步 DWD + `Spark warmup=0, topk=0.2` + 无声视频后贴外部词典录音 + FFmpeg Lanczos 拉伸）同时叠加了 4 个致命瓶颈：

1. **像素面积过小且缺少潜空间重构**：`448×800` 仅有 `0.36 MP`，直接像素拉伸只会放大模糊块，无法补出皮肤毛孔、发丝、雨滴折射与布料纹理。
2. **2 步 DWD 与零预热稀疏注意力的结构损伤**：DWD 跳过常规 Video VAE，且 `warmup=0` 的高稀疏注意力会削弱全局几何与细节一致性，同时无法接入 3D 潜空间放大器做二采。
3. **放弃 H3 原生音画联合生成**：MiniMax H3 的核心优势在于视频与 32 kHz 立体声音频在同一 DiT 前向中联合去噪。使用官方三段式结构化提示词（`integrated_multimodal_description` + `<d>[Chinese] ... </d>` + `overall_soundscape` + `non_diegetic_music`）可自然获得口型同步与空间声场。

## 2. 本工程采用的 B 站高画质核心链路

综合实测调研（YZ_金鱼 `BV1LKJm6VELc`、机智罗_LX `BV17g8K6REQF` / `BV1GYM96fEau`、BCE-I_曲率炸鸡 `BV1EAHE66EJ1`、mist雾雨酱 `BV1xQ8A6FETd`），本工程提炼出适配 **12GB 显存 + 32GB 内存**、且完全基于 ComfyUI `0.46.0` 官方原生节点的稳定管线：

```mermaid
flowchart LR
    A["官方三段式提示词<br/>(T2VA + &lt;d&gt;中文对白&lt;/d&gt;)"] --> B["Qwen3-VL 32B NVFP4<br/>文本条件编码 (~5s)"]
    B --> C["Pass 1 一采 960×544<br/>FL2VA INT8 + Turbo8 (8步, denoise=1.0)"]
    C --> D["MiniMaxH3LatentUpscaleWithModel<br/>3D Conv FP16 放大至 1440×832 (~1.8s)<br/>音频 Latent 无损透传"]
    B -. "复用 positive<br/>(免重跑 14.6GB 文本编码)" .-> E
    D --> E["Pass 2 二采 1440×832<br/>Turbo8 (4步, denoise=0.35)"]
    E --> F["VAEDecodeTiled + VAEDecodeAudio<br/>输出 1440×832 原生音画 MP4"]
    F --> G["(可选) NVIDIA RTX VSR 1.25× ULTRA<br/>1800×1040 + 原 AAC 逐包流复制 (~7.3s)"]
```

## 3. 关键参数约定

- **画布尺寸**：宽、高必须为 `32` 的整数倍（如 `960×544 → 1440×832`、`576×1024 → 864×1536`）。
- **帧数网格**：遵循 MiniMax H3 的 `17k + 5` 帧网格（24 fps 下 `124` 帧 = `5.167s`，`141` 帧 = `5.875s`）。
- **二采降噪 (`denoise`)**：推荐 `0.30–0.40`（本工程默认 `0.35`）。过低无法消除放大柔和感，过高会破坏一采动作与构图连贯性。
- **12GB 显存防 OOM 策略**：
  - ComfyUI 启动开启 `--enable-dynamic-vram --fast-disk --cache-none --reserve-vram 1.5 --disable-pinned-memory`；
  - 二采视频解码使用 `VAEDecodeTiled`（`tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8`）；
  - 单卡串行执行并在 `finally` 中保证关停子进程与释放 GPU 租约。
