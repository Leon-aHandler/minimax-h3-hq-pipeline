# Agent 开发与基线维护指南（agent.md）

本文件面向后续在本仓库协作的 AI Agent（Codex、Antigravity 等）与维护者，用于锁定本仓库**首次获用户认可的纯本地高画质视频基线作品**、复现条件以及后续迭代红线。

---

## 一、首次高质量验收作品记录（Golden Baseline · 2026-12-06）

- **验收状态**：用户实看成片后明确认可（2026-12-06 原话：「这个成片效果相当可以」）
- **作品主题**：现代电影写实近景对白 —— 雨夜车内胸像近景（参考 B 站主流高画质二采路线：YZ_金鱼 `BV1LKJm6VELc`、机智罗_LX `BV17g8K6REQF` / `BV1GYM96fEau`、BCE-I_曲率炸鸡 `BV1EAHE66EJ1`、mist雾雨酱 `BV1xQ8A6FETd`）
- **原生台词**：`雨这么大，今晚就别走了，我送你回去。`（MiniMax H3 原生 `32 kHz` 立体声联合生成，带车内雨滴环境声与低沉大提琴铺底）
- **归档成品与对照文件**：
  - 核心二采标杆成片：[`samples/pass2-latent-refine-native-av.mp4`](samples/pass2-latent-refine-native-av.mp4)
    - 规格：`1440×832` · `124` 帧 · `24 fps` · `5.166667 s` · `H.264 (yuv420p, CRF 15)` + `AAC 32 kHz 立体声`
    - 文件大小：`3,905,104 bytes`（约 `3.72 MB`）
    - SHA-256：`9ad40b8f3dd756af1e7a129d8646b3279ecb2d1b4d06e684ec7b3f65270c6bad`
  - 六处 100% 原像素细节对比图：[`samples/pass1-vs-pass2-100pct-crops.png`](samples/pass1-vs-pass2-100pct-crops.png)（对比眉眼反光、面颊肤质胡茬、额前发丝、雨滴与霓虹散景、对白口型与下颌、羊毛大衣衣料）
  - 冻结工作流 JSON：[`workflows/h3_t2va_turbo8_3d_latent_refine_api.json`](workflows/h3_t2va_turbo8_3d_latent_refine_api.json)
  - 可选 RTX VSR 工作流 JSON：[`workflows/rtx_vsr_ultra_1_25x_api.json`](workflows/rtx_vsr_ultra_1_25x_api.json)
  - 标杆提示词：[`prompts/rainy-car-dialogue-v1.txt`](prompts/rainy-car-dialogue-v1.txt)（首拍，影调更稳、片尾收唇明确）
  - 对照提示词：[`prompts/rainy-car-dialogue-v2-timed.txt`](prompts/rainy-car-dialogue-v2-timed.txt)（复拍，起声提前至 `~1.00 s`，留作表演节拍对照）
  - 完整基准报告：[`docs/benchmark-2026-12-06.md`](docs/benchmark-2026-12-06.md)

### 锁定复现配方（100% 纯本地离网，RTX 5070 12GB + 32GB RAM）

| 项目 | 已验证配置 |
| :--- | :--- |
| 运行引擎 | ComfyUI `0.46.0`（commit `a277b5bf213e8a44fa34817b7770b54f86ef4cea`），Python `3.13.14`，PyTorch `2.14.0+cu130` |
| 启动隔离 | `127.0.0.1:8196`，`--enable-dynamic-vram --fast-disk --cache-none --reserve-vram 1.5 --disable-pinned-memory --disable-partner-nodes --disable-all-custom-nodes --disable-auto-launch` |
| 扩散底模 | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` |
| 加速 LoRA | `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`（`strength_model = 1.0`） |
| 文本编码器 | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`（`type = minimax`） |
| 3D 潜空间放大 | ComfyUI 原生 `MiniMaxH3LatentUpscaleWithModel` + `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors` |
| 音视频 VAE | `minimax_h3_video_vae_int8_convrot.safetensors` + `minimax_h3_audio_vae_fp32.safetensors` |
| Pass 1（一采） | `960×544`，`124` 帧，24 fps，`res_multistep / simple`，`steps = 8`，`denoise = 1.0`，`seed = 2026120601`，`BasicGuider` |
| 3D 潜空间放大 | `960×544 → 1440×832`（32 对齐，音频 latent 无损透传，耗时 `1.780 s`） |
| Pass 2（二采） | 复用 Pass 1 `positive`（免重跑 14.6 GB Qwen3-VL），`res_multistep / simple`，`steps = 4`，`denoise = 0.35`，`seed = 2026120602`，`VAEDecodeTiled`（`tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8`） |
| 实测耗时与显存 | 端到端 **`394.431 s`**（一采 `122.160 s` + 3D 放大 `1.780 s` + 二采 `231.918 s` + 双分支解码封装 `30.705 s`）；整卡采样峰值 **`11,438 MiB / 12,227 MiB`** |
| 可选 RTX VSR | `1440×832 → 1800×1040`（`1.25× ULTRA`），耗时 `7.344 s`，显存峰值 `2,320 MiB`，原 `163` 个 AAC 音频包流复制逐字节校验一致 |
| 已知客观局限 | 首拍对白起声约 `2.30 s`（晚于提示词设定的 `0.8 s`），复拍提前至 `1.00 s` 但片尾嘴唇微张；当前基线为纯文 T2VA 单镜头，跨镜头人物一致性与图生视频二采（`CondSync`）待下一阶段验证 |

---

## 二、Agent 后续维护与迭代红线

1. **禁止回退到低画质快线**：
   - 不得以 `π-H3 2 步 DWD`、`Spark warmup_ratio=0.0` 零预热高稀疏采样、`448×800` + FFmpeg Lanczos 拉伸，或删掉原生音轨硬拼外部词典录音来替代本仓库主线。
   - 提示词必须保持 MiniMax H3 官方三段式结构（`integrated_multimodal_description` + `<d>[Chinese] ... </d>` + `overall_soundscape` + `non_diegetic_music`）。
2. **保护基线资产与可对照性**：
   - 不要覆盖修改 [`samples/pass2-latent-refine-native-av.mp4`](samples/pass2-latent-refine-native-av.mp4)、[`samples/pass1-vs-pass2-100pct-crops.png`](samples/pass1-vs-pass2-100pct-crops.png) 及 [`workflows/h3_t2va_turbo8_3d_latent_refine_api.json`](workflows/h3_t2va_turbo8_3d_latent_refine_api.json)。
   - 接入新特性（如机智罗 `JZL_MiniMaxH3CondSync` 图生视频二采、YZ_金鱼 `facok/comfyui-SelfLift` 分块渐进二采、Base 20 步上限对照）时，务必在独立分支或新增脚本/工作流文件中推进，并与本基线做同提示词、同分辨率口径对比。
3. **单卡串行与资源释放**：
   - 本机为单张 12GB 显卡，必须经 [`scripts/run_two_pass.py`](scripts/run_two_pass.py) / [`scripts/run_rtx_vsr.py`](scripts/run_rtx_vsr.py) 获取 GPU 租约/锁后串行运行，结束后核实监听端口已关闭且锁已释放。
4. **验收纪律**：
   - 每次新路线实跑必须保留端到端耗时、整卡显存峰值、全帧解码校验、盲听写（SenseVoice/Whisper）和 100% 局部裁切对比图；**严禁以自动质检分数替代用户真实观感评分**。
5. **Git 仓库卫生**：
   - 严禁提交任何模型权重（`*.safetensors`、`*.pt`、`*.onnx` 等）、运行产物（`runtime/`、`exports/`）、日志或本机个人覆盖配置（`config/paths.local.json`、`config/extra-model-paths.yaml`）。
   - 代码中严禁硬编码个人用户名绝对路径，统一通过 [`scripts/config_loader.py`](scripts/config_loader.py) 读取配置。

---

## 三、常用校验与复现命令

```powershell
# 1. 语法与干跑自检（不占 GPU）
C:\AI\pi-H3\python\python.exe -m py_compile scripts\*.py
C:\AI\pi-H3\python\python.exe scripts\run_two_pass.py --dry-run

# 2. 复现首次高质量基线作品（960x544 -> 1440x832 原生音画二采）
C:\AI\pi-H3\python\python.exe scripts\run_two_pass.py `
  --prompt-file prompts\rainy-car-dialogue-v1.txt `
  --pass1-width 960 --pass1-height 544 `
  --width 1440 --height 832 `
  --frames 124 --recipe turbo --denoise 0.35 `
  --seed1 2026120601 --seed2 2026120602 --publish
```

## 本机知识检索

新建 H3 或 Google Flow 项目时，先按[检索手册](docs/film-search.md)运行 `scripts/film_search.py plan`，结合项目要求和可靠依据写剧本与分镜。已有关键动作可用 `scripts/film_lesson.py` 从[简报](examples/knowledge-brief.json)生成双引擎草案。保留创作者明确选择、原词和音轨要求，缺少依据时说明。生成预检默认检索并应用合适的方向，查看[知识复核单](docs/kb-workflow.md)中的 `applied` 与 `checks`，解决冲突后再生成。不要把本机检索记录发给云端。复现历史工程时沿用已保存的计划与指纹，只有原始输入时加 `--no-knowledge`。按[短剧钩子设计](docs/drama-hooks.md)核对首镜提问、中段线索和结尾兑现，查看 `knowledge_review.hooks`。共享后期交付默认执行适用的钩子，检查 `QC/drama-hooks.json` 中实际生效的窗口。需要额外知识复核时在清单中指定 `"knowledge": true`。实片反馈只按真实审片意见记录。

## 四、新写对白的表演与复听

编写新的 H3 或 Google Flow 对白镜头时，先查[对白表演与声音复核](docs/dialogue-direction.md)，按[接入说明](docs/dialogue-integration.md)选用共用表演卡。新写生活化对白默认从 `natural` 试起，按剧本调整。用听者、意图、动作、重音和换气解释节奏变化，保留用户给的原词和原生声音。无对白镜头不用卡，复现旧工程时沿用已锁定的提示词。先听原声，再静音看反应，最后复核完整混音。
