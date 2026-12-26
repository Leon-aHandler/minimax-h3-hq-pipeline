# MiniMax H3 Local HQ Video Pipeline

[短剧钩子设计 · 视觉、听觉与剧情](docs/drama-hooks.md) · [八模块手册](docs/drama-hooks-catalog.md) · [实片复核](docs/hook-review.md)

[本机影视检索](docs/film-search.md) · [H3 与 Google Flow 默认知识检索、创作与复核](docs/kb-workflow.md) · [创作简报示例](examples/knowledge-brief.json)

[影视制作知识库 V2 · 编剧、红果对照与双引擎预检](docs/film-school-v2.md) · [同片两种开场的实剪](examples/film-school-ep03/README.md)

[对白表演与声音复核](docs/dialogue-direction.md) · [H3 与 Google Flow 共用知识库接入](docs/dialogue-integration.md)

基于 **12GB 消费级显卡（实测 RTX 5070 12GB + 32GB RAM）**、**100% 纯本地离网运行**的 MiniMax H3 高画质原生音画视频生成工作流与工程化编排脚本。

核心路线采用 B 站高播放实测验证的 **「一采稳结构 → 3D 潜空间放大 → 二采低降噪精修 → 原生 32 kHz 立体声音画解码（+ 可选 RTX VSR ULTRA）」**，在 ComfyUI `0.46.0` 原生节点体系下无需第三方插件即可产出 `1440×832`（`1.20 MP`）至 `1800×1040` 的电影写实质感视频，并自带口型同步的中文对白、环境音与配乐。

---

## 先选入口，再检查镜头

**收片后统一走[共享后期与交付](docs/shared-post.md)**。用 `scripts/post_delivery.py` 读取 H3 镜头表、Drama Studio 装配清单、Flow 时间线或[混剪时间线](examples/mixed-delivery.json)，一次完成剪辑、调色、四轨混音、字幕、非编导出和质检。两个生成引擎各自运行。

使用已登录的 Google Flow 网页制作竖屏短片，可选独立的 [Omni 1.2 Flash 工作流](docs/google-flow-omni.md) 和 [`$google-flow-omni` 项目技能](.agents/skills/google-flow-omni/SKILL.md)。云端生成，本地 CPU 收片、盲听写和剪辑。下方 H3 路线仍可独立离网运行。

多镜头制作从[本地短镜头制作与复核](docs/production-upgrade.md)开始。可用同一份资产表做首中尾预演、候选选片与分阶段二采，再用[分层合成](docs/layer-compositing.md)、[剪辑清单](examples/rainy-sequence.json)和[首采盲审](docs/review-previews.md)复核。可选模型与检查点不会改写冻结基线。显卡忙时单卡入口默认每 30 分钟复查一次。

| 任务 | 入口 | 实际执行 |
|---|---|---|
| 文生视频与雨夜基线 | `scripts/run_two_pass.py` | 纯文本两采，默认保留两版 |
| 已有首帧或首尾帧 | `scripts/run_two_pass_fl2va.py` | 直接读取图片。加 `--review-motion` 保留一采并输出逐帧对照 |
| 多人站位、遮挡、明显推拉 | [`scripts/run_previs_shot.py`](scripts/run_previs_shot.py) | 分阶段调用 Blender、Flux2、H3，默认仅做 CPU 预演 |

Blender 不会随前两个命令自动启动。先读[画面异常排查与复核方法](docs/shot-diagnostics.md)，或用[举重镜头示例](examples/gym-pullback.json)试跑[分阶段预演](docs/blender-previs-pipeline.md)。已有视频也可直接查跳切，不必重新生成。

---

## 实测成片效果

- **标杆成品（`1440×832`, 24 fps, 5.17s, 原生 32 kHz 立体声）**：[`samples/pass2-latent-refine-native-av.mp4`](samples/pass2-latent-refine-native-av.mp4)
- **一采 (`960×544`) vs 3D 潜空间二采精修 (`1440×832`) 六处 100% 原像素细节对比**：

![Pass 1 vs Pass 2 100% 细节对比](samples/pass1-vs-pass2-100pct-crops.png)

> 完整硬件指标、逐阶段耗时、显存峰值与盲听写检验见 [`docs/benchmark-2026-12-06.md`](docs/benchmark-2026-12-06.md)，B 站主流技术调研与画质避坑说明见 [`docs/architecture-and-audit.md`](docs/architecture-and-audit.md)。

---

## 核心特性与实测指标（RTX 5070 12GB）

| 指标 | 实测结果 |
| :--- | :--- |
| 运行模式 | 100% 纯本地（`127.0.0.1`，启动时禁用所有 Partner 云端节点与第三方插件） |
| 一采规格 | `960×544` · 124 帧 / 24 fps · FL2VA INT8 ConvRot + LightX2V 8 步 Turbo LoRA (`res_multistep / simple`, `denoise=1.0`) |
| 潜空间放大 | ComfyUI `0.46.0` 原生 `MiniMaxH3LatentUpscaleWithModel` + `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors`（音频潜空间无损透传，耗时仅 `1.78s`） |
| 二采精修 | `1440×832` · 复用一采 `positive`（免重跑 14.6 GB Qwen3-VL）· 4 步 `denoise=0.35` · 分块 VAE 解码（`VAEDecodeTiled`） |
| 端到端总耗时 | **`394.43 秒`（约 6.5 分钟）**（一采 `122.16s` + 3D 放大 `1.78s` + 二采 `231.92s` + 双分支解码封装 `30.71s`） |
| 整卡显存峰值 | **`11,438 MiB / 12,227 MiB`**（`--enable-dynamic-vram --fast-disk --cache-none --reserve-vram 1.5`） |
| 可选 RTX VSR | `1440×832 → 1800×1040`（`1.25× ULTRA`），耗时 `7.34 秒`，峰值 `2,320 MiB`，原 AAC 音轨逐包零重编码校验一致 |

---

## 目录结构

```text
minimax-h3-hq-pipeline/
├── config/
│   ├── paths.example.json               # 本地路径配置模板（复制为 paths.local.json，已 gitignore）
│   ├── extra-model-paths.example.yaml   # ComfyUI 模型路径挂载模板（复制为 extra-model-paths.yaml，已 gitignore）
│   ├── crop-regions.rainy-car.json      # 100% 细节对比图裁切坐标配置
│   └── luts/                            # 数学生成的 33×33×33 印刷胶片 3D LUT（Kodak 2383 / ARRI Natural）
├── workflows/
│   ├── h3_t2va_turbo8_3d_latent_refine_api.json  # 已验证的 ComfyUI 原生二采 API 节点图
│   └── rtx_vsr_ultra_1_25x_api.json              # 已验证的 NVIDIA RTX VSR ULTRA 节点图
├── prompts/
│   ├── rainy-car-dialogue-v1.txt        # 官方三段式标杆提示词（首拍，影调更稳）
│   └── rainy-car-dialogue-v2-timed.txt  # 强化开口节拍的对照提示词
├── scripts/
│   ├── config_loader.py                 # 统一路径加载与单卡 GPU 租约/锁适配
│   ├── launch_comfy.py                  # 隔离启动 ComfyUI 0.46.0（原生节点、动态显存、禁云端）
│   ├── launch_rtx_vsr.py                # 隔离启动 RTX VSR 服务
│   ├── run_two_pass.py                  # 端到端运行一采 + 3D 潜空间放大 + 二采精修 + GPU 采样 + 自动释锁
│   ├── run_two_pass_fl2va.py            # 原生首尾帧 FL2VA（+ 可选中间帧锚点）两阶段 3D 潜空间精修
│   ├── blender_previs.py                # Blender 4.5 LTS 无头 3D 白模预演、180° 轴线校验与俯视机位蓝图
│   ├── blender_previs_worker.py         # Blender 内部 3D 关节人偶、纵深布景与深度图渲染引擎
│   ├── render_flux2_from_previs.py      # Flux2-Klein 4B FP8 3D 白模空间锁帧转实拍关键帧桥接
│   ├── run_rtx_vsr.py                   # 可选 RTX VSR 超分与原音轨逐包一致性核验
│   ├── qa_media.py                      # CPU 全帧解码核验、并排对比视频合成、100% 裁切图、盲听写 ASR
│   ├── summarize_run.py                 # 解析 events.jsonl 与 gpu.csv 输出各阶段真实耗时与峰值显存
│   ├── lint_h3_cinema.py                # 纯 CPU 电影质感/序列镜头/防 AI 塑料词/反泥塑首帧/Murch 剪辑静态审校器
│   ├── realism_presets.py               # 分景别二采 denoise、反泥塑首帧规范与声学近场预设
│   └── film_display_prep.py             # 纯 CPU 12-bit 光学物理显影引擎（Pro-Mist/Halation/2383 LUT/边缘光学/细颗粒）及首帧保边去砂纸
├── docs/
│   ├── architecture-and-audit.md        # 技术架构、B 站方案对比与低质避坑总结
│   ├── benchmark-2026-12-06.md          # 2026-12-06 实测基准与审片记录
│   ├── blender-previs-pipeline.md       # Blender 3D 白模预演 → Flux2 锁帧 → H3 FL2VA 实战规范与基准
│   ├── cinematic-craft-spec.md          # 电影质感 Look Bible、可变帧长序列语法与后期显影规范
│   └── photorealism-software-stack.md   # 软件层画面写实质感与反“泥塑脸”实测规范（含 2026-12-09 对比基准）
└── samples/
    ├── pass1-vs-pass2-100pct-crops.png  # 六处 100% 局部对比图
    └── pass2-latent-refine-native-av.mp4 # 1440x832 二采原生音画标杆成片
```

---

## 所需本地模型权重（不随 Git 提交）

请将以下权重放置在本地目录，并在 `config/extra-model-paths.yaml` 中指向对应路径：

1. **扩散底模 (`diffusion_models`)**：`minimax_h3_fl2va_pruned_int8_convrot.safetensors`（~19.53 GB）
2. **8 步加速 LoRA (`loras`)**：`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`（~1.82 GB）
3. **文本编码器 (`text_encoders`)**：`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`（~14.61 GB）
4. **3D 潜空间放大器 (`latent_upscale_models`)**：`minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors`（~0.64 GB）
5. **音视频 VAE (`vae`)**：
   - `minimax_h3_video_vae_int8_convrot.safetensors`（~2.62 GB）
   - `minimax_h3_audio_vae_fp32.safetensors`（~0.56 GB）

---

## 快速使用

### 1. 初始化本地配置（首次运行）

```powershell
Copy-Item config\paths.example.json config\paths.local.json
Copy-Item config\extra-model-paths.example.yaml config\extra-model-paths.yaml
# 按本机实际目录编辑 config\paths.local.json 与 config\extra-model-paths.yaml
```

### 2. 干跑校验参数与节点图（不占 GPU）

```powershell
C:\AI\pi-H3\python\python.exe scripts\run_two_pass.py --dry-run

# （推荐）多镜开拍前运行纯 CPU 电影质感与序列镜头语法静态审校
C:\AI\pi-H3\python\python.exe scripts\lint_h3_cinema.py --shots prompts\rainy-car-dialogue-v1.txt
```

### 3. 运行完整一采 + 3D 潜空间放大 + 二采精修（自动启停 ComfyUI 与释放 GPU）

```powershell
C:\AI\pi-H3\python\python.exe scripts\run_two_pass.py `
  --prompt-file prompts\rainy-car-dialogue-v1.txt `
  --pass1-width 960 --pass1-height 544 `
  --width 1440 --height 832 `
  --frames 124 --recipe turbo --denoise 0.35 `
  --seed1 2026120601 --seed2 2026120602 --publish
```

> 若想做更高画质上限对照，可将 `--recipe turbo` 切换为 `--recipe base`（一采 20 步 + 二采 8 步，无加速 LoRA）。

### 4. 生成阶段耗时报告、并排对比视频与 100% 细节图

```powershell
# 1) 汇总节点耗时与整卡显存峰值（替换 <run_dir> 为 runtime\run-...）
C:\AI\pi-H3\python\python.exe scripts\summarize_run.py runtime\<run_dir>

# 2) 全帧解码与响度核验 + 抽帧接触表
C:\AI\pi-H3\python\python.exe scripts\qa_media.py inspect

# 3) 生成左右并排对比 MP4 与六处 100% 裁切对比图
C:\AI\pi-H3\python\python.exe scripts\qa_media.py compare

# 4) （可选）对二采成片运行 1.25× RTX VSR ULTRA 并逐包核验原音轨
C:\AI\pi-H3\python\python.exe scripts\run_rtx_vsr.py

# 5) 纯 CPU 12-bit 光学物理显影（Black Pro-Mist + 红橙 Halation + Kodak 2383 3D LUT + 细颗粒）
C:\AI\pi-H3\python\python.exe scripts\film_display_prep.py `
  --input <pass2.mp4> --output <pass2_optical.mp4> `
  --preset kodak2383_restrained --letterbox-bar-px 27

# 6) （I2VA/FL2VA 推荐）进 H3 前对 Flux2 洁净首帧做保边去砂纸预处理，防止泥塑脸
C:\AI\pi-H3\python\python.exe scripts\film_display_prep.py --clean-keyframe `
  --input <keyframe_raw.png> --output <keyframe_clean.png>
```

---

## 后续演进路线（Roadmap）

- [x] **3D 电影预演与原生首尾帧 FL2VA 二采主线**：已接入 Blender `4.5.10 LTS` 无头白模预演（`scripts/blender_previs.py`）+ Flux2 空间锁帧（`scripts/render_flux2_from_previs.py`）+ ComfyUI `0.46.0` 原生首尾帧两阶段精修（`scripts/run_two_pass_fl2va.py`），详阅 [`docs/blender-previs-pipeline.md`](docs/blender-previs-pipeline.md)。
- [x] **软件层写实质感与反“泥塑脸”主线**：已落地 12-bit 光学物理显影引擎（`scripts/film_display_prep.py` + `config/luts/*.cube`）、分景别写实采样预设（`scripts/realism_presets.py`）与反泥塑首帧门禁（`scripts/lint_h3_cinema.py`），详阅 [`docs/photorealism-software-stack.md`](docs/photorealism-software-stack.md)。
- [ ] **渐进分块二采扩展**：评估接入 `facok/comfyui-SelfLift`（`hires_tiling`），探索在 12GB 显存下稳定产出 `1.5–2.0 MP` 或 `10–15 秒` 长镜。
- [x] [Ref2VA 多图和 Fun ControlNet 视频控制实验入口](docs/h3-variants.md)已通过本地节点校验。
- [ ] 比较多图参考的跨镜稳定性与实机成本，评估混合参考及音色引导。
