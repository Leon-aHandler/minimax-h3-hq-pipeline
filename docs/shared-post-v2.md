# 共享智能后期 V2 使用说明（H3 / Google Flow 混剪）

共享智能后期 V2 在原有共享交付主线（[`shared-post.md`](shared-post.md)）基础上，新增纯本地 CPU 的 **P0 / P1 / P2** 智能后期能力，从 `post_sources.prepare` 接收已锁定的本地原片与收据，沿用 `24 fps`、`48 kHz` 立体声（每帧精确 `2000` 样本）、`BT.709 TV`、原始 `origin` 引擎与 SHA-256 校验，并输出可重连非编工程与逐镜复核证据。

不加 `--v2` 且清单不含顶层 `"v2"` 时，使用共享后期 V1。两版交付默认使用[短剧钩子设计](drama-hooks.md)，按可用分轨和原有剪点决定是否处理。每个画幅的 `QC/drama-hooks.json` 记录执行与跳过原因。要复现未启用钩子的混音，在清单顶层设 `"hooks": false`。

---

## 快速上手

从仓库根目录运行（纯 CPU、纯离线、不占用 GPU、不提交生成任务）：

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
$cut = 'examples\post-v2-delivery.json'
$out = 'exports\film-v2-run1'

# 1. 只读预检（不创建目录、不渲染，核查配置/素材/多画幅变体/本机模型）
& $py -B -X utf8 scripts\post_delivery.py $cut --v2 --out-dir $out --name Film --check

# 2. CPU 滤镜干跑测试（不写交付产物）
& $py -B -X utf8 scripts\post_delivery.py $cut --v2 --out-dir $out --name Film --test

# 3. 正式交付（默认输出原画幅母版 + v2.variants 全部变体，拒绝覆盖已有目录）
& $py -B -X utf8 scripts\post_delivery.py $cut --v2 --out-dir $out --name Film --asr
```

也可以只在清单 JSON 顶层写入 `"v2": {...}`，不传 `--v2` 同样自动启用 V2；若需临时关闭某项能力，将其设为 `false`、`{"enabled": false}` 或 `"off"` 即可。

---

## 配置 Schema 与默认项

所有相对路径均相对于**原剪辑清单 JSON 所在目录**。完整可运行示例见 [`examples/post-v2-delivery.json`](../examples/post-v2-delivery.json)。

```json
{
  "v2": {
    "match": true,
    "faces": true,
    "temporal": true,
    "captions": "align",
    "rhythm": "suggest",
    "masks": true,
    "audio": true,
    "graphics": true,
    "cover": true,
    "variants": [
      { "name": "vertical", "aspect_ratio": "9:16", "width": 720 }
    ]
  }
}
```

### P0：跨模型画质、人脸、字幕与审片闭环

| 模块 | 脚本 | 配置键与关键参数 | 说明 |
| :--- | :--- | :--- | :--- |
| **P0.1 跨模型画质** | `scripts/post_v2_color.py` | `v2.match`（`true/false` 或 `{hero_policy, strength, target_black_p05, match_texture, max_sharpness_delta, max_denoise_strength}`） | 复用 `post_color` 按 `scene_id` 选 hero 或稳健中位，单次 BT.709 规范化（禁二次色彩转换、禁跨场拉齐）；采样亮暗分位、WB、Sobel/Laplacian 清晰度与 Immerkaer MAD 噪声，输出限幅 ASC CDL 与质感匹配 |
| **P0.2 人脸分析与局部校色** | `scripts/post_v2_faces.py` | `v2.faces`（`true/false` 或 `{max_exposure_gain_up, max_exposure_gain_down}`） | 复用本机 `Continuity-QA` OpenCV YuNet + SFace 与 Drama Studio 构图规则（眼线安全带 `25%–38%`、头顶留白、景别、身份漂移）；**严禁人脸重绘**，仅在单主体高置信无遮挡时使用高低频分离的局部羽化肤色/曝光精修（保留皮肤纹理），多人竞争/遮挡/低置信自动跳过并记录原因 |
| **P0.3 字幕与保守对齐** | `scripts/post_v2_captions.py` | `v2.captions`（`"align"` / `"generate"` / `"verify"` / `"off"` 或 `{mode, whisper_model, use_sensevoice, use_whisper, max_shift_s, min_similarity, generate_missing}`） | 复用本机 `VoiceQA-CPU/second-asr`（SenseVoice INT8）与 `ASR-CPU`（Faster-Whisper `small`/`turbo`）；严格区分源秒与成片 24fps 帧（处理剪入点、变速、片头卡、叠化跨切）；保护原台词、句尾与自然停顿，诚实标注时间戳来源（`asr_whisper_word` / `asr_sensevoice_token` / `manual_preserved`），绝不将文本估算伪装为词级识别 |
| **P0.4 审片闭环与回退** | `scripts/post_v2_review.py` | `v2.review`（`{max_highlight_clip_increase, max_black_crush_increase, min_hf_energy_ratio, max_hf_energy_ratio, min_face_sface_cosine, min_frame_ssim, max_flicker_increase_ratio}`） | 逐镜比较原始 BT.709 与 V2 候选指标，**改善目标与退化约束同时满足才采纳**；任一退化越界或无实质改善则自动回退原片（绝不漏镜），对原生严重缺陷标记 `needs_retake: true`，并生成 `v2_evidence/<ID>_review.png` 供人工复核 |

### P1：节奏、时域、遮罩与声音

| 模块 | 脚本 | 配置键与关键参数 | 说明 |
| :--- | :--- | :--- | :--- |
| **P1.1 节奏建议与安全卡点** | `scripts/post_v2_rhythm.py` | `v2.rhythm`（`"suggest"` / `"apply"` / `"off"` 或 `{mode, pacing, music_path, max_snap_frames, speech_margin_s, apply_jl_cuts}`） | 复用本机 `vibe-video-pipeline/scripts/analyze_music.py` 提取 BPM、相位、mod-4 重拍与乐段；支持 `dialogue` / `action` / `emotion` / `commercial` 四种节奏型；**默认仅建议**，开启 `"apply"` 时仅执行不切对白、不破转场手柄且总帧数严格不变的安全卡点 |
| **P1.2 逐镜时域处理** | `scripts/post_v2_temporal.py` | `v2.temporal`（`true/false` 或 `{deflicker, max_deflicker_gain, denoise, denoise_strength, stabilize, max_crop_ratio}`） | 逐镜隔离（零跨切污染）；OpenCV 特征点仿射运动分类（`static`/`pan`/`tilt`/`push_pull`/`handheld_shake`），受限去闪烁（`±4%`）、光流防重影时域降噪与高频微抖防抖（保留有意推拉摇摄，限幅裁切零黑边） |
| **P1.3 遮罩与分层修复** | `scripts/post_v2_masks.py` | `v2.masks` + 单镜 `clips[].masks`（`{anchors, layers, max_edge}`） | 接入现有 `mask_track.py`、`composite_layers.py`、`mask_repair.py`；Flow 混合色标自动先转标准 BT.709 TV；支持 `$tracked_masks` 联动与 Telea 小面积修复，将跟踪/修复可疑漂移帧汇入 `v2_report.json` 并归档预览图 |
| **P1.4 智能声音后期** | `scripts/post_v2_audio.py`（接入 `post_audio.py`） | `v2.audio`（`true/false` 或 `{denoise, max_denoise_db, deess, max_deess_db, dialogue_consistency, hdemucs, hdemucs_residual_db, dereverb, dereverb_strength}`）及单镜 `pan` / `reverb_preset` / `reverb_wet` | 在 4 轨 Murch（`A1..A4` + `me_mix` + `master_mix`）和两遍 EBU R128 基础上增加保守频谱降噪、5.5–9.5 kHz 分频去齿音、跨镜对白音色与清晰度一致化、立体声声像/空间混响、场间环境声衔接；可选本机 CPU **HDemucs**（离线权重 `VoiceQA-CPU/openvoice/hdemucs_high_trained.pt`）保守人声分离与去混响，异常自动回退且严守每帧 `2000` 样本 |

### P2：包装、封面与智能构图批处理

| 模块 | 脚本 | 配置键与关键参数 | 说明 |
| :--- | :--- | :--- | :--- |
| **P2.1 包装与自动封面** | `scripts/post_v2_graphics.py` | `v2.graphics`（`{template, keywords, auto_keywords, corner_badge, intro_overlay}`）、`v2.cover`（`{title, subtitle, badge}`） | 内置 `editorial_clean`、`cinema_minimal`、`commercial_bold`、`vertical_kinetic` 模板；智能中文断句（防行首孤标点/断英文词）+ ASS 关键词高亮与淡入淡出；角标/导语浮层置入 `[clean][sub]` 分流之前，**无字幕洁净版与字幕版共享非字幕图形，字幕仅在有效时间显示**；扩展 `fadewhite`/`wipeleft`/`wiperight`/`smoothleft`/`smoothright` 转场；自动评分选帧并排版 `cover.png` |
| **P2.2 智能构图与多版本** | `scripts/post_v2_reframe.py` | `v2.variants`（`[{name, aspect_ratio, width, height?, subtitle_style?, title?}]`） | 复用一次 V2 分析驱动原画幅 + 全部目标画幅（`9:16`、`1:1`、`4:5`、`16:9`、`2.39:1`）；人脸/视线方向引导平滑裁切轨迹，保护头顶留白；多人超宽或丢失目标自动回退全景安全装框（`wide_safe_pad`）；每个变体独立校验字幕安全区 |

---

## 交付目录结构

```text
<out_dir>/
  delivery.json                # 顶层交付结果（涵盖原画幅与全部 variants 的总 ok）
  v2_report.json               # 完整逐镜报告（应用/跳过原因/前后指标/复核/回退/重拍建议/字幕/节奏/音频/变体）
  v2_evidence/                 # 逐镜前后对比复核图 (<ID>_review.png)、遮罩跟踪预览图
  v2_media/                    # 持久化可重连的 V2 衍生视频与共享图形 PNG（绝不指向临时目录）
  <Name>.mp4                   # 原画幅字幕成片（含共享图形）
  <Name>-clean.mp4             # 原画幅无对白字幕洁净版（含共享图形）
  <Name>.srt / <Name>.ass      # 原画幅外挂与动态样式字幕
  <Name>.cdl                   # 采纳版 ASC CDL（回退镜头为恒等 CDL）
  <Name>-stems/                # A1_dialogue / A2_sfx / A3_roomtone / A4_music / me_mix / master_mix (48kHz 24-bit)
  <Name>.edit_ir.json          # 规范剪辑 IR（origin 保留原始引擎与 SHA-256）
  NLE/ & nle_validation.json   # FCPXML 1.10 / OTIO / EDL / 剪映草稿 / Resolve Pack 与结构验证
  QC/                          # qc_report.json / qc_report.md + 4 张人工必审图谱
  cover.png / cover_clean.png / cover_meta.json
  variants/
    <variant_name>/            # 每个变体独立完整交付（master/clean/SRT/ASS/stems/edit_ir/NLE/QC/cover/v2_media/delivery.json）
```

---

## 测试命令

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
& $py -B -X utf8 -m unittest discover -s tests -p test_post_v2.py -v
& $py -B -X utf8 -m unittest discover -s tests -p test_post_delivery.py -v
```
