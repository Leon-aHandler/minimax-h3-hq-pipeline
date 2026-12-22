# Google Flow 商业级视频生产与专业后期工作流

**新项目收片后使用[共享后期与交付](shared-post.md)**。运行 `scripts/post_delivery.py timeline.json --out-dir delivery-v1 --name Film` 即可完成下文第 3 至 5 阶段。可插入 H3 原片，保留 Flow 定版凭据。下文分步命令继续兼容，调用相同的共享模块。

用 `$google-flow-omni` 在本仓库完成 Google Flow（**Omni 1.2 Flash** / **Veo 3.1 / Fast / Quality / 4K**）的商业化前置制片、多版本收片、专业后期装配、多格式非编工程往返与商业交付质检。支持 **`9:16` 竖屏商业短剧/社媒**、**`16:9` 商业横屏母版**、**`2.39:1` 院线宽银幕**、**`1.85:1`**、**`4:5`** 与 **`1:1`**。

云端仅使用用户已登录的 [Google Flow](https://flow.google.com/)；本地脚本负责审校、分镜账本、多版本收片、色彩统一、12-bit 光学显影、4 轨 Murch 混音、非编工程导出与交付质检。只运行脚本**不会**发起云端生成，**不读取**网页凭据，也**不占用**本地 ComfyUI 队列。

> 参考链接：本地技能 [SKILL.md](../.agents/skills/google-flow-omni/SKILL.md) · [DeepMind 提示指南](https://deepmind.google/models/gemini-omni/prompt-guide/) · [Flow 帮助文档](https://support.google.com/flow/answer/16353334?hl=en) · 12-bit 光学与反泥塑规范 [photorealism-software-stack.md](./photorealism-software-stack.md)。

---

## 全链路架构（5 阶段商业闭环）

| 阶段 | 核心脚本 | 主要职责与产出 |
| :--- | :--- | :--- |
| **1. 前置制片与电影品味门禁** | `scripts/flow_omni.py` (`prepare`, `lint`) + `scripts/flow_commercial_lint.py` | 校验 `workflow.json` / `look_bible.json` / `client_brief.json` / `timeline.json`；反 AI 塑料词、后置光学禁词、单轴运镜与镜头节拍、原生音画防串 BGM/字幕、9:16 安全区与点数预算护栏；可选 `--clean-refs` 双边预去砂纸 |
| **2. 云端生成与单目录多版本账本** | `scripts/flow_omni.py` (`reserve`, `ingest`, `select-take`, `review`, `status`, `board`) | 防重占位、单目录 `takes/<ID>/take-01.mp4..` 不可变版本账本、按需切选定版与记录淘汰原因、全帧解码/色彩标签诊断、双盲 ASR（SenseVoice + Whisper） |
| **3. 色彩统一与 12-bit 光学显影** | `scripts/flow_color_engine.py` + `scripts/film_display_prep.py` | 修复 Flow 原始 MP4 的 `smpte170m / iec61966-2-1` 混合色标至标准 **BT.709 TV**；按场线性光自动色彩匹配并输出标准 **ASC CDL v1.01 (`.cdl`)**；`gbrp12le` 12-bit 分辨率自适应光学显影（Pro-Mist + Halation + 5 套商业/胶片 3D LUT + 可选 `--clean-veo` 去数码锐感） |
| **4. 专业剪辑与 4 轨 Murch 声画混音** | `scripts/flow_omni_edit.py --profile pro` + `scripts/flow_audio_post.py` | 多画幅、`xfade` 转场、J/L-Cut、等功率交叉淡化（根治切点音频凹陷）、逐镜 EBU R128 电平拉齐、4 轨分干（`A1_dialogue` / `A2_sfx` / `A3_roomtone` / `A4_music` 闪避 + 静音留白）+ 两遍 `loudnorm`（`-14/-16/-24/-23 LUFS`）+ 安全区字幕/片头尾卡 + 规范 **`<stem>.edit_ir.json`** |
| **5. 专业非编往返与商业交付质检** | `scripts/flow_nle_export.py` + `scripts/flow_delivery_qa.py` | 一键导出并校验 **FCPXML 1.10**、**OpenTimelineIO (`.otio`)**、**CMX 3600 EDL**、**剪映草稿**与 **DaVinci Resolve Finish Pack**；输出 `qc_report.json/md` 及 **4 张人工必审图谱** |

---

## EP03 基准示例

[示例配置](../workflows/google_flow_omni_ep03.json) 以《还是第一版吧》为例，共 7 条源素材、8 个剪辑段、720 帧、30 秒（24 fps）：

| 素材 | 参考帧 | 生成 | 剪入帧数 | 表演和声音 |
| :--- | :--- | ---: | ---: | :--- |
| O | 08 | 4 秒 | 79 | 经理挑两只几乎同色的蓝纸杯 |
| A | 01 | 8 秒 | 89 + 68 | 周一问话后硬切到手机，零答话，成片约 6.54 秒 |
| B | 03 | 6 秒 | 109 | 最后一张纸、空盒、吸鼻子、随口一问 |
| C | 04 | 4 秒 | 76 | 周一回半个肩，答完便走 |
| D | 07 | 4 秒 | 30 | 拿走新纸，空盒留在桌上 |
| E | 05 和 05end | 6 秒 | 128 | 走动中调大雾量，带纸回屋，玻璃门合拢 |
| F | 06 和 06end | 6 秒 | 141 | 刮水器落下，纸杯城生长，阿姨检查喷瓶 |

新项目复制配置并替换 `model`（如 `Omni 1.2 Flash` / `Veo 3.1 Quality`）、`ratio`（`9:16` / `16:9` / `2.39:1` 等）、可选 `look_bible` / `budget_cap_credits` 与分镜即可。

---

## 1. 准备、开拍前商业审校与预去砂纸

以下命令从仓库根目录运行，环境为项目 Python 3.13（`C:\AI\pi-H3\python\python.exe`）与 `config/paths.local.json` 配置的 FFmpeg 9.0.2（零第三方 pip 依赖）：

```powershell
python -B -X utf8 scripts/flow_omni.py prepare --workflow workflows/my_spot.json --refs runtime/my_spot/keys --run runtime/my_spot --look-bible runtime/my_spot/look_bible.json --clean-refs
python -B -X utf8 scripts/flow_omni.py lint --run runtime/my_spot --profile commercial_hero_30s --look-bible runtime/my_spot/look_bible.json --brief runtime/my_spot/client_brief.json
python -B -X utf8 scripts/flow_omni.py status --run runtime/my_spot
python -B -X utf8 scripts/flow_omni.py board --run runtime/my_spot
```

- `--clean-refs` 会在准备阶段调用 `film_display_prep.py` 对参考首尾帧做轻度保边去砂纸，避免 AI 高频噪点进入视频模型后塌缩为泥塑脸。
- `flow_omni.py lint`（或独立运行 `scripts/flow_commercial_lint.py`）支持五类体裁：`commercial_hero_30s`、`strong_conflict_short`、`kishotenketsu_drama`、`visual_poem_essay`、`high_density_montage`。遇到 `ERROR`（如塑料泛词、提示词写死胶片颗粒/暗角、超过 3 张 Ingredients 参考图、超点数预算、字幕重叠/超速或 `9:16` 底部遮挡）会返回非零退出码，必须在花费云端点数前修完。
- 网页提交单镜前先本地占位；若某镜需要复拍，**无需再新建 `run02..run08` 目录**，直接使用 `--retake` 在同目录版本化复拍：

```powershell
python -B -X utf8 scripts/flow_omni.py reserve --run runtime/my_spot --shot S01 --credits 24
# 如需复拍已收片镜头：
python -B -X utf8 scripts/flow_omni.py reserve --run runtime/my_spot --shot S01 --retake --credits 24
```

| 状态 | 含义与动作 |
| :--- | :--- |
| `ready` | 本地尚无收片记录。先核对网页历史任务再占位。 |
| `pending` | 已有本地预留，先回同项目查媒体库与对话，禁止盲目重发。 |
| `received` | 当前选定版本与收据哈希一致。可 `review --asr` 审片，或在需要优化表演时 `reserve --retake`。 |
| `verify` / `changed` | 文件缺失/变动或提示词已变更，先对账再决定是否复拍。 |

---

## 2. 多版本收片、切选定版与单镜盲检

每次下载 Flow 原片后通过 `ingest` 归档至 `takes/<ID>/take-01.mp4`、`take-02.mp4`……并将活动定版原子硬链接为 `takes/<ID>.mp4`（保持对所有剪辑清单 100% 兼容）：

```powershell
python -B -X utf8 scripts/flow_omni.py ingest --run runtime/my_spot --shot S01 --source "$download" --credits 24 --take-note "口型清晰，眼神准确"
python -B -X utf8 scripts/flow_omni.py review --run runtime/my_spot --shot S01 --asr
# 若有多版，可随时切回更佳版本并记录淘汰原因：
python -B -X utf8 scripts/flow_omni.py select-take --run runtime/my_spot --shot S01 --take 1 --reject-reason "take-02 尾帧轻微抖动"
python -B -X utf8 scripts/flow_omni.py status --run runtime/my_spot --json
```

`ingest` 会同步探测原片色彩元数据（对 Flow 常见的 `smpte170m / iec61966-2-1` 混合标签发出提示）、全帧解码耗时与原生音轨；`status` 实时汇总每镜活动版本、总版本数、累计消耗点数与预算对比、以及视觉/ASR 质检标记。

---

## 3. 专业后期剪辑、色彩统一、12-bit 光学与 4 轨混音

`scripts/flow_omni_edit.py` 保留旧版纯快剪兼容模式，并新增 **`--profile pro`** 商业电影后期模式：

```powershell
# 预检与 CPU 干跑验证
python -B -X utf8 scripts/flow_omni_edit.py runtime/my_spot/timeline.json --out-dir exports/my_spot_pro --name MySpot_v1 --profile pro --check
python -B -X utf8 scripts/flow_omni_edit.py runtime/my_spot/timeline.json --out-dir exports/my_spot_pro --name MySpot_v1 --profile pro --test

# 正式专业后期出片（生成带字幕母版、洁净母版、SRT、4 轨 WAV 分干、ASC CDL 与 edit_ir.json）
python -B -X utf8 scripts/flow_omni_edit.py runtime/my_spot/timeline.json --out-dir exports/my_spot_pro --name MySpot_v1 --profile pro
```

`timeline.json` 可选的商业后期字段（`post` 对象与单镜属性）：
- **BT.709 规范化与场景色彩匹配**：`color_match: "auto"` 自动调用 `flow_color_engine.py` 将 Flow 混合色标转为标准 `bt709/bt709/bt709/tv`，按 `scene_id` 计算受控线性光 **ASC CDL**（收敛跨镜亮度、黑位漂移与白平衡色偏），并落盘 `.cdl` 文件供达芬奇无损调色。
- **12-bit 光学显影（`gbrp12le`）**：`optical_preset` 可选 5 套 33³ 3D LUT + 分辨率自适应 Pro-Mist/Halation/边缘光学/亮度通道 35mm 细颗粒：
  - 商业干净质感：`commercial_clean_luxury`（中性黑位、低色偏保护品牌色、极细颗粒）、`commercial_warm_lifestyle`（暖金高光、自然肤色轴）
  - 院线叙事胶片：`kodak2383_restrained`、`kodak2383_storm_drama`、`arri_natural_deadpan`
  - 开启 `clean_veo: true` 可在进 12-bit 光学前执行轻量保边去数码锐化/泛油光（严禁 `unsharp`）。
- **Murch 剪辑与 4 轨声画混音**：支持单镜 `transition`（`cut` / `dissolve` / `dip_to_black` / `fade_in` / `fade_out`）、`crop_box`、`video_override`（保留原声垫空镜）、`j_cut_s` / `l_cut_s`、以及顶层 `bgm` / `sfx` / `room_tone` / `audio_vacuums`；自动完成逐镜响度拉齐、等功率交叉淡化（消除切点凹陷）、BGM 前瞻闪避与两遍 `loudnorm` + `aresample=48000` 母带：
  - `commercial_web`：`-14.0 LUFS` / `<= -1.0 dBTP`
  - `cinema_streaming`：`-16.0 LUFS` / `<= -1.5 dBTP`
  - `broadcast_cn_us`：`-24.0 LKFS` / `<= -2.0 dBTP`
  - `broadcast_eu`：`-23.0 LUFS` / `<= -1.0 dBTP`
- **安全区字幕与确定性字卡**：`subtitle_style` 支持 `douyin_safe_9x16`（`MarginV >= 320` / 22.2% 底部避让抖音/Reels 信息栏）、`cinema_serif`、`commercial_sans` 与 `legacy`；可选 `title_card` / `end_card` 纯本地确定性渲染品牌落版（绝不靠视频模型胡写文字）。
- 输出规范中间描述 **`<stem>.edit_ir.json`**（`flow_edit_ir.v1`），驱动下游非编工程导出与质检。

---

## 4. 专业非编往返导出（FCPXML 1.10 / OTIO / EDL / 剪映 / Resolve Finish Pack）

由同一份 `edit_ir.json` 确定性生成面向达芬奇、Premiere、Final Cut Pro 与剪映的多格式精剪工程（人工把控最后 20% 节奏、调色与混音）：

```powershell
python -B -X utf8 scripts/flow_nle_export.py `
  --edit-ir exports/my_spot_pro/MySpot_v1.edit_ir.json `
  --out-dir exports/my_spot_pro/nle `
  --formats fcpxml,otio,edl,jianying,resolve_pack `
  --validate
```

- **`<stem>.fcpxml`（FCPXML 1.10）**：严格整数帧有理时间（`100/2400s`）、`<media-rep kind="original-media" src="file:///..."/>`、4 轨音频负通道（`-1..-4`，J/L-Cut 重叠自动无冲突分轨并保留 `role`）与时间线标记；配合独立 `.srt` 供达芬奇 `File → Import → Subtitle` 导入。
- **`<stem>.otio`（OpenTimelineIO）**：达芬奇免费版/工作室版原生导入格式，显式分轨 `V1` + `A1_Dialogue` / `A2_SFX` / `A3_RoomTone` / `A4_Music` + `Marker.2`。
- **`<stem>.edl`（CMX 3600）**：24 fps 非丢帧 SMPTE 时间码。
- **`jianying_draft/`**：含 `draft_content.json`（微秒整数时间轴 + 精确 UTF-16 字幕样式偏移）与 `draft_meta_info.json`。
- **`resolve_pack/`**：打包时间线、`.cdl`、`.cube` LUT、`.srt`、全部 WAV 分干（`A1..A4` + `me_mix` + `master_mix`）与 `IMPORT_GUIDE.md`。
- `--validate` 校验 XML/JSON 结构、文件存在性、整数帧对齐、零同轨碰撞与总帧数一致。

---

## 5. 商业交付自动化质检与四图谱人工终审

每次出片后必须执行交付质检，并**由人眼与人耳实看 4 张图谱与成片**（严禁以自动脚本通过替代真实看片）：

```powershell
python -B -X utf8 scripts/flow_delivery_qa.py `
  --edit-ir exports/my_spot_pro/MySpot_v1.edit_ir.json `
  --out-dir exports/my_spot_pro/qa `
  --nle-dir exports/my_spot_pro/nle `
  --baseline exports/my_spot_legacy/old.mp4 `
  --asr
```

- **硬门禁 (`qc_report.json` / `qc_report.md`)**：
  1. **封装与色标**：核验准确宽高、`SAR 1:1`、严格 `24/1` CFR、标准 **`bt709 / bt709 / bt709 / tv`**（遇到 `smpte170m` 或 `iec61966-2-1` 直接报 `ERROR`）、零解码错误与音画零漂移。
  2. **响度与切点连续性**：`ebur128` 核验综合响度落入目标 `±0.5 LU`、True Peak `<= 上限`、零数字削波，逐切点扫描音频凹陷（拦截旧版 7.5ms 淡出静音断裂）。
  3. **画面瑕疵与跨镜一致性**：`blackdetect` / `freezedetect` + 逐镜 `p05 / medY / p95 / R:B / hf_energy` 统计（传入 `--baseline` 时自动输出前后量化对照表）。
  4. **字幕安全区与洁净母版对照**：对比洁净版与字幕版确认非字幕帧零污染，实测 `9:16` 字幕底边净空 `>= 21%`（`<18%` 直接 `ERROR`），同时检查 CPS 与重叠；可选 `--asr` 跑离线 SenseVoice 盲听写核对。
  5. **非编工程复验**：传入 `--nle-dir` 时联动执行 `validate_nle_exports()`。
- **四张必审图谱**：
  - `qa_before_after_100pct.png`：原像素 100% 局部对照（查人脸肤质、反泥塑/反过锐、暗部黑位与高光滚降）
  - `qa_color_match_sheet.jpg`：全镜顺序色温/曝光/黑位接触表 + `9:16` / `2.39:1` 安全区辅助线
  - `qa_junctions.jpg`：逐切点出帧/入帧对照条带与切点音频连续性读数
  - `qa_audio_timeline.png`：母带波形、切点/J-L 括号、EBU R128 响度曲线、逐镜原声 vs 拉齐响度柱状图与 4 轨分干/字幕时间条

交付签收四步：无声盲看确认视觉叙事与安全区 → 纯听盲审确认零爆音/零底噪跳变/人声清晰 → 完整声画观影 → 核实 `resolve_pack/` 资产齐全。
