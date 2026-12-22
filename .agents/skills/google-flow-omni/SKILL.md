---
name: google-flow-omni
description: "在此仓库用已登录的 Google Flow（Omni 1.2 Flash / Veo 3.1）完成商业片/短剧全流程制片：前置 Look Bible 与电影品味审校、单目录多版本收片与点数账本、BT.709 色彩统一与 12-bit 光学显影、4 轨 Murch 混音、达芬奇/剪映非编往返导出及商业交付质检。"
---

# Google Flow 商业级生产与专业后期 Skill

新写对白时查阅[对白表演与声音复核](../../../docs/dialogue-direction.md)与[共用知识库接入](../../../docs/dialogue-integration.md)。在工作流或对白镜头填写 `performance`，将剧本原词留在成对引号内，逐镜核对 `prompts` 与 `performance_review`。使用已有计划时保留原指纹，复听时结合原声、无声画面和完整混音决定取舍。

从仓库根目录执行，先读 `agent.md` 与完整操作手册 [docs/google-flow-omni.md](../../../docs/google-flow-omni.md)。这是独立的云端 Flow + 本地专业后期路线，**严格保护**现有 MiniMax H3 冻结基线与已导出历史目录。

1. **分清本地与云端边界**：审校、准备、多版本管理、色彩统一、12-bit 光学、4 轨混音、非编导出和交付质检全部纯本地完成。云端生成仅按用户明确授权的项目、镜头范围、型号和点数上限执行；绝不开启网页永久自动批准或读取 Cookie/账号密钥。
2. **前置商业制片与强制开拍前 Linter**：
   - 优先读运行目录 `plan.json` 并跑 `flow_omni.py status --run <RUN>`；新片复制配置模板，支持 `9:16` / `16:9` / `2.39:1` / `1.85:1` / `4:5` / `1:1` 与 `Omni 1.2 Flash` / `Veo 3.1` 族模型，并绑定 `look_bible.json`、`client_brief.json` 与 `budget_cap_credits`。
   - 准备阶段可加 `--clean-refs` 轻度保边去砂纸；**花费任何云端点数前必跑** `flow_omni.py lint --run <RUN> --profile <commercial_hero_30s|strong_conflict_short|kishotenketsu_drama|visual_poem_essay|high_density_montage>`，确保 `ERROR = 0`（清除塑料泛词、严禁在 Flow 提示词写死胶片颗粒/暗角、单镜单轴运镜、原生音画明确禁配乐与字幕、控制 Ingredients `<=3` 张、遵守预算上限）。
3. **云端核对与防重占位**：通过内置浏览器操作已登录的 [Google Flow](https://flow.google.com/)，先查媒体库与已有对话避免重复扣点；确认 `ready` 后在点击生成前执行 `flow_omni.py reserve --shot <ID> [--credits N]`（同镜复拍加 `--retake`，无需另开 `run02..08` 目录）。首尾帧严格放入首尾帧栏位，不与普通参考图混用。
4. **单目录多版本收片与单镜盲检**：下载原片后执行 `flow_omni.py ingest --shot <ID> --source <mp4> [--credits N] [--take-note ...] [--reject-reason ...]`（自动落盘 `takes/<ID>/take-01.mp4..` 并更新活动定版 `takes/<ID>.mp4`），多版择优用 `select-take --shot <ID> --take <N>`。每镜必跑 `review --shot <ID> --asr` 查看接触表、100% 局部图与双盲 ASR，实看表演与口型，检查串声与专名。
5. **专业后期精装配（`--profile pro`）**：修订 `timeline.json`（含 `scene_id`、转场、J/L-Cut、4 轨音频与安全区字幕）后，依次执行 `--check`、`--test` 与正式导出：
   - 纯 Flow 和混剪项目统一用 [共享后期与交付](../../../docs/shared-post.md) 的 `scripts/post_delivery.py <timeline.json> --out-dir <新目录> --name <STEM>`。混剪时每段写明 `engine` 为 `flow` 或 `h3`，保留各自原声。正式导出自动完成第 6 步的非编导出与技术质检，按需加 `--asr`。
   - 自动完成 **BT.709 TV** 色彩规范化（修复 Flow `smpte170m / iec61966-2-1` 色标）、线性光按场自动配色 + **ASC CDL (`.cdl`)**、**12-bit `gbrp12le` 光学物理显影**（`commercial_clean_luxury` / `commercial_warm_lifestyle` / `kodak2383_*` / `arri_natural_deadpan` + 可选 `--clean-veo`）、**4 轨 Murch 混音**（等功率交叉淡化、Room Tone 铺底、BGM 闪避、两遍 `loudnorm` + `aresample=48000`）、安全区字幕与规范 **`<stem>.edit_ir.json`**。
6. **非编工程往返与商业交付质检（人眼/人耳终审门禁）**：
   - 查看 `nle_validation.json` 和 `QC/qc_report.md`。仅分步复核历史项目时手动运行下列两条命令。用 `scripts/flow_nle_export.py --edit-ir <edit_ir.json> --out-dir <NLE_DIR> --validate` 输出并校验 FCPXML 1.10、原生 Resolve `.otio`、CMX 3600 `.edl`、剪映草稿与 `resolve_pack/`。
   - 运行 `scripts/flow_delivery_qa.py --edit-ir <edit_ir.json> --out-dir <QA_DIR> --nle-dir <NLE_DIR> [--baseline <old.mp4>] [--asr]`，确认 `qc_report.json` 零 `ERROR`（BT.709、响度/真峰值、零切点凹陷、9:16 底部 `>=21%` 安全净空、非编校验通过），并**亲眼审查 4 张图谱**（`qa_before_after_100pct.png`、`qa_color_match_sheet.jpg`、`qa_junctions.jpg`、`qa_audio_timeline.png`）及完整声画成片后，再向用户交付并汇报版本、点数与未完成项。
