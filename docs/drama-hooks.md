# 短剧钩子设计

[八模块手册](drama-hooks-catalog.md) · [40 张 V2 知识卡](../knowledge/cards/drama-hooks.json) · [五镜头简报](../examples/drama-hook-brief.json) · [实片复核](hook-review.md)

H3、Google Flow 新建镜头及共享后期交付默认开启。先写观众想知道什么，再把答案落实到后面的动作上。剧情、视觉和听觉可以围绕同一件事分工。镜头可以留白，原台词、动作限制和声音要求优先。

## 从《末班车之前》试一遍

哥哥要赶末班车，妹妹按住了车票。她为什么拦他？哥哥看见她包扎的指尖，放下车票，接过钥匙。每一处声音都来自简报中已有的动作。

| 成片时间 | 画面与剧情 | 声音 | 检查 |
| --- | --- | --- | --- |
| 0–5 秒 | S01 先看按住车票的手，让动作受阻 | 手掌触纸的轻响与接触同步 | 前三秒看得出谁拦谁，第五秒仍保留原因 |
| 5–10 秒 | S02 哥哥望向店外 | 保留远处的汽笛 | 过渡镜头不再叠加重音 |
| 10–15 秒 | S03 移开手，露出包扎的指尖 | 纸张摩擦 | 观众能否从细节重新理解第一镜 |
| 15–20 秒 | S04 哥哥收回手，放下车票 | 保留“你去吧，今天我守店。” | 不插入新的悬念，复听尾字 |
| 20–25 秒 | S05 交接钥匙，用行动给出答案 | 钥匙轻碰 | 接住钥匙后再结束 |

在仓库根目录运行以下 PowerShell 命令。只准备本地计划，不启动生成或调用 Flow。

~~~powershell
$py = 'C:\AI\pi-H3\python\python.exe'
$dir = 'runtime/hooks-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
& $py -B -X utf8 scripts/film_lesson.py examples/drama-hook-brief.json --out-dir "$dir/lesson"
& $py -B -X utf8 scripts/run_two_pass.py --prompt-file "$dir/lesson/h3/S01.txt" --pass1-width 576 --pass1-height 1024 --width 864 --height 1536 --dry-run
& $py -B -X utf8 scripts/flow_omni.py prepare --workflow "$dir/lesson/flow.json" --refs . --run "$dir/flow"
& $py -B -X utf8 scripts/flow_omni.py board --run "$dir/flow"
& $py -B -X utf8 scripts/post_delivery.py examples/kb-post.json --v2 --check --out-dir "$dir/post"
~~~

最后一行独立检查仓库中的雨夜实片，供收片前熟悉后期入口。五镜头示例的计划没有对应的生成成片。

## 去哪里看结果

- **简报**可提供 `story.hook_question`、`story.payoff` 和 `story.next_question`。打开 `lesson/review.json` 查看 `hook_arc` 的首镜、兑现镜和成片帧范围。自动排布时相距不足六秒的中间镜头留作过渡，显式指定角色优先。具体时间按实际剪入帧数计算。
- **H3** 的 `@knowledge` 设置由预检解析。查 `preflight.json` 的 `knowledge_review.hooks`。方向加入综合描述，保留原对白及环境声、配乐两个原始字段。两次采样共用这份方向。干跑可核对 `final_prompt`。
- **Google Flow** 的 `plan.json`、`board.html` 和 `prompts/*.txt` 分别供查计划、看分镜和核对模型输入。方向在计算任务指纹前生效。已保存计划按原指纹复用。`timeline.json` 给后期传递角色、声音限制、卡号和经裁切、变速换算的区间。
- **共享后期**使用 `post_delivery.py`。H3 可从 `run`、`checkpoint` 或相邻 `镜头名.preflight.json` 继承时间，手写镜头配置优先。独立清单可根据剪入区间、字幕和对白标记安排声音。`--check` 只列计划，正式交付时每个画幅的 `QC/drama-hooks.json` 分开记录 `planned`、`applied` 或 `skipped` 及原因。以 `results` 的实际状态为准。
- **审片**按[实片复核说明](hook-review.md)将计划、回执、成片哈希和解码时间对齐。`--save` 才会在本机登记。待评记录为 K0，明确失败的记录用于排查。有有效回执、窗口内时间点和人工评价才能形成通过的 K2 经验。新增笔记和经验卡在下一次检索时自动检查并更新索引，已有计划保持原样。

钩子检索使用 V2 的 `film.module`，覆盖分类、对白、音效、配乐、声画组合、时间轴、失败模式和实片验证。按目录来源、状态、等级、版本和失败反馈筛选，兼容候选不止一项时再用场景重排。每个通道最多一条，听觉优先保护对白。未匹配或有冲突时可以跳过。普通笔记和反馈可供检索，自动写入模型的措辞来自已核验的内置方向。检索依据、审核记录和文件路径只留在本机。

## 只关掉不需要的部分

| 需要 | H3 提示词首行 | Flow 工作流或镜头 |
| --- | --- | --- |
| 保留常规知识应用，停用钩子 | `@knowledge {"hooks":false}` | `"hooks":false` |
| 本镜只保留原声音要求，允许视觉和剧情方向 | `@knowledge {"hooks":{"audio":false}}` | `"hooks":{"audio":false}` |
| 指定悬念收束位置 | `@knowledge {"hooks":{"role":"ending"}}` | `"hooks":{"role":"ending"}` |
| 停用全部自动知识应用 | `@knowledge false` | `"knowledge":false` |

简报可在项目或镜头上设 `hooks`。可选角色为 `auto`、`opening`、`middle`、`ending` 和 `bridge`。`audio`、`visual`、`story` 分别控制三个通道，`seconds` 限制设计范围。手写知识研究问题仍按[原有复核流程](kb-workflow.md)执行。

后期清单可在顶层或单个镜头设置 `"hooks":false`，也可以用 `"hooks":{"audio":false}` 保护声音。清单顶层 `"knowledge":false` 一并关闭钩子。额外的后期知识复核仍由 `"knowledge":true` 或研究问题启用。

## 实际混音与剪点

- 在可用的独立 A3 环境声轨上为首个对白窗两侧各留 80 毫秒，目标衰减 2.5 dB。无对白时可在需要突出的现有细节附近短暂压低 2 dB。渐入渐出段的平均变化小于平台段。钩子增益不会直接改写 A1 原声和 A2 音效。
- 仅在有独立授权配乐 A4 时让出对白或恢复原音量。已有音量自动化、锁轨、无素材、静音或过密的重音会限制操作。系统不新建配乐，不克隆声音，不从混合原声中推断某个物件的音效。
- 声音先行要求两侧明确无对白、可用的源片前余量、正常速度和兼容剪点。没有把握时保留原剪辑。V2 仅在已开启节奏自动调整时保护锚点。默认不强制改变剪点。
- 计划时间用于指导表演、剪辑和复核，生成结果可能偏移。静音看动作、只听声音、最后声画合看，再记录人工意见。技术指标无法证明观众留存有变化。

## 复验

在已有检索模型、FFmpeg 和示例素材的本机执行。每次选择新目录。若未设置 `FILM_KB_HOME`，以下两个脚本分别在自己的输出目录里建立测试索引。

~~~powershell
& $py -B -X utf8 tests/verify_drama_hooks.py --out-dir "$dir/verification"
& $py -B -X utf8 tests/verify_hook_delivery.py --out-dir "$dir/delivery"
& $py -B -X utf8 scripts/hook_review.py --plan "$dir/delivery/v2-default/QC/drama-hooks.json" --media "$dir/delivery/v2-default/Film.mp4"
~~~

第一项核对编号和八类自然语言检索、五镜头的两端最终提示词、对白、时间和计划重放。第二项使用已有 H3 片段和固定种子的独立测试噪声，实际导出两组开启与关闭钩子的对照，并对解码分轨扣除全片响度调整后测量差异。第三项按实际主片回执复核，默认不写入经验库。
