# H3 和 Google Flow 默认使用本机知识库

新镜头可直接使用现有 H3 三段式提示词或 Flow 分镜 JSON。H3 在生成预检时、Flow 在新建计划时自动查库。网页服务可以关闭。生成前会按动作、景别和对白补充适用的方向，保留明确指定的分镜卡和表演卡。采样设置、引导图、原话、H3 声音段、剪点和字幕保持原样。

## 从创作需求到分镜

有一句话需求时，先用 `film_search.py plan` 查剧作、开场、调度、摄影、表演、制作和后期依据，再确定人物和动作。已有关键情节时，参考[《最后一张票》简报](../examples/knowledge-brief.json)填写场景、动作和原句。可以给出无序的 `moments`，也可以用 `shots` 固定顺序。未指定的结构、节拍、开场、调度和摄影会从 V2 选取，供两引擎共用。

在仓库根目录执行以下离线流程。使用新目录，避免覆盖已选定的计划。

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
$dir = 'runtime/knowledge-brief-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
& $py -B -X utf8 scripts/film_search.py plan "哥哥想赶末班车，却不愿妹妹独自看店。怎样用一个道具表现两难？"
& $py -B -X utf8 scripts/film_lesson.py examples/knowledge-brief.json --out-dir $dir
& $py -B -X utf8 scripts/run_two_pass.py --prompt-file "$dir/h3/S01.txt" --pass1-width 576 --pass1-height 1024 --width 864 --height 1536 --dry-run
& $py -B -X utf8 scripts/flow_omni.py prepare --workflow "$dir/flow.json" --refs . --run "$dir/flow-run"
& $py -B -X utf8 scripts/flow_omni.py board --run "$dir/flow-run"
```

- 在 `project.json` 修改已补全的故事和分镜，另存后重新导出。完整工程沿用手选卡片。简报需有可拍动作，缺少合适结构时会提示补全。
- `review.json` 中 `draft.evidence` 可查每项自动选择的出处。H3 干跑的 `final_prompt` 和 Flow 的 `prompts/*.txt` 是最终模型输入。正式 H3 查看 `preflight.json`，Flow 查看 `plan.json` 或本地看板。
- `knowledge_review.applied` 记录本轮追加的方向和卡片版本。明确给出的 `film` 和 `performance` 直接参与原生编译，不重复追加。没有安全匹配时该数组为空。
- [短剧钩子](drama-hooks.md)默认开启。`review.json` 的 `hook_arc` 串联首镜、线索和结尾。`knowledge_review.hooks.cues` 单独记录视觉、听觉和剧情方向及时间范围。共享后期 V1 和 V2 的交付报告见 `QC/drama-hooks.json`。
- `knowledge_review.checks` 提示运镜冲突、对白过长、静音与发言并存等风险。每秒五个汉字或单词只用于试读提醒。遇到创作冲突会保留输入，提示人工复核。Flow 还检查最终计划中的严重制作问题和预算上限。预警不会自行重写原词、调整参数或消费积分。

## 应用边界与复现

| 情况 | 处理方式 |
| --- | --- |
| 新镜头省略开关，或使用 `true` | 自动检索、应用并复核。只在缺少明确选择且证据适用时追加方向，每镜常规方向最多三项，钩子各通道最多一项。 |
| H3 首行 `@knowledge false` 或 Flow 顶层/镜头 `"knowledge": false` | 关闭自动检索与追加。Flow 镜头设置优先于顶层。原有手选分镜和表演卡仍会编译。 |
| H3 首行 `@knowledge {"hooks":false}` 或 Flow 设 `"hooks":false` | 只关闭钩子，保留一般知识应用。仅含 `hooks` 的对象属于创作开关。 |
| H3 或 Flow 指定检索问题、其他复核配置对象 | 沿用原来的只复核行为，避免把研究问题误当成生成要求。 |
| 旧项目原始文件、没有历史计划 | H3 生成命令或 Flow 的 `prepare` 加 `--no-knowledge`。未改动的三份仓库基准提示词和原版 Flow EP03 按内容识别，默认保持旧行为。 |
| 已有 Flow 运行目录 | 原样复用同一计划、镜头指纹和证据，校验工作流、参考图及外部外观配置。要应用新知识，另建 `--run`。 |
| H3 分阶段续跑或已完成的具名输出 | 校验封存提示词、输入签名和输出文件。重拍使用新目录或输出路径。 |

工作流首次查询时检查本地资料变动，更新受影响的索引，复用未变内容的向量。相同问题在同轮编译中复用。知识库发生变动后请新建计划，避免新旧依据混用。外部笔记目录可由 `FILM_KB_LIBRARY` 指定。新机器没有默认笔记目录时，生成工作流使用独立的内置资料索引；缺模型时使用关键词检索。指定目录不存在、资料格式错误等情况会明确报错。

自动应用核对来源、版本与有效状态。只允许仓库分镜和表演库中通过校验的方向字段以及匹配版本的钩子卡对应的固定措辞，另有一条“每镜一个动作”原则使用预设的简短措辞。普通笔记原文、用户反馈、证据编号与复核问题仅供本地查看。不要对外发送本地计划、复核记录或看板。

## 三个只复核的离线示例

在仓库根目录运行。使用本机已有索引和模型，首次检索可能需要建立索引。示例只做预检和本地准备，不启动 ComfyUI，不提交 Flow，不需要联网。

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
& $py -B -X utf8 scripts/run_two_pass.py --prompt-file examples/kb-h3.txt --dry-run

$run = 'runtime/kb-flow-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
& $py -B -X utf8 scripts/flow_omni.py prepare --workflow examples/kb-flow.json --refs . --run $run
& $py -B -X utf8 scripts/flow_omni.py board --run $run

& $py -B -X utf8 scripts/post_delivery.py examples/kb-post.json --out-dir runtime/kb-post-check --check
& $py -B -X utf8 scripts/post_delivery.py examples/kb-post.json --out-dir runtime/kb-post-check --check --v2
```

- [H3 雨夜车内](../examples/kb-h3.txt) 核对二采配置。查看 `preflight.knowledge_review`。去掉第一行即为仓库雨夜基线提示词。检索配置保存在当前进程，导出的节点图和模型输入都不携带检索问题或答案。正式运行的预检文件在独立运行目录中。分阶段恢复仍校验原始提示词文件的精确哈希，勿改已锁定文件。
- [Flow 裁缝铺开场](../examples/kb-flow.json) 分别检索编剧与开场。打开对应运行目录的 `board.html`，展开“本地知识复核”，或读 `plan.json` 的 `jobs.S01.knowledge_review`。提示词文件、复制按钮及镜头生成指纹不包含检索内容。执行收片复核时会保留带原片哈希的 `qa/S01/knowledge-review.json`。
- [后期对白质检](../examples/kb-post.json) 使用仓库已有的本地 H3 样片。`--check` 把知识复核单打印到终端，不写交付目录。通过 `post_delivery.py` 正式导出时，复核单单独保存为 `QC/knowledge-review.json`，V2 多画幅共用主目录的记录。

检索单可能包含本地研究记录。对外发送时只选择需要交付的成片、分轨或工程文件，单独保管本地计划、看板与质检资料。

## 可选设置与提问

H3 将 `@knowledge` 独占首行，后面依次为可选的 `@film`、`@performance` 和原有三段提示词。使用默认设置时可以省略这一行。

```text
@knowledge true
@knowledge 怎样避免两个人接话像背稿？
@knowledge {"stages":["story","opening","directing","camera"],"purpose":"create","limit":2}
```

Flow 在工作流顶层或单镜头中写 `"knowledge": true`，也可以用同样的自然语言问题或配置对象。镜头设置完整覆盖全片设置，`false` 跳过该镜。重开同一计划时保留原有复核单。改变检索配置或希望比较更新后的证据时，使用新运行目录。

后期在时间线顶层写 `"knowledge": true`，根据素材来源、字幕和转场准备复核问题。也可指定 `"knowledge": {"stage":"post","query":"压缩接话空隙时怎样保留呼吸和反应？"}`。

| 设置 | 作用 |
| --- | --- |
| `query` | 自然语言问题，最多 500 字。省略时按当前镜头和表演卡构造问题。 |
| `stage` 或 `stages` | 一个阶段或一组不同阶段。候选为 `story`、`opening`、`directing`、`camera`、`acting`、`production`、`post`、`market`、`any`。手写问题且未指定阶段时全库检索。 |
| `purpose` | `research` 查资料，`create` 找创作参考，`execute` 筛选可执行规则，`diagnose` 排查问题。镜头默认 `create`，后期默认 `diagnose`。显式配置对象仅提供复核材料。 |
| `limit` | 每个阶段取 1 到 5 条，生成前默认 2 条，后期默认 3 条。 |
| `min_level` | 最低证据等级，整数 0 到 5。查资料默认 0，其他用途默认 1，并且须满足对应的用途要求。 |

选择自动检索时，已有 [影视制作 V2](../knowledge/film_v2.json) 分镜卡会依据结构、节拍、开场、调度、摄影和选用的对照案例构造对应问题。存在对白时，再查[共用对白卡](../knowledge/dialogue.json)；所有启用检索的镜头都附带生成前复核。引擎从实际工作流取得，混剪允许查两条路线。

## 读懂证据

`knowledge_review.items` 按阶段排列，每项均给出提问、人工复核问题、检索模式和证据清单。证据保留知识编号、文件名、行号、原文摘录、等级与当前状态。K2 为候选试拍，K3 有本机验证，K4 在原场景获认可，K5 经多项目验证。命中失败记录时先核对状态。若 `abstained` 为真，证据清单为空，表示当前范围没有足够依据。此时可换用更具体的问题，或切到 `research` 查原始记录。

修改接入代码后可运行 `python -B -X utf8 tests/test_kb_workflow.py`。这组测试以隔离的检索客户端验证指纹、旧项目、来源展示与拒答路径，并用临时 SQLite 索引复核过期及被替代条目的排除。用 `python -B -X utf8 tests/verify_kb_hooks.py --out runtime/hooks-check.json` 检查真实混合检索、双工作流提示词对照、计划复现和简报自动分镜。报告文件名不能重复。
