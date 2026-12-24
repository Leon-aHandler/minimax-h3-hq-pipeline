# H3、Google Flow 与共享后期的本地知识复核

镜头输入里的 `knowledge` 控制检索。省略或设为 `false` 时不会加载检索模型、索引或改写旧提示词。开启后会给出复核问题、原文摘录、证据等级、状态和出处。拍摄时仍由创作者决定采纳哪些建议。复核单中的文字不会作为模型指令，也不会自动改变台词、采样参数、调色或剪点。

## 三个离线示例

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

## 启用和提问

H3 将 `@knowledge` 独占首行，后面依次为可选的 `@film`、`@performance` 和原有三段提示词。下面三行任选一行。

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
| `purpose` | `research` 查资料，`create` 找创作参考，`execute` 筛选可执行规则，`diagnose` 排查问题。镜头默认 `create`，后期默认 `diagnose`。所有用途都只提供复核材料。 |
| `limit` | 每个阶段取 1 到 5 条，生成前默认 2 条，后期默认 3 条。 |
| `min_level` | 最低证据等级，整数 0 到 5。查资料默认 0，其他用途默认 1，并且须满足对应的用途要求。 |

选择自动检索时，已有 [影视制作 V2](../knowledge/film_v2.json) 分镜卡会依据结构、节拍、开场、调度、摄影和选用的对照案例构造对应问题。存在对白时，再查[共用对白卡](../knowledge/dialogue.json)；所有启用检索的镜头都附带生成前复核。引擎从实际工作流取得，混剪允许查两条路线。

## 读懂证据

`knowledge_review.items` 按阶段排列，每项均给出提问、人工复核问题、检索模式和证据清单。证据保留知识编号、文件名、行号、原文摘录、等级与当前状态。K2 为候选试拍，K3 有本机验证，K4 在原场景获认可，K5 经多项目验证。命中失败记录时先核对状态。若 `abstained` 为真，证据清单为空，表示当前范围没有足够依据。此时可换用更具体的问题，或切到 `research` 查原始记录。

修改接入代码后可运行 `python -B -X utf8 tests/test_kb_workflow.py`。这组测试以隔离的检索客户端验证指纹、旧项目、来源展示与拒答路径，并用临时 SQLite 索引复核过期及被替代条目的排除。真实检索质量另用现有知识库测量。
