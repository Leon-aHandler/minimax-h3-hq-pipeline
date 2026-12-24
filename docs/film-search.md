# 在本机检索影视制作知识

在 Windows 双击仓库里的 [打开影视知识检索.cmd](../打开影视知识检索.cmd)。已启动时会重新打开本机页面。网页只监听 127.0.0.1，默认端口 8767。用 [停止影视知识检索.cmd](../停止影视知识检索.cmd) 停止，或在运行服务的终端按 Ctrl+C。无需注册、网络或显卡。命令行和两条工作流可在网页服务关闭时独立工作。

## 把问题问到能核对的地方

| 任务 | 可直接输入的问题 | 如何判断 |
| --- | --- | --- |
| 找开场动作 | 不用旁白，怎样让观众看出母亲舍不得把店里的东西卖掉？ | 比较人物选择、道具与对手反应。待试拍的办法需要实际验证。 |
| 找表演方案 | 演员说话像背书，怎么自然一点？ | 把“日常交谈”与说话目的、重音放在一起试。一次只改一个条件。 |
| 复现参数 | 雨夜车内 H3 二采实际用了几步，什么尺寸？ | 打开实跑记录的复现条件与二采原片，区分原片、对比版和超分。 |
| 回看反例 | 心声镜头出现张嘴跟读时怎么复核？ | 用排障模式。先看失误版本，再检查适用引擎。 |
| 精确找卡 | `structures.choice`、`openings.friction` 或 `profiles.natural` | 用编号直达原始 JSON 项，核对来源编号、版本和使用条件。 |

选择“查资料”可查看资料线索。创作模式保留候选和正例。排障模式提高失败案例的优先级。执行筛选只列出当前有效且已通过多项目复核的 K5 卡。没有 K5 时空结果符合预期。接入方式见 [双工作流与后期复核](kb-workflow.md)。

## 命令与接口

在仓库根目录打开 PowerShell。

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
& $py -B -X utf8 scripts/setup_film_kb.py
& $py -B -X utf8 scripts/film_search.py index
& $py -B -X utf8 scripts/film_search.py search '人物说话像背书，怎么自然一点？' --stage acting --limit 3
& $py -B -X utf8 scripts/film_search.py search 'structures.choice' --json
& $py -B -X utf8 scripts/film_search.py plan '夫妻在厨房争执，克制地演，结尾反转' --engine flow
& $py -B -X utf8 scripts/film_search.py history --verdict failed
& $py -B -X utf8 scripts/film_search.py issues
& $py -B -X utf8 scripts/film_search.py serve --open
```

脚本调用时将仓库 scripts 目录加入 Python 搜索路径。复用一个实例可复用向量索引。每次结果都包含索引快照号、检索方式、耗时、是否缺乏证据、原文路径和行号。原文更新后优先用卡片编号、版本与来源三者复核。

```python
from film_kb import KnowledgeBase
kb = KnowledgeBase(mode="hybrid")
result = kb.search("两个人一边说话一边推门，8 秒够吗？", limit=5, purpose="research")
if not result["abstained"]:
    for hit in result["hits"]:
        print(hit["title"], hit["source"], hit["line"], hit["text"])
```

## 数据约定

- 主要原文是相邻 movies 工程的 `projects/AI短剧知识库`。可用环境变量 `FILM_KB_LIBRARY` 指定同结构的库。按小节、段落、表格行提取，表头和邻文保留为上下文。V2 独立结构、开场等卡保留完整小节。复制的 HTML、运行日志、备份与媒体均不进入扫描范围。
- 项目中的 [film_v2.json](../knowledge/film_v2.json) 保持版本 2。共享编号为 `structures.<id>`、`beats.<id>`、`openings.<id>`、`staging.<id>`、`camera.<id>`、`benchmarks.<id>`。检索卡保留 `film` 字段、来源、原文和检查项。检索时验证结构的节拍和来源引用。对白继续读 [dialogue.json](../knowledge/dialogue.json) 的 rules / profiles。定向收录两条流程的操作文档，清单由 store.py 的 sources 定义。
- 本地新增的独立经验卡放在 `runtime/film-kb/cards/*.json`，共享卡放在 `knowledge/cards/*.json`。示例见 [两份有依据的镜头记录](../knowledge/cards/verified-scenes.json)。使用 `{"schema":"film-kb/v2","cards":[...]}` 包装。这是额外的经验记录格式，V2 课程目录无需改写。每张卡必填 id、title、text、stage、engine、level、version、status、evidence。tags、conditions、exclude、related 可补充检索词、适用边界和关联。日期 expires 为最后有效日，格式 YYYY-MM-DD。跨版本替代使用新编号及 supersedes 数组。对同引擎、制作阶段、scope 和 key 下相异的 value，隔离所有冲突卡，等待人工判定。普通散文中的互相矛盾观点仍需人工核对。
- 使用原件确定事实。K0 为线索，K1 为一般参考，K2 为试拍候选。K3 要求 verification 指明实测，K4 再要求 approval 记录明确认可，K5 再要求至少两个不同 projects 及明确 stage。只有人工核实才有资格提升等级。字段完整性检查不能证明内容真实。
- 收藏、有帮助、不相关、认可效果、实践失败都记录到本地。原文版本变更后保留历史并停止沿用旧反馈。“实践失败”会使该版本退出创作和执行筛选。普通好评不能解除它。重新审核使用 `review <id> --revision <当前版本指纹> --level K3 --record <实测依据>`，更高级别还需 `--approval` 和 `--projects`。从 `get <id>` 查看版本。录入失败案例时应写明镜号、版本、时间点和原因。反馈备注仅存在本机历史中。需要跨问题搜索的完整结论可写成独立经验卡。
- 运行目录默认 `runtime/film-kb`，可用 `FILM_KB_HOME` 隔离索引及反馈。索引、反馈、审核记录在 index.sqlite3。备份时停止网页与其他写入进程，保留整个目录及原始笔记。用 `index --rebuild` 重建条目会保留审核与反馈。请勿用删除数据库的方式刷新。

## 检索和维护

先用中文相邻双字、英文术语和数字做 SQLite FTS5 检索，同时让 BGE-small-zh-v1.5 生成本地向量，FAISS 召回候选。融合排名后用 BGE-reranker-base 重排，再检查机型、时间、指标、反馈与适用性。排序分值只用于一次检索内的比较。问题超出资料范围时可能仍会返回相似结果，涉及参数、平台规则与归因须回看原文。

初次建库校验 SHA-256。以后自动检查文件元数据，变动文档按哈希重建，未变更内容复用向量。手动刷新会重新读取文件校验内容。资料变更、删除、到期在下一次刷新生效。格式错误时整次事务回滚，并显式报告。向量索引加载到内存，小库精确搜索，从 30,000 条起切换到 HNSW。大库首次启动和变更后需要重新组装向量索引，尚未做百万级验证。

模型固定在项目 runtime 下的 models 目录，来源为 [BGE 中文编码器](https://huggingface.co/Xenova/bge-small-zh-v1.5) 和 [BGE 重排器](https://huggingface.co/Xenova/bge-reranker-base) 的量化 ONNX 文件。只使用 CPU。维护命令 `scripts/setup_film_kb.py` 默认只读检查。缺失时使用同一个 Python 加 `--install` 下载固定版本和校验文件。服务、检索、回归和制作命令不下载模型。auto 模式在缺少模型时会显示 lexical 模式，显式 `--mode hybrid` 则要求模型齐全。

## 回归检查

```powershell
& $py -B -X utf8 -m unittest discover -s tests -p 'test_film_kb*.py'
& $py -B -X utf8 tests/test_kb_workflow.py
& $py -B -X utf8 tests/verify_kb_hooks.py
& $py -B -X utf8 tests/eval_film_kb.py --split all --check-only
& $py -B -X utf8 tests/eval_film_kb.py --split all --out runtime/film-kb/new-report.json
```

报告使用新文件名。命中要求指定文档与全部证据短语出现在同一条结果。开发集 70 道，保留集 30 道。今后如用保留题调整了排序，应另建未参与调试的新题复验。
