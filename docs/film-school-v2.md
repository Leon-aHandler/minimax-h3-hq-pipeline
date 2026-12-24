# 影视制作知识库 V2 在 H3 与 Google Flow 中的用法

**第二轮**　[离线分镜选卡器](../../movies/projects/AI短剧知识库/分镜选卡器.html) · [编剧、叙事与商业短剧](../../movies/projects/AI短剧知识库/00-影视制作V2/07-编剧叙事与商业短剧.md) · [《别裁右边》六镜实作](../../movies/projects/AI短剧知识库/00-影视制作V2/08-别裁右边导演与摄影.md) · [A 有问句](../examples/film-school-portrait.json) · [B 无问句](../examples/film-school-portrait-silent-offer.json)

[学习首页](../../movies/projects/AI短剧知识库/README.md) · [分镜卡与来源](../knowledge/film_v2.json) · [共享表演卡](dialogue-integration.md) · [五镜母稿](../examples/film-school-tailor.json) · [EP03 两版实剪](../examples/film-school-ep03/README.md)

新项目默认[检索、应用与复核](kb-workflow.md)。使用[创作简报](../examples/knowledge-brief.json)可先自动编排节拍、调度和摄影，再导出 H3 与 Flow 分镜。手动填写的 `film` 保留原有选择与中文审片问题。复现未保存计划的旧工程可加 `--no-knowledge`。

## 红果前三集对照

点卡号打开选卡器，在「复核问题」里逐项看开场设计、人物动机、情绪变化、反转铺垫和单集结尾。先找与当前创作问题相近的一集，再按自己的剧本选择结构、节拍、调度和摄影。

| 剧名 | 第 1 集 | 第 2 集 | 第 3 集 |
|---|---|---|---|
| 《家里家外》 | [family01](../../movies/projects/AI短剧知识库/分镜选卡器.html#family01) | [family02](../../movies/projects/AI短剧知识库/分镜选卡器.html#family02) | [family03](../../movies/projects/AI短剧知识库/分镜选卡器.html#family03) |
| 《盛夏芬德拉》 | [vertical01](../../movies/projects/AI短剧知识库/分镜选卡器.html#vertical01) | [vertical02](../../movies/projects/AI短剧知识库/分镜选卡器.html#vertical02) | [vertical03](../../movies/projects/AI短剧知识库/分镜选卡器.html#vertical03) |
| 《北往》 | [viewpoint01](../../movies/projects/AI短剧知识库/分镜选卡器.html#viewpoint01) | [viewpoint02](../../movies/projects/AI短剧知识库/分镜选卡器.html#viewpoint02) | [viewpoint03](../../movies/projects/AI短剧知识库/分镜选卡器.html#viewpoint03) |

在本机检索中选「平台市场」，或在命令行使用 `--stage market`。可搜「《北往》第三集人物动机」，也可用 `benchmarks.viewpoint03` 直达该卡。选卡器的「红果对照」会写入 `"benchmark":"viewpoint03"`。

- H3 复制选卡器的 `@film` 行，放在原提示词上方。预检后查看 `film_review.checks`。
- Google Flow 把选卡器导出的 `film` 对象合入镜头，编译后打开本地看板的「分镜复核」。

两端只换对照卡时，生成提示词和 Flow 生成指纹保持原样。把选中的方法落实到原创的镜内动作、构图或调度后，再预检新镜头。

## 做同一场戏的两套输入

在仓库根目录运行。下面的检查器只创建新目录、写工作流和本地预检文件，不启动模型，不向 Flow 提交。

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
$run = 'runtime/film-school-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
& $py -B -X utf8 scripts/check_film_lesson.py examples/film-school-tailor.json --out-dir $run
```

- 读 `validation.json` 确认两端审核项相同。逐镜查看 `h3/S01.preflight.json`、`flow/board.html` 和 `review.json`。生成用的源文件为 `h3/S01.txt` 等，以及 `flow.json`。看板只显示 Flow 计划。
- `flow/timeline.json` 保留原生预排。另存的 `flow/timeline-pro.json` 采用共享后期 Pro 预设和竖屏安全字幕样式。检查报告对应后者。拿到原片再查尾字、视线、字幕和动作，必要时调整入点和出点。
- 单纯导出源文件可用 `scripts/film_lesson.py` 替换上面的检查器。保留自己的已填审片单，新版本换目录。检查器要求新路径，导出器拒绝覆盖不一致的文件。
- 复制母稿制作新剧时，保留 `story` 中目标、阻力、代价、兑现、下一问。该教学模板按选定结构每节拍一镜、S01 起顺序编号，首镜带开场。原生接口允许同一节拍跨镜，自行规划剪辑。模板竖屏 24 fps，H3 每镜预检 124 帧，Flow 计划每镜 6 秒。剪辑可取 1–120 帧，有对白的镜头按 120 帧预排。此限制只针对这个练习的占位字幕。

## 已有项目只加一张卡

H3 在原始三段提示词上方放一行。若同时启用本地检索和表演，顺序为 `@knowledge`、`@film`、`@performance`、三段原文。第一行和第三行均可省去。输入交给 `run_two_pass.py`，不要把指令行直接贴给模型。

```text
@film {"structure":"choice","opening":"friction","beat":"want","staging":"opposed","camera":"pair","action":"Mother covers the closed shears as Daughter reaches over.","benchmark":"family"}
```

Flow 在对应镜头写入同一对象。已有镜头的素材、时长、台词及剪辑字段保留。

```json
{"film":{"structure":"choice","opening":"friction","beat":"want","staging":"opposed","camera":"pair","action":"Mother covers the closed shears as Daughter reaches over.","benchmark":"family"}}
```

顶层 `film` 可设共同字段，逐镜同名字段优先。仅首镜填写 opening，单镜 `film: false` 跳过，可用 `opening: null` 或 `benchmark: null` 清除继承。action 写单行可见动作，避免引号、标签和内嵌指令。对白仍写在 H3 的对白标签和 Flow 的引号内。留空 action 时从对象省略此键。

## 结构与节拍

| structure | 可用 beat，按教学模板顺序 |
|---|---|
| `choice` 两难选择 | want → block → clue → choose → payoff |
| `mystery` 线索改义 | clue → attempt → block → turn → payoff |
| `escalate` 喜剧升级 | rule → want → attempt → price → turn → payoff |
| `exchange` 关系换位 | want → block → attempt → choose → echo |
| `deadline` 限时任务 | want → rule → block → price → choose → payoff |
| `parallel` 双线汇合 | want → split → clue → meet → choose → payoff |
| `proof` 工具解题 | want → block → attempt → proof → payoff |
| `serial` 单集闭合与长线 | want → block → choose → payoff → echo |
| `subtext` 绕开真话 | want → offer → dodge → clue → admit → payoff |
| `relapse` 旧习复发 | rule → attempt → slip → price → choose → echo |
| `crossed` 各说各话 | split → cue → misread → attempt → meet → echo |
| `testimony` 两份证词 | claim → counter → clue → price → proof → turn |
| `relay` 任务接力 | owed → block → choose → payoff → handoff |
| `servicegap` 服务改案 | want → offer → veto → revise → proof → payoff |

| 参数 | 可用值 |
|---|---|
| [opening](../../movies/projects/AI短剧知识库/00-影视制作V2/02-开场设计库.md) 可选 | friction · oddline · after · habit · alarm · timer · secret · task · sound · mismatch · protect · vacancy · sameword · dispute · invoice · promise · rehearsal · fork |
| [staging](../../movies/projects/AI短剧知识库/00-影视制作V2/03-导演与场面调度.md) | opposed · prop · listen · handover · depth · reveal · together · sharedlook · witness · triangle · returnmark |
| [camera](../../movies/projects/AI短剧知识库/00-影视制作V2/04-摄影与镜头语言.md) | pair · insert · medium · reaction · wide · push · ots · pov · rack · deep · returnwide |
| [benchmark](../../movies/projects/AI短剧知识库/01-平台与题材/2026-12-23-红果精品对照.md) 可选 | family《家里家外》 · vertical《盛夏芬德拉》 · viewpoint《北往》 · order《锦年岁月，恰逢良人》 · service《善良有尺，人心有度》 |

片名、榜单和复核问题保留在本地审核资料中。只换 benchmark 不改变模型提示词。改变动作等模型输入会改变 Flow 生成指纹。已准备的计划按冻结内容复核，改稿请新建运行目录。收片并执行 Flow review 时同步写 `qa/<镜号>/film-review.json`，带所选原片哈希。

## 验证与回退

```powershell
& $py -B -X utf8 -m unittest discover -s tests -p 'test_film_*.py'
& $py -B -X utf8 tests/test_episode_benchmarks.py
& $py -B -X utf8 tests/test_dialogue_direction.py
```

复核新旧项目时，先在未加卡的原文件上跑一次预检。需要回退时从新稿去掉 H3 的 `@film` 行或 Flow 的 `film` 字段，再建一个计划。旧导出与已选素材原样保留。
