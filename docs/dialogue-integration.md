# H3 与 Google Flow 共用对白知识库

[表演与复听手册](dialogue-direction.md) · [八项规则及来源](../knowledge/dialogue.json) · [本地编译脚本](../scripts/dialogue_direction.py)

两个入口读取同一个文件。新写对白先选一套说话方式，需要逐句调整时再加轮次。未启用的镜头按原逻辑处理。知识库只提供导演指令和复核问题，没有录音、角色库、模型权重或外部服务。这里的示例是独立的两句台词练习。

| 表演方式 | 适合的情境 | 最容易过头的地方 |
| --- | --- | --- |
| `natural` 日常交谈 | 对方知道前情，想得到一个回应 | 句句气声、听不清尾字 |
| `pressure` 克制的压力 | 先急着开口，再看对方反应改口 | 从头到尾都很响，句间只有固定停顿 |
| `wry` 用调侃掩饰不安 | 说笑中意识到事情变得严肃 | 从头笑到尾，听不出转折 |

## 在两条工作流里使用

**H3**　把 `@performance natural` 单独放在提示词文件第一行。也可以在同一行以 JSON 对象替换 natural。保留三个原有段落、说话人编号、`<d>[Chinese] …</d>` 标签和参考图编号。编译器移除标记，在第一段末尾加入导演指令。声景和音乐段保持原文。文生、首尾帧、分阶段二采、参考图和控制视频都调用同一处图构建代码。离线预检输出的 `preflight.performance_review` 列出复听重点。可复制[完整 H3 示例](../examples/dialogue-h3.txt)。

**Flow**　在工作流顶层加 `"performance": "natural"`，只作用于明确标记 `"has_dialogue": true` 的镜头。也可以仅在某个镜头指定 `performance`。镜头级设置覆盖全片设置，`false` 可跳过。对白使用成对的中文双引号或英文双引号，每轮一对。把引号留给台词。屏幕文字和导演说明不要加引号。无对白镜头若显式配置表演卡，预检会提示冲突。可复制[完整 Flow 示例](../examples/dialogue-flow.json)。

普通提示词和带 Look Bible 的提示词均在生成镜头指纹之前编译。分镜板显示原有检查项及本次的复听重点。定稿送拍词在 `prompts/<镜号>.txt`，本地复听卡在 `plan.json` 各镜的 `performance_review`。收片后执行原有 `review`，会另存带原片摘要的 `qa/<镜号>/performance-review.json`。换条后重新执行复听。历史计划不会自动补写卡片。

## 逐句指定

以下对象可作为 Flow 镜头的 `performance` 值，也可压成一行放在 H3 的 `@performance` 后。两个示例的对白依次是“今天不行吗？”和“明天再来。”。

```json
{
  "profile": "natural",
  "relationship": "Two colleagues at the end of a shift",
  "action": "The clerk sorts key tags",
  "turns": [
    {"speaker": "visitor on the left", "aim": "ask for another chance", "stress": "今天", "voice": "quiet, tentative"},
    {"speaker": "clerk on the right", "cue": "hearing the request, pause over a tag", "aim": "offer a second chance", "stress": "再", "voice": "gently reassuring"}
  ]
}
```

- `relationship` 指明双方的关系，`action` 写清当前动作。两个字段均可省略。对白和原有提示词中已说明的部分不必重复。
- `turns` 可省略。填写时按发言顺序逐一对应，轮次数要与 H3 对白标签或 Flow 引号对数一致。每轮写明 `speaker`。同一人连说两句，可以保持同一个说话人。
- 每轮可写 `cue` 触发点、`aim` 对听者的意图、`stress` 原句中的重音词、`voice` 发声变化。重音词必须在对应原句内。方向说明请用一行短语，避免加引号和模型标签。
- 编译会拦截格式、轮次数和重音词错误。人工复核说话人身份、演出顺序、重音是否实际落对。需要同时说话或刻意抢话重叠的场景，请保留专门编排的原提示词，跳过本卡。

## 离线检查

在仓库根目录使用本项目的 Python。下列命令只做预检、准备与看板，不提交云端任务，也不启动本地视频生成。

```powershell
python -B -X utf8 scripts/run_two_pass.py --prompt-file examples/dialogue-h3.txt --dry-run
python -B -X utf8 scripts/lint_h3_cinema.py --shots examples/dialogue-h3.txt
python -B -X utf8 scripts/flow_omni.py prepare --workflow examples/dialogue-flow.json --refs . --run runtime/dialogue-knowledge-check
python -B -X utf8 scripts/flow_omni.py lint --run runtime/dialogue-knowledge-check
python -B -X utf8 scripts/flow_omni.py board --run runtime/dialogue-knowledge-check
python -B -X utf8 tests/test_dialogue_direction.py
```

单镜练习未指定整片 Look Bible 或后期时间线配置，Flow 会给出两项提示。正式制作仍使用项目自己的视觉设定、素材和专业后期配置。修改表演卡或导演指令会改变生成输入。要对照不同演法，给 Flow 使用新的运行目录，给 H3 使用独立的候选输出和检查点，保留已有版本。

## 复听记录

每次只换一个条件，先控制同一句的对白、音量和前后语境。记录时可复制下面一行。

| 镜号和版本 | 位置 | 上句收音至下句起音 | 哪个词或动作改变了表演 | 留下什么 | 下一次只改什么 |
| --- | --- | --- | --- | --- | --- |
| 待填 | 分、秒、帧 | 以原声为准 |  |  |  |

接话间隔用下一句实际起音减去上一句实际收音。中间有一口气时单独标记。字幕窗不等于语音区间。没有可靠读数就留空。不同场景不共用固定秒数或音高标准。
