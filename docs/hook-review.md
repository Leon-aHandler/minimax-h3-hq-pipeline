# 短剧钩子的实片复核

用 [hook_review.py](../scripts/hook_review.py) 把计划与现有视频逐项对照。默认只读，既不启动生成，也不调用云端。建议先静音看动作和信息揭露，再只听声音，最后声画合看。留意对白是否被掩盖、音效是否提前泄露答案、悬念是否兑现。技术核验不能替代观众判断。

## 读入实际成片

在仓库根目录执行。将路径、文件名和镜号换成实际项目的值，尽量保留计划和回执原有的目录关系。

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
& $py -B -X utf8 scripts/hook_review.py --plan runtime/run-A/preflight.json --media exports/shot-A.mp4
& $py -B -X utf8 scripts/hook_review.py --plan runtime/flow/plan.json --shot S01 --media runtime/flow/takes/S01.mp4
& $py -B -X utf8 scripts/hook_review.py --plan exports/film/QC/drama-hooks.json --media exports/film/Film.mp4
```

| 输入 | 身份核验 | 时间与内容 |
| --- | --- | --- |
| H3 预检 | 同一运行目录的工作流图、生成结果或导出记录及生成回执。普通双采只认二采，分阶段产物按该阶段签名核对 | 用原片时间核对每个设计窗口及计划方向 |
| Flow 计划 | 指定镜号、当前选版、活动原片、收片回执及重算的任务指纹 | 用原片时间核对镜头计划，切换版本后以当前所选原片为准 |
| 共享后期 | 按该画幅目录内的 `delivery.json`、剪辑工程和本画幅主片哈希逐项核对 | 用实际执行结果中的成片时间，包含片头和转场。跳过的操作保留原因，不计作生效 |

脚本对视频做本地 SHA-256 校验，通过 ffprobe 统计可解码画面帧数、时长、音视频轨，核对每个生效窗口是否在片内、音轨是否覆盖声音窗口。它不能从有音轨推断出观众一定听到了指定声音。缺少来源回执或旧格式不能关联工作流时，仅把输入的现有视频当作对照。文件不匹配、无法解码、缺少必要音轨或时间超界时会报错，不能入库。

同名文件不能代替回执。Flow 正在重拍、未选择版本或活动原片已变更时，请先完成收片和选版。V2 多画幅交付应使用同一个画幅子目录中的主片和 `QC/drama-hooks.json`，例如 `variants/vertical/Film.mp4` 和 `variants/vertical/QC/drama-hooks.json`。在转场处按实际可见的重叠帧复原镜头边界。声音先行按下一镜切点之前的借用帧复核。

## 记录真实观察

人工评价时，在上述命令末尾附加 `--rating good` 或 `--rating bad`、`--at` 和 `--note`。时间从所给视频的起点计算，单位为秒。备注写实际看到或听到的内容、影响和下一版调整方向。未评价时保留默认的 `pending`。

仅在确认后添加 `--save`。输出中的 `path` 表示已写入的文件，未保存时为 `null`。经验卡保存在 `FILM_KB_HOME/cards`，默认是 `runtime/film-kb/cards`。下次检索时自动识别，重复提交完全相同的记录不会覆盖原件。录像、个人观察、计划及复核详情均留在本机。

| 记录 | 入库状态 |
| --- | --- |
| 无人工评价、无匹配回执、时间点不在任何有效窗口内 | 仅作记录，K0。自动创作不采用 |
| 回执匹配，人工明确认可并指明窗口内的时间与观察 | K2 试拍参考。仍需复核适用条件 |
| 人工指出问题 | `failed`。可在排障模式中检索，自动创作不采用 |

用 `scripts/film_search.py search "钩子复核" --purpose diagnose` 查找问题，或用 `scripts/film_search.py get <卡片编号>` 核对单条记录。复核不会修改原始钩子卡、全局等级、既有计划或媒体。
