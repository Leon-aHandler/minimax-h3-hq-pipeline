# 用已生成的双采镜头核算提前审片的收益

`scripts/review_previews.py` 仅在 CPU 上抽帧、读日志和统计人工判断，不启动 ComfyUI。输入是一组已完成、同时保留一采和二采的 `runtime/fl2va/run-*` 目录。每次生成单独计数，同镜重拍也算一次。若希望按最终使用的镜头统计，先选定每镜的那次生成。

## 第一轮只看一采

以下示例按区间和画幅选取历史记录。也可以将 `$runs` 直接换成一组完整的运行目录路径。选择范围时请避免根据二采质量或历史取舍来挑样本。

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
$out = 'runtime/evidence/preview-blind-take01'
$runs = @(Get-ChildItem -Directory 'runtime/fl2va' -Filter 'run-20261212-*' |
    Where-Object {
        $_.Name -ge 'run-20261212-182917-075184-630c9ca7' -and
        $_.Name -le 'run-20261212-222522-149672-7cf28c4b'
    } | ForEach-Object {
        $config = Get-Content -LiteralPath (Join-Path $_.FullName 'configuration.json') -Raw -Encoding UTF8 |
            ConvertFrom-Json
        if ($config.width -eq 1440 -and $config.height -eq 832 -and $config.keep_pass1_mp4) {
            $_.FullName
        }
    })
& $py -B -X utf8 scripts/review_previews.py prepare --out-dir $out @runs
```

用新的输出目录，避免覆盖既有评分。程序仅从 `history.json` 获取节点 14 和 28 在原始 `raw` 目录中的 MP4，检查双路帧数与 24 fps 信息，记录文件哈希。此时只解码一采。盲审人员只需打开 `blind/index.html`，不查看含映射和路径的 `private` 目录。每组图片从片头到片尾均匀选择至多 12 帧，标注匿名编号、帧号和时间，不显示文件名、镜头编号、耗时或历史判断。

编辑 `blind/ratings.csv` 的 `preview_keep` 和 `reason`。保留表头和所有编号，保存为 UTF-8 CSV。建议按以下标准判断。

| 取值 | 一采问题 | 二采问题 |
|---|---|---|
| `1` | 值得继续精修 | 成片可用 |
| `0` | 已有明显结构问题，需要重拍 | 成片不可用 |
| `?` 或空值 | 无法判断 | 无法判断 |

理由可以写具体帧号和现象，例如“F22 手离开道具”。抽帧可能漏掉跳切、短暂穿模和对白问题。单靠联系表无法判断的项目保留未知，不能将一采本身分辨率较低直接判成不可用。程序不会自动打分。

## 解盲和比较

**先保存第一轮评分再运行解盲。** 解盲会冻结当时的首轮评分，包括空值。此后修改首轮 CSV 不会回写冻结结果。二采使用独立随机编号，评分表也不会预填一采判断。需要重新进行独立盲审时，另建批次并尽量更换审片人。

```powershell
& $py -B -X utf8 scripts/review_previews.py reveal --out-dir $out
```

查看 `revealed/index.html` 并填写 `revealed/ratings.csv` 中的 `final_keep` 和 `reason`，然后执行统计。

```powershell
& $py -B -X utf8 scripts/review_previews.py score --out-dir $out
```

汇总见 `report.json`，逐条判断和对应原片见 `private/paired.json`。补充二采评分后可重新执行 `score`。准备阶段另有 `private/timing.json`，此时尚无人工标签。

## 统计口径

- `elapsed_s` 是各次历史 `result.json` 中实测耗时之和。原图生脚本从检查端口和租约前计时，到复制 MP4 为止，不含后期剪辑和等待空闲的轮询。
- 每次的后段秒数使用 `events.jsonl` 同一任务的单调时钟，从节点 14 报告 `executed` 到 `execution_success`。节点 25 的 `executing` 必须在这两者之间。缺事件、重复事件、顺序异常或后段大于整次耗时的条目均无有效后段计时。`timing_coverage` 是有效条数占比。
- `all_timed_tail_s` 是所有有效后段耗时之和。`tail_share_on_timed_runs` 用这些条目的总运行耗时作分母。它说明一采可看后还有多少工作量，并不代表可以全部省掉。
- `preview_unknown_share`、`final_unknown_share` 表示每轮未知比例。`paired_coverage` 表示两轮都有判断的比例。`paired_and_timed_coverage` 进一步要求有有效计时。分母都是全批次数。没有有效分母时相应比例为 `null`。
- **错杀率** `false_rejection_rate` 是一采淘汰、二采可用的次数除以二采可用次数。另列 `false_share_of_rejects`，同样的错杀次数除以一采淘汰次数。两个指标都只统计两轮判断齐全的样本。
- `preview_rejected_tail_s` 是所有一采判淘汰且有计时的后段秒数，可能包含错杀与二采未知。**经两轮确认的节时上限** `confirmed_upper_s` 只累加两轮均淘汰且有计时的后段秒数。其 `confirmed_upper_share_on_paired_timed` 用判断齐全且有计时的样本总耗时作分母。`confirmed_upper_share_of_batch` 则用全批次总耗时作分母。未评条目不作推断。
- 历史两采流程没有测到新增的人工审片、检查点读写、二次启动和重拍开销。要估算净收益，还需从这个上限里扣除这些实际成本。验证新拍摄可参照[分阶段检查点指南](h3-checkpoint.md)。
