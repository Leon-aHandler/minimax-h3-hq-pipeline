# 《还是第一版吧》开场对照试剪

用同一套旧素材比较两种开场。先交代会议有多磨人，还是先让观众发现时间可以调档？灵感来自 B 站[《短剧前3秒怎么设计》](https://www.bilibili.com/opus/1197309231405989925)关于冲突与反常信息的讨论。以下镜序和检验问题由本项目设计。

| 版本 | 前三镜 | 首看时关注 |
| --- | --- | --- |
| [A 会议先行](../../exports/Film-School-V2/A/EP03-A.mp4) | 经理纠结两只蓝杯 → 周一问档位 → 手机报时 | 先看两只近似的杯子，能否理解周一想早点散会？ |
| [B 问题先行](../../exports/Film-School-V2/B/EP03-B.mp4) | 周一问档位 → 手机报时 → 经理纠结蓝杯 | 先听到调档能加快开会，随后能否认出是这场会？ |

两版均为 810×1440、24 fps、720 帧。开场整体长 245 帧，比较的是三镜的信息顺序，不能单独归因于第一秒。第 245 帧（10.208 秒，帧号从 0 起）起共用经理出门、周一掩饰、换纸盒、经理拧大雾量、清洁工擦玻璃五镜。每版均含 7 个 H3 镜头和 1 个 Google Flow 插镜。两版的每镜素材、裁法、时长、字幕与声音设置相同。成片分别响度归一和压缩，编码结果有细微差别。

## 原作与结尾

- 原作取 [H3 30 秒归档版](../../exports/EP03-test01/EP03-30s.mp4)。实测 SHA-256 与 [制作记录](../../exports/EP03-test01/制作记录/EP03-素材与剪辑.json) 相符，记录里的时间线与 `runtime/ep03-test01/final.json` 一致。最后一句是「早该买了」。第 579 帧至片尾原速保留 H3 06 全部 141 帧，擦玻璃、桌上长出城池、阿姨举瓶检查均在画面内。原作标题没有被补成对白。
- 本次可用的 EP03 Flow 素材只有 A 原片。取 `runtime/ep03-flow01/takes/A.mp4` 的 [96,192) 帧，按 [Flow 分镜](../../workflows/google_flow_omni_ep03.json) 和 `runtime/ep03-flow01/timeline.json` 复核报时字幕，入点提前至 4 秒以保留提示音。H3 镜头中没拍到周一拿起手机，这里是说明插镜。H3 05 从第 4 帧起，避开片头多余声片段。试剪采用分镜整体变速，原版曾分段压缩停顿，两者节奏有别。
- [开场及正文抽帧](../../exports/Film-School-V2/AB-story.jpg) · [原作与两版片尾](../../exports/Film-School-V2/AB-ending.jpg) · [同正文对照及哈希](../../exports/Film-School-V2/AB-compare.json)

## 复核记录

| 版本 | 交付及 SenseVoice | Whisper | 整体耗时 | 整卡显存采样峰值 | 响度 / 真峰值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [A 质检](../../exports/Film-School-V2/A/QC/qc_report.md) | 51.64 秒 | 12.29 秒 | 64.05 秒 | 1836 MiB | −16.2 LUFS / −2.7 dBTP |
| [B 质检](../../exports/Film-School-V2/B/QC/qc_report.md) | 52.34 秒 | 12.61 秒 | 65.07 秒 | 1804 MiB | −16.0 LUFS / −2.3 dBTP |

整体耗时仅含相应交付、双引擎听写和监测。CPU 串行实跑，`nvidia-smi` 约每秒采样一次，整卡数值包含其他进程。详见 [A 记录](../../runtime/film-school-ep03/EP03-A-measurement.json) 和 [B 记录](../../runtime/film-school-ep03/EP03-B-measurement.json)。两版全帧解码、交付及 NLE 文件结构校验通过，音画时长差 0，未检出黑帧、停帧或切点断音。每版 10 条字幕无重叠，底部留白 23.68%。

首剪在拿纸盒接调旋钮时测出 23.33 dB 突降。保留吸鼻声后的余量，把 H3 07 从 [22,100) 滑移至 [30,112)，时长仍为 31 帧。两版都采用修正后的剪法。初次失败报告保存在 `runtime/film-school-ep03/attempt01/A/QC/qc_report.json`。

复看 [A 接镜](../../exports/Film-School-V2/A/QC/qa_junctions.jpg) 和 [B 接镜](../../exports/Film-School-V2/B/QC/qa_junctions.jpg) 及抽帧字幕。调整后第 6 切两版均测得 8.2 dB。A 的经理在开场后隔两镜出门，B 从经理坐在桌前直接切至门口，时间跳跃更明显。两版各自的 `QC/` 内有 100% 局部图、音频时间图和 `asr/` 两套盲听写。复听可辨提问和时间比，SenseVoice 将「蓝」写为「篮」或「栏」，Whisper 在 A 把「开几档」写作「开集党」，在 B 把「零」写作「领」。两套听写均保留「早该买了」。未据此改动原字幕。

正文逐帧缩为 180×320 灰度对照，A/B 平均绝对差 0.106/255，24 kHz 单声道波形相关 0.99944。相对原作，重新混音后片尾波形的互相关峰相差约 3 毫秒。画面事件与原作对齐，未宣称逐像素或逐样本相同。

本次验证仅覆盖真实素材重剪、同一项目混用两个引擎、交付与技术复核。未新生成视频，未做观众测试。首看时宜让每位观众只看一版，请其复述谁想让什么事情更快结束、什么动作造成意外、为什么阿姨看瓶子。分开记录看懂与觉得好笑，再决定保留哪种开场。

## 复现

在仓库根目录使用项目 Python，保留本机两组 takes。每次运行使用新目录。下列命令沿用原 CPU 交付脚本和本机 Whisper，关闭 VSR，无 BGM、额外光学处理或自动镜头配色。

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$tag = Get-Date -Format 'yyyyMMdd-HHmmss'
foreach ($v in 'A','B') {
    $out = "exports/Film-School-V2/recheck-$tag/$v"
    & $py -B -X utf8 scripts/post_delivery.py "examples/film-school-ep03/EP03-$v.json" --out-dir $out --name "EP03-$v" --asr
    if ($LASTEXITCODE -ne 0) { throw "Delivery $v failed" }
    & $py -B -X utf8 C:/AI/ASR-CPU/blind-transcribe.py --input "$out/EP03-$v.mp4" --output "$out/QC/asr/pass1-whisper-blind.json"
    if ($LASTEXITCODE -ne 0) { throw "Whisper $v failed" }
}
```
