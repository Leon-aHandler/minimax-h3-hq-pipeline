# H3 和 Google Flow 共享后期与交付

两条生成路线保持独立。H3 用本地 ComfyUI 生成，Flow 按原流程收片和选版。收片后把选定的视频放进一份剪辑清单，运行 [post_delivery.py](../scripts/post_delivery.py)。它只读取本地文件。默认使用 CPU，不提交 H3 或 Flow 生成任务。

## 在本机试用

从本仓库根目录执行。示例用雨夜车内 H3 二采和本机《余数》S02 验证不同画幅、色标和采样率。第二镜依赖相邻的 `tokenless-flow` 工程，在其他机器上需替换成当地素材。

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
$entry = 'scripts\post_delivery.py'
$cut = 'examples\mixed-delivery.json'
$out = 'exports\film-v1'
& $py -B -X utf8 $entry $cut --out-dir $out --name Film --check
& $py -B -X utf8 $entry $cut --out-dir $out --name Film --test
& $py -B -X utf8 $entry $cut --out-dir $out --name Film --asr
```

- `--check` 校验素材、版本、时间范围、转场、画幅和字幕。不会交付成片。
- `--test` 试跑两路视频滤镜，使用静音占位，跳过超分和正式混音。
- 正式导出使用一个新目录。已有目录会被拒绝，下一版换为 `film-v2`。失败时保留已生成的诊断材料。命令返回 0 且 `delivery.json` 中 `ok` 为真，表示通过所选技术检查。
- `--asr` 增加本机 SenseVoice 对白盲听写，`--baseline <旧版.mp4>` 增加画面对照，`--strict` 将质检警告也视作失败。
- 在 Drama Studio 目录也可执行 `python -B run_drama.py post <完整清单路径> --out-dir <新目录> --name Film`。启动器调用相同的本机 Python 和共享脚本。

## 一条时间线混用两种素材

[可运行的示例](../examples/mixed-delivery.json) 展示了镜头、分场、字幕和后期参数。以下是最简格式，所有素材路径相对清单所在目录，也可写绝对路径。

```json
{
  "fps": 24,
  "aspect_ratio": "16:9",
  "width": 1920,
  "clips": [
    {"id":"A01", "engine":"h3", "src":"h3/final.mp4", "in_frame":12, "out_frame":84},
    {"id":"A02", "engine":"flow", "src":"shoot/takes/S02.mp4", "in":0.25, "out":4.25},
    {"id":"A03", "engine":"h3", "src":"h3/next.mp4", "in_frame":0, "out_frame":48}
  ]
}
```

**时间规则**　交付时间线为 24 fps。区间包含入点，不包含出点。`clips` 中 `in`、`out` 一律用秒，`in_frame`、`out_frame` 用原片帧号，两套单位不能混写。按帧剪辑要求 24 fps 素材，其他帧率用秒。省略 `frames` 时按区间时长换算，显式指定不同的帧数会变速。总长自动减去叠化重合帧，另加片头片尾。镜头内的 `subs` 使用原片秒数，顶层 `subs` 使用剪辑后的秒数。

**画面与声音**　混剪建议逐段标记 `engine`，指定全片 `aspect_ratio` 和 `width`。可用 `fit: "pad"` 保留完整画面，或 `fit: "crop"` 裁切铺满。相同 `scene_id` 参与同场配色。含 H3 画面时默认关闭全片 Veo 去锐化。保留原声并转为 48 kHz 立体声。素材无音轨时明确指定 `mute: true`。原片已混入的对白、环境或配乐会一起进入 A1，单独添加的音效、环境和配乐分别进入 A2、A3、A4。可用 `video_override` 单独替换画面并保留主素材声音。

**版本追溯**　可给每段写入 `sha256` 锁定文件。Flow 的 `takes/<镜号>.mp4` 若有对应收据，会核对活动文件和选中版本，并把非编链接指向具体的 `take-NN.mp4`。修改定版后旧工程仍指向原来选用的文件。`edit_ir.json` 的每个素材段都有 `origin`，包括生成来源、路径、SHA-256、原始帧率和音频采样率。不要删除被引用的原片。

## 直接读取旧清单

| 输入 | 导入方式 |
|---|---|
| [H3 镜头表](../examples/rainy-sequence.json) | 使用 `shots`，每镜从 `file`、`run`、`checkpoint` 中选一个。这里原有的 `in/out` 仍为帧号。 |
| Drama Studio 24 fps 装配清单 | 读取 `timeline` 或带 `shot_id` 和 `source` 的 `clips`，核对源文件哈希、连续性、裁切和帧范围。单独的旧版音频计划需转写为 `post` 音轨配置。锁定项目可继续用原 `assemble_v2` 复现。 |
| 已有 Flow 时间线 | 直接传入 `timeline.json`。旧 `clips[].src` 默认按 Flow 导入。转场、J/L Cut、字幕与 `post` 配置沿用[专业后期参数](google-flow-omni.md)。 |

## 交付内容和复核

| 文件或目录 | 用途 |
|---|---|
| `Film.mp4`、`Film-clean.mp4`、SRT、ASS | 烧录字幕版、无对白字幕版和外挂字幕 |
| `Film-stems/` | 四轨 WAV、总混和国际声轨 M&E |
| `Film.edit_ir.json`、可选 CDL | 剪辑时间线、来源、调色和音频数据 |
| `NLE/`、`nle_validation.json` | FCPXML、OTIO、EDL、剪映草稿、Resolve 包及结构校验 |
| `QC/`、`delivery.json` | 技术报告、接镜图、画面对照、配色与音频图、交付结果和校验值 |

非编文件会引用本机媒体。移机时需同时携带原片、分轨并重新链接。自动验证覆盖文件结构与媒体参数，客户端导入、字幕阅读、对白口型、接镜和观感仍需审片。默认关闭 RTX VSR。显式启用 `post.upscale_vsr` 时沿用原单卡租约，交付目录内保留超分文件。

## 代码维护

`post_sources.py` 负责清单转换和选版，`post_delivery.py` 串联 `post_edit.py`、`post_color.py`、`post_audio.py`、`post_nle.py`、`post_qa.py`。历史的五个 `flow_*` 后期入口转发到上述实现，沿用原有数据格式和 `flow_edit_ir.v1` 标识。只需在共享实现维护后期算法。单独生成、提示词审核、Flow 积分与收片账本、H3 GPU 管理均沿用原入口。

如需开启跨模型画质匹配、人脸校色与构图诊断、离线 ASR 字幕对齐、审片回退、音乐节奏建议、时域稳像/去闪烁、遮罩接入、声音精修、动态包装/封面与多画幅智能构图批处理，请加 `--v2` 或在清单顶层添加 `"v2": {...}`，详见 [共享智能后期 V2 使用说明](shared-post-v2.md)。
