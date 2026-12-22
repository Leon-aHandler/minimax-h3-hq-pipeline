# 本地短镜头制作与复核

选片后把本页的 H3 镜头表直接交给 [共享后期与交付](shared-post.md)。H3 和 Google Flow 原片可以在同一条时间线上交替剪辑。

2026-12-13 · 适用于本项目的 H3、Flux2、Blender 和 ComfyUI。默认保留原有画幅、采样配方、原生联合音轨与 3D 潜空间放大。以下命令在仓库根目录执行。

## 先选哪条路

| 制作环节 | 已落地的改动 | 优先用在 |
|---|---|---|
| 设定和分镜 | 同一份资产表复用体形、尺度、光位与视角图，记录版本和参考图摘要 | 同角色多镜头，主角与巨物同框 |
| 关键图 | 首、中、尾三机位，可选多种子，拼图选片后校验摘要 | 手脚接触、落点、回头和快速形变 |
| 生成 | 保留一次完整双采，另可先存联合音视频潜变量，选中后续跑 | 预期返工较多的复杂动作 |
| 局部后期 | 锚点光流、SAM 3.1、相对深度、线性光遮挡和阴影、雾、发光、小区域修复 | 轮廓漂移、前后遮挡、接触感、孤立穿帮 |
| 连续性 | 同屏对照参考图、入点、中间、出点前、主体局部，列出版本变化和调色建议 | 场景内亮度和颜色跳变、角色或道具变样 |
| 成本 | 对齐生成记录、采用区间、弃片原因、一采盲审和后段耗时 | 决定哪些镜头适合先审再精修 |
| 实验 | Ref2VA 多图与 Fun ControlNet 视频控制，单独使用 H3 Base 配方 | 样片验证后再决定是否推广 |
| 单卡调度 | 二采、分阶段生成、辅助模型、Flux、可选 Blender GPU 和 RTX VSR 都查共享锁、显存、负载和队列 | 保留其他项目的在途任务，防止重交与覆盖 |

建议把预算先用在关键图构图和主体接触，再决定是否重跑。未给全片统一增加步数、额外超分或替换底模。相同的采样设置便于与已验收的雨夜基线比较。新模型的溢出、显存峰值和观感要由相同素材、时长、种子及画幅的对拍验证。

## 无需跑显卡的起点

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
& $py -B -X utf8 scripts/gpu_guard.py
& $py -B -X utf8 scripts/optional_models.py --verify
& $py -B -X utf8 scripts/run_two_pass.py --dry-run
& $py -B -X utf8 scripts/review_sequence.py examples/rainy-sequence.json --out-dir runtime/evidence/rain-01
```

生成到新目录。复核输出为 `contact-01.jpg` 和 `review.json`。运行 `scripts/check_staged_comfy.py` 会在 CPU 验证音视频潜变量往返和 ComfyUI 节点连接，不会推理 H3。单测使用 `& $py -B -X utf8 -m unittest discover -s tests`。

## 把动作时刻传到两次采样

详见[预演和选片](blender-previs-pipeline.md)与[检查点操作](h3-checkpoint.md)。示例的潮背兽、观测员为原创代理，场景只附视角文字和白模。定稿角色图需在[资产表](../examples/tidal-assets.json)填写各视角的 image，核对比例和光向。

```powershell
$take = @('--spec','examples/tidal-arch.json','--shot','T01','--out-dir','runtime/previs/tide01')
& $py -B -X utf8 scripts/run_previs_shot.py @take --stage previs
& $py -B -X utf8 scripts/run_previs_shot.py @take --stage keyframes --dry-run
```

第一行渲染指令默认用 CPU 生成 F0、F55、F123 的白模、相对深度和两个角色的可见遮罩。第二行只检查六个候选任务。实际运行关键帧时去掉 `--dry-run`，查看 `framing.png`。按每个时刻选中的种子执行 `--stage select --pick start=41 mid=42 end=41`，此处数字仅示范格式。随后使用同一组参数选择以下路线之一。

- 稳定镜头用 `--stage video` 连续完成两采。
- 易返工镜头用 `--stage preview`。检查 `checkpoint/preview.mp4` 的构图、动作、口型和对白，满意后用 `--stage resume` 输出 `checkpoint/final.mp4`。弃片无需继续提交。单独的历史 MP4 没有音视频潜变量，无法从它续跑二采。

可选的[多参考与视频控制](h3-variants.md)分别约束外观和连续轨迹。需要与默认路线分目录对拍。三张静态白模无法替代逐帧控制片。不要用自动分数替代人工验收。

## 分割、相对深度和局部处理

本机可选权重放在 `runtime/optional-models`，不会写入全局模型库。通过 [optional_models.py](../scripts/optional_models.py) 固定仓库版本、字节数和 SHA-256。迁移机器时用 `--fetch depth sam control reference` 选取需要的项。检查命令不自动下载。四项共 25,149,816,804 字节，分别来自 [Comfy-Org DA3](https://huggingface.co/Comfy-Org/Depth-Anything-3)、[SAM 3.1](https://huggingface.co/Comfy-Org/sam3.1) 和 [MiniMax H3](https://huggingface.co/Comfy-Org/MiniMax-H3)。模型使用范围以各自说明为准。

```powershell
$plate = 'runtime/previs/tide01/checkpoint/final.mp4'
& $py -B -X utf8 scripts/run_auxiliary.py depth --input $plate --out-dir runtime/previs/tide01/depth
& $py -B -X utf8 scripts/run_auxiliary.py sam --input $plate --mask runtime/previs/tide01/first-mask.png --out-dir runtime/previs/tide01/sam
```

两条命令默认经单卡调度，追加 `--cpu` 可离线分析短片，追加 `--dry-run` 只查输入。SAM 要求与成片首帧同尺寸的单张 PNG，白色前景、黑色背景，读取红通道。输出为从零开始的 `masks/%06d.png`，核对 `result.json` 中的空帧。DA3 当前用逐帧单目相对深度，近白远黑，检查是否需要反相。不能当作绝对距离，强闪光和快速转场可能出现深度跳变。两个节点会一次读入整段视频，32 GB 主机优先逐镜头处理，避免与重推理争用内存。

追踪轮廓简单时先用 [mask_track.py](../scripts/mask_track.py) 加几张手工锚点。出现遮挡或轮廓大变再试 SAM。合成示例详见[分层处理](layer-compositing.md)。各层按顺序在线性光内计算。小范围修复默认限制 2.5%，上限 5%，需目检边缘和时序。同步保留成片原 AAC，校验包、时间戳、解码 PCM、分辨率和全帧解码。可选 VSR 使用 `scripts/run_rtx_vsr.py --source ... --output ... --frames N`，保持 24 fps 和单轨立体声 AAC，默认 124 帧，输出与 runtime 放在同一卷。

## 用一份剪辑清单对齐画面和成本

从[可直接运行的清单](../examples/rainy-sequence.json)开始。所有媒体路径相对于清单。下面为字段示意，路径和入出点改为实际镜头的值。

```json
{
  "shots": [
    {
      "id": "T01",
      "scene": "beach-day",
      "checkpoint": "tide01/checkpoint",
      "selection": "tide01/selection.json",
      "in": 8,
      "out": 108,
      "subject_roi": [0.3, 0.12, 0.7, 0.8],
      "color_roi": [0.04, 0.2, 0.25, 0.5],
      "rejected": [{"run": "../fl2va/run-old", "reason": "前足没有着地"}]
    },
    {
      "id": "T02",
      "scene": "beach-day",
      "run": "../fl2va/run-final",
      "reference": "tide02/approved.png",
      "color_roi": [0.73, 0.2, 0.95, 0.5]
    }
  ]
}
```

- 每次采用或放弃的素材指定一种来源。连续双采填 `run`，按 history 找原始产物。分阶段用 `checkpoint`，分别校验两段输出。外部素材用 `file`，可补 `elapsed_s`。采用段的 `in` 含该帧，`out` 不含该帧，省略取整段。每份运行只计一次。仅列明的弃片才参与统计。
- `selection` 可关联资产、候选、种子和摘要，镜号必须一致。旧素材可填 `assets` 对象，用固定角色 ID 映射版本字符串。缺少参考图时尝试读取经摘要核对的已暂存首帧。区域均按左、上、右、下的 0 到 1 比例指定。主体局部只供目检。
- 同名非空 `scene` 内以第一条亮度样本可用的镜头为参照。建议选相同材质或中性背景作为 `color_roi`。工具采入点、中间、末帧，比较线性 RGB 分位数，提示亮度与色偏，提供 `match-*.json`。增益限制在 0.82–1.22，偏移限制在 ±0.015。不同景别、曝光意图可能产生误报，先看拼图，再按需用 `composite_layers.py` 对原片试用该层。不会自动改片。
- `elapsed_per_used_second` 是采用与弃片的合计运行秒数除以采用区间总秒数。任一耗时缺失时该值留空。未记录的预演、选片、人工和排队时间另计。不要将整卡采样峰值解读成模型独占显存。
- 先审后采是否划算，用[两轮盲审](review-previews.md)估计错杀率与确认弃片可省的后段时间。保留镜头还需扣除检查点读写、重新加载和重建引导的额外开销。

## 调度与验收边界

当前调度读取配置中的共享锁、相关 ComfyUI 队列、整卡占用及负载，默认显存不超过 3584 MiB、负载不超过 15%，连续 6 秒空闲后才申请租约。忙碌或竞争失败后每 1800 秒复查。不会清理他人的锁。已配置共享目录不可用时停止，独立机器没有共享调度器时才把 `drama_studio_root` 明确设为空字符串。固定输出会核对请求和成片摘要，不能证明来源或仅剩部分文件时拒绝覆盖。重拍使用新目录。文生候选默认每次生成独立目录，`--publish` 才固定目标。

新路线正式实跑后按[分阶段验收](h3-checkpoint.md)保留实际耗时、整卡峰值、全解码、双盲听写和原像素细节裁切。按镜头重选裁切框。辅助分支输出的自动技术报告不含人工判断。未经同种子 GPU 实测，不将预演、节点检查或 CPU 测试当作画质提升或实测提速。
