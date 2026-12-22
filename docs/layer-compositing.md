# CPU 遮罩跟踪与分层合成

在已选定的成片上添加局部光效、阴影或水雾。全程使用 CPU。已有逐帧遮罩时，直接进入合成步骤。需要逐帧追踪时，使用原始分辨率的关键遮罩或多边形做手工锚点。

## 让暖雾留在潮背兽轮廓后面

以下示例接续[潮汐观测站](blender-previs-pipeline.md)的 T01 镜头。假定已有 124 帧成片。分阶段生成时，将 `$plate` 改为 `"$shot/checkpoint/final.mp4"`。从仓库根目录执行。

1. 对照成片的 F0、F55、F123 检查 Blender 的三张对象遮罩。转绘后轮廓可能发生变化。将调整过的 PNG 另存，并把文件名填到复制后的 `layers-tidal-track.json`。预演图可帮助定位，不能保证对齐生成画面。
2. 运行跟踪，查看 `grazer-masks/track-preview.jpg` 中的绿色覆盖区及 `track.json` 中的 `review_frames`。需要时在滑动、遮挡或形变处追加手工锚点，输出到新目录并更新图层文件。
3. 运行合成。第一层在 F45 至 F111 轻微提亮轮廓附近的背景，第二层恢复前景主体。检查边缘闪烁、雾层与脚底接触处。

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
$shot = 'runtime/previs/tide01'
$plate = "$shot/T01.mp4"
Copy-Item -LiteralPath examples/layers-tidal-track.json,examples/layers-tidal.json -Destination $shot
& $py -B -X utf8 scripts/mask_track.py --input $plate --anchors "$shot/layers-tidal-track.json" --output-dir "$shot/grazer-masks"
& $py -B -X utf8 scripts/composite_layers.py --input $plate --layers "$shot/layers-tidal.json" --output "$shot/T01-fog.mp4"
```

只在初次使用时复制模板。已有外部分割结果时，可直接将遮罩路径填到[图层示例](../examples/layers-tidal.json)中。脚本的文件路径均相对于各自 JSON 所在目录，命令行路径相对于当前工作目录。

## 在任意帧手工纠偏

跟踪器读取[锚点文件](../examples/layers-tidal-track.json)。下例在 F10 用多边形框定主体，在 F37 换用手工修正的灰度遮罩。

```json
{
  "anchors": [
    {"frame": 10, "polygon": [[420,320], [600,305], [565,460], [425,480]]},
    {"frame": 37, "mask": "corrected-37.png"}
  ]
}
```

帧号从 0 起。多边形使用原视频像素坐标，左上角为原点。多块区域或孔洞请直接提供灰度 PNG。默认白色代表前景、黑色代表背景，灰色代表部分覆盖。指定 `"mask_channel": "alpha"` 时读取透明度。

首个锚点之前反向传播，其后按时间正向传播。每个纠偏帧都会精确替换当帧遮罩，并影响后续帧。若在 F37 前已经出现漂移，应再向前加入一个锚点。快速形变、切镜、出画、反光和遮挡容易造成漂移。面积变化超过 25%、相邻帧亮度变化较大或遮罩消失时会给出复查提示，其他帧也需抽查。

光流在最长边 720 像素的亮度图上计算，再按原尺寸重映射遮罩。可用 `--max-edge 1080` 提高运算分辨率。输出为原尺寸、零起点、六位编号的 8 位灰度 PNG。需要 NumPy、Pillow、FFmpeg、ffprobe 及 CPU OpenCV。OpenCV 可通过 `config/paths.local.json` 的 `opencv_deps` 或跟踪器的 `--opencv-deps` 指向包含 `cv2` 的目录。只有光流跟踪和局部修复需要 OpenCV。

## 图层顺序与时刻

图层文件只有一个 `layers` 数组，按数组顺序从底到顶处理。遮罩和素材须与底片同宽高，视频帧率也须相同。所有色彩运算先在线性光中进行，再按底片传递函数编码。

| type | 用途 | 输入 |
| --- | --- | --- |
| `overlay` | 按透明度覆盖。缺省类型 | `source` 素材，或 `mask` 与颜色 |
| `shadow` | 乘色变暗，默认黑色 | `mask`，适合脚底或地面接触区域 |
| `glow` | 滤色提亮，默认浅蓝 | `mask`，用羽化控制扩散半径 |
| `mist` | 滤色叠加水雾，黑底无效，默认白色 | 可用黑底水雾视频、带透明度的序列或 `mask` |
| `holdout` | 用原始底片恢复遮挡区，覆盖此前的合成 | `mask` |
| `match` | 整体调整色调或亮度 | RGB 三通道 `gain` 与 `lift`，无需素材和遮罩 |
| `inpaint` | 局部填补连续帧中的小瑕疵 | 紧贴瑕疵的 `mask`，需 CPU OpenCV |

- `source` 支持静图、图像序列及视频。使用直通透明度（straight alpha）。同时提供 `mask` 时，素材透明度乘遮罩。素材音轨不会混入。
- `mask` 支持静图、视频、`masks/%06d.png`、`matte_####.tif`、仅含一组连续编号图片的目录。目录按文件名末尾数字排序，从最小编号开始，重号或区间缺帧会报错。显式模板从 0 开始，编号从 1 开始时指定 `mask_offset: 1`。16 位单通道 PNG 按 0–65535 归一至 8 位。静图与序列可用 PNG、TIFF、BMP、JPEG、WebP。
- `start_frame` 含起始帧，`end_frame` 不含结束帧。默认覆盖全片。素材从图层起点的第 0 帧开始读。需要对齐全片时，将 `source_offset` 或 `mask_offset` 设为 `start_frame`。静图重复使用。
- `mask_channel` 默认 `luma`，可改为 `alpha`。用 `invert_mask: true` 反转遮罩。使用 `feather_px` 指定高斯羽化半径。若素材透明边缘含黑色填充，宜在素材制作时先扩边再羽化。
- `color` 采用 sRGB 的 `#RRGGBB`。素材附带颜色时，色值与素材相乘。静图按 sRGB 读取，视频沿用各自的色彩传递标签。底片未标注时按 BT.709，普通 YUV 默认限幅。
- `opacity` 取 0 到 1，`offset` 为整数像素 `[向右, 向下]`。支持以底片绝对帧号递增排列的 `keyframes`，逐帧线性插值透明度和偏移。每个关键帧省略的字段继承该层默认值。最后一个关键帧之后保持该值。
- `{"type":"match","gain":[1.02,1,0.99],"lift":[0,0,0]}` 在线性光空间依次计算 `画面 × gain + lift`，裁至 0–1 后按 `opacity` 混合。每通道增益允许 0.5–2，默认 1。每通道升降允许 −0.25–0.25，默认 0。支持帧区间和透明度关键帧，不支持位移。整镜匹配一般放在最后一层，避免后续 `holdout` 还原未校色画面。先检查高光和肤色再决定是否采纳自动匹配建议。

## 只修复小范围画面瑕疵

例如湿沙上 F30 至 F48 出现一小片闪烁的错误纹理。先用跟踪器制作仅覆盖瑕疵的全长灰度序列，检查遮罩边缘，存入 `defect-masks`。用下列配置作为 `--layers` 输入。遮罩应避开眼睛、手指、物体交界和水花轮廓。

```json
{
  "layers": [{
    "type": "inpaint", "mask": "defect-masks/%06d.png",
    "start_frame": 30, "end_frame": 49, "mask_offset": 30,
    "radius_px": 3, "feather_px": 1, "max_area_ratio": 0.025, "temporal": 0.25
  }]
}
```

- 每帧只在瑕疵周围裁出局部区域，用 CPU OpenCV Telea 从相邻有效像素向内填补。灰度 128 及以上为核心。羽化宽度允许 0–6 整数像素，向外扩展，保证核心完全覆盖。半径为 1–12 整数像素。可在没有瑕疵时使用全黑遮罩。
- 含羽化的实际覆盖率每层每帧默认最多 2.5%，可上调至 5%。包围盒不得超过全幅的 25%，离图边须至少留出半径加 1 个像素。触及这些限制时停止并放弃候选输出。遇到较大错位或复杂遮挡，换用已对齐的干净底板或重做该镜头。
- `temporal` 在 0–0.5 之间，0 关闭临近帧混合。若上一帧与当前帧修复区重叠，会用局部光流回投前一帧，再根据 RGB 差异减弱混合。帧间变化过大、遮罩消失或无可靠重叠时跳过这一混合。快速形变和镜面反射仍可能出现拖影。
- 复核报告中的 `repairs`，逐帧查看 `area_ratio`、边界两侧 RGB 平均差 `edge_before` / `edge_after` 和光流回投残差 `flow_residual`。后者为空表示没有可比样本。边界差大于 32 或残差大于 24 时记录到 `review_frames`。这些阈值只用于找时间点，应逐帧检查修复段前后衔接，并以正常速度回放。

此入口不调用 LaMa 或 ProPainter。现有目录的模型文件不足以验证可运行性与时序质量。ProPainter 本地 LICENSE 另列非商业用途条款。项目未加载这些权重，也未将它们接入正式处理。

## 验证与限制

底片须为从 PTS 0 开始、逐行、方形像素、固定帧率、偶数宽高的 SDR 8 位 YUV 4:2:0 视频，可无声或含一条 AAC。支持 BT.709 色域和矩阵，BT.709 或 sRGB 传递函数，TV 或 PC 范围。请先对旋转、变帧率、HDR 或多音轨片源准备合适的中间片。

输出为 H.264 MP4，默认 `--crf 15`。画面需重编码。合成前后检查帧数、逐帧 PTS、时长、像素尺寸、帧率、色彩标签和全片解码。有 AAC 时复用 [qa_preserved_audio.py](../scripts/qa_preserved_audio.py)，比对每个音频包的哈希、时间、延迟及解码后 PCM 摘要。报告默认与视频同名并以 `.layers.json` 结尾，可用 `--report` 指定其他新文件。合成在临时目录验证通过后，使用硬链接发布文件，需在支持硬链接的文件系统上输出。程序拒绝覆盖已有视频、报告或跟踪目录。

可用独立小素材运行以下验证。

```powershell
& $py -B -X utf8 -m unittest discover -s tests -p test_composite_layers.py -v
```
