# 软件层画面写实质感提升与反“泥塑脸”规范（Photorealism Software Stack）

本规范面向本机 **`RTX 5070 12GB + 32GB RAM`** 纯本地离网管线，经 2026-12-09 100% 原生像素法医对照（Golden 2026-12-06 纯 T2VA vs Flux2-Klein 4B I2VA）与真卡实拍验证，从**反泥塑首帧、预去砂纸、Blender 接触影、H3 分景别采样、12-bit 光学显影、声学近场物理**六个软件层面系统消除“HDR 泥塑脸 / 塑料高光 / 数码死锐”。

---

## 1. 反“泥塑脸”首帧与预去砂纸铁律（2026-12-09 实测钉死）

### 为什么多镜 I2VA 容易出“泥塑脸”，而 Golden 12-06 完全没有？
100% 原生像素频段对比证实：
- 当 Flux2-Klein 4B 首帧提示词写了 **`film grain / ultra-crisp / deep weathered wrinkles / pores / raindrops streaming down cheeks`** 时，4B 模型会在人脸叠出 `4.5×` 砂纸高频噪点（`high_freq = 0.0416` vs Golden 12-06 `0.0093`）；
- 该静态高频噪点进入 **H3 Video VAE** 后被 8× 空间压缩吞掉，能量向下塌缩为 3–12px 的中频凹凸浮雕（`mid_freq_clay` 从 `0.047` 反升至 `0.057–0.069`），肉眼即呈现“泥塑蜡像脸”；
- 仅靠后期滤波抢救已拍坏的泥塑首帧收益有限（`0.047 → 0.045`），**必须在首帧生成源头用 Golden 12-06 柔光平实语体根治**。

### 首帧 4 条硬规范
1. **进 H3 VAE 前严禁出现诱发词**：禁止在 Flux2 首帧及 H3 提示词写 `film grain / ultra-crisp / photorealistic / deep weathered wrinkles / deep pores / raindrops streaming down cheeks`。**35mm 胶片颗粒只允许在 H3 出片后由 `film_display_prep.py` 叠加**。
2. **Golden 12-06 柔光低黑位语体**：用平实客观句式（如 `65 mm portrait lens, shallow depth of field, soft cool rainy skylight and gentle warm tungsten light tracing one side of the face against deep natural dark shadows, eyes, lips, fine skin texture in clear natural focus`），目标面部均亮 `0.22–0.33`、暗部黑位 `p05 <= 0.03`；雨滴放在前景玻璃、雨棚边缘或发梢，不贴满脸颊。
3. **送入 H3 前执行轻度保边去砂纸（`--clean-keyframe`）**：对 Flux2-Klein 4B 输出的洁净首帧再过一遍轻量双边滤波（`sigmaS=2.4, sigmaR=0.065`），抹平残余 4B 高频噪点同时锁死眉眼与唇线轮廓。
4. **独立空镜/情绪主镜优先纯 T2VA**；需要锁人脸与构图的多镜短剧再走 `洁净 Flux2 首帧 → --clean-keyframe → H3 I2VA/FL2VA`。

---

## 2. Blender 3D 预演：把“接触影与物理主光”带进白模
- 在 `scripts/blender_previs.py` 出白模时，不仅锁空间站位与 180° 轴线，应同步设置真实主光方位、硬/软阴影与门窗遮挡（Gobo），让接触影（脚踩水洼、手握铁杆、碗底压桌面）直接落到白模明暗中供下游继承。

---

## 3. MiniMax H3 分景别写实采样规范（见 `scripts/realism_presets.py`）
- **分景别 Pass 2 `denoise`**（告别全片固定 `0.35`）：

| 景别 | 推荐 Pass 2 `denoise` | 目的 |
| :--- | :--- | :--- |
| `ECU`（大特写） | `0.24` | 保护首帧细腻眼睑与自然肤质，防二采泥塑化 |
| `CU`（近景特写） | `0.26–0.28` | 兼顾口型牙齿锐度与柔和皮肤次表面过渡（Turbo8 亦生效） |
| `MCU`（中近景） | `0.30` | 平衡人物肤质与衣料织纹 |
| `MS`（中景） | `0.34` | 兼顾肢体动作清晰度与中景布料褶皱 |
| `WS`（全景） | `0.38` | 充分重构雨丝、水面镜面反射与远景树叶纹理 |

- **常规镜 vs 英雄特写镜**：
  - 配合反泥塑洁净首帧，常规特写跑 **`Turbo 8+4 步 + denoise=0.28`**（73 帧仅需 **~3.6 分钟**）即可根治泥塑脸并保持 `100%` 盲听写精准；
  - 对极致细节要求的大特写主镜可进一步切 **`--recipe base`（Base 20+8 步，无 Turbo LoRA，`denoise=0.26`）**。
- **180° 快门动态模糊**：运动/暴雨镜头写明 `24 fps, 180-degree shutter (1/48s) natural motion blur on rain streaks and fast movement`。

---

## 4. 12-bit 电影级光学物理显影引擎（`scripts/film_display_prep.py`，纯 CPU）
在 `gbrp12le` 12-bit 平面 RGB 工作空间（每通道 4096 级精度，零 8-bit 断层，同时规避 FFmpeg `gbrp16le` 下 `blend=screen` 的 32 位有符号整数溢出缺陷）串联 5 道物理光学工序（实测 5 秒 `1440×832` 镜头约 `4.5s`）：
1. **Black Pro-Mist 1/8 柔光扩散**：二次平滑抽取高亮（`> 0.65`）高斯柔化后 `screen` 叠回，化开 AI 脸部硬塑料高光；
2. **真实暖红橙空间 Halation**：抽取极高亮边缘（`> 0.76`）按 `R=1.0, G=0.22, B=0.0` 散射后 `addition` 叠回，还原 35mm 胶片片基反射红晕；
3. **数学生成 33×33×33 印刷胶片 3D LUT（`config/luts/*.cube`，四面体插值）**：减色法高饱和密度压暗（抑制荧光黄雨衣）、柔肩高光滚降、冷暗部密度与肤色轴线保护；
4. **径向遮罩外围球面镜头柔化 + 1px 微横向色差**：仅作用于外围角落，中心眉眼保持锐利；
5. **亮度通道有机 35mm 细颗粒（`luma-only`）+ 克制光学暗角**：打破帧间平滑涂抹感且不污染色度。

---

## 5. 2026-12-09 RTX 5070 12GB 实测基准对照（`S08` 1440×832 同角色锁脸）

| 组别 | 耗时 | 峰值显存 | 眉眼高频噪点 | 眉眼中频泥塑 | 暗部黑位 `p05` | 盲听写 ASR / 解码 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 旧基线（含颗粒/水珠首帧 → Turbo8 `d=0.35`） | — | — | `0.0320` | `0.0572` | `0.1430` | 口型后段偏糊 |
| 英雄实测 A（旧首帧 → Base 20+8 `d=0.26`） | `391.8 s` | `11,652 MiB` | `0.0322` | `0.0567` | `0.1381` | 12/12 字命中，口型/牙齿极大提升但首帧折痕仍在 |
| **反泥塑主线（洁净柔光首帧 + `--clean-keyframe` → Turbo8 `d=0.28` + 12-bit 光学）** | **`7.9s + 217.3s + 3.5s`** | **`11,442 MiB`** | **`0.0197` (-38%)** | **`0.0462`** | **`0.0142` / `0.0180`** | **100% 盲听写命中 + 全帧解码通过 + 零泥塑感** |
| 标杆参考：Golden 12-06 纯 T2VA | `394.4 s` | `11,438 MiB` | `0.0087` | `0.0344` | `0.0020` | 100% 通过 |

---

## 6. 快速命令

```powershell
# 1. 查看指定景别与档位的软件写实参数与反泥塑指南
C:\AI\pi-H3\python\python.exe scripts\realism_presets.py --scale CU --tier standard_dialogue

# 2. 对 Flux2 洁净首帧执行进 H3 前的轻度保边去砂纸预处理
C:\AI\pi-H3\python\python.exe scripts\film_display_prep.py --clean-keyframe `
  --input <keyframe_raw.png> --output <keyframe_clean.png>

# 3. 对 H3 二采成片应用 12-bit 电影级光学物理显影（后置加颗粒/Halation/Pro-Mist/2383 LUT）
C:\AI\pi-H3\python\python.exe scripts\film_display_prep.py `
  --input <pass2.mp4> --output <pass2_optical.mp4> `
  --preset kodak2383_restrained --letterbox-bar-px 27
```
