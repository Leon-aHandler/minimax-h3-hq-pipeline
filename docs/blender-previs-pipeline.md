# Blender 3D 白模导演预演接入指南

## 从同一份镜头配置执行三段流程

只有 [`run_previs_shot.py`](../scripts/run_previs_shot.py) 编排三段任务。直接调用 H3 入口会跳过预演。Blender 渲染的是离散机位，Flux2 把白模作为第一张参考图。深度图用于检查空间关系，没有接入 H3。两张锚点也无法约束两帧之间的完整运动轨迹。

下面的例子在仓库根目录执行。首次使用新的输出目录。每一段可单独加 `--dry-run`，下游干跑需上游已实际完成。

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
$shot = @('--spec','examples/gym-pullback.json','--shot','M01','--out-dir','runtime/previs/gym-take01')

# 1. 仅用 CPU。检查 start_whitebox、end_whitebox 和俯视图
& $py -X utf8 scripts/run_previs_shot.py @shot

# 2. 确认机位后调用 Flux2，检查 framing.png 中白模与转绘图是否同景别
& $py -X utf8 scripts/run_previs_shot.py @shot --stage keyframes

# 3. 确认转绘后再生成 H3 两采，保留原生音轨和两采对照
& $py -X utf8 scripts/run_previs_shot.py @shot --stage video
```

复制[场景示例](../examples/gym-pullback.json)时，`flux.refs` 使用相对场景 JSON 的人物卡路径，`flux.start` 和 `flux.end` 描述各自可见的景物。去掉 `end_camera` 和 `end_actors` 即仅生成首帧。配置中 `h3` 提供两采尺寸、帧数、种子、降噪和三段式提示词。白模和关键帧沿用二采尺寸。脚本以 `previs.json` 校验本次配置和参考图的 SHA-256，避免复用其他镜头的输入。重拍请使用新目录。

轴线检查使用整场的 `axis_pair`，覆盖配置里每个机位和角色位置。单人镜头或站位重合时显示未校验。两个已检查时刻之间仍有短暂越轴的可能。

## 复杂动作与多候选

[潮汐观测站](../examples/tidal-arch.json)是单镜头原创示例。[共用资产](../examples/tidal-assets.json)定义日光方向、地面、航标、潮背兽的体形及观测员的服装。三幅预演依次对应 F0、F55、F123。中间帧的抬足动作约在 2.29 秒。按以下顺序分别执行各阶段，检查上一步的结果后再继续。

```powershell
$take = @('--spec','examples/tidal-arch.json','--shot','T01','--out-dir','runtime/previs/tide01')
& $py -X utf8 scripts/run_previs_shot.py @take --dry-run
& $py -X utf8 scripts/run_previs_shot.py @take

# 查看 previs-contact.png、floorplan_overhead.png，再核对六张转绘任务
& $py -X utf8 scripts/run_previs_shot.py @take --stage keyframes --dry-run
& $py -X utf8 scripts/run_previs_shot.py @take --stage keyframes

# 对照 framing.png 后逐个填写选中的种子，下面仅为参数示例
& $py -X utf8 scripts/run_previs_shot.py @take --stage select --pick start=41 mid=42 end=41
& $py -X utf8 scripts/run_previs_shot.py @take --stage video --dry-run
```

- `mid_camera`、`mid_actors` 和 `end_camera`、`end_actors` 各自继承首帧设置。可以改变位置、镜头、朝向、视线和 `pose`。通过 `mid_frame_idx` 指定从 0 起算的正帧号，不能和首尾引导重叠。只有中间状态且没填帧号时，默认取 `frames // 2`。仅写帧号也能在保持机位时改变中间帧的 `flux.mid` 描述。当前每镜最多一张中间引导。
- `asset_library` 相对场景配置定位。`scene` 的默认场景、灯光和深度范围可由场景文件整项替换。长度单位为米，Z 轴向上，角色正面朝本地 +Y。角色用 `asset` 引用库内的 `proxy`。潮背兽支持 `planted`、`stride`、`tucked` 和 `landing` 四种姿态。`tucked` 收起全部足部，腾空高度由 `location` 的 Z 坐标指定。地面接触影由 Cycles 渲染。
- 示例的 `flux.views` 按时刻和角色选择视角说明。将库中某个视角改为 `{"description":"...","image":"refs/arch-front.png","sha256":"实际的64位十六进制摘要"}` 可加入实图。`image` 相对资产库，摘要为可选的事前校验。参考顺序依次为该机位的白模、`flux.refs` 和所选视角图片。多张互相竞争的整景图容易破坏构图，建议使用独立主体图。
- `mask_actors` 指定需要的对象，Cycles 的对象索引输出各时刻可见部分的灰度遮罩，命名为 `T01_mid_mask_grazer.png` 等。`depth_near` 和 `depth_span` 给各机位统一的 Mist 范围，近白远黑。它是归一化雾效通道，不能直接当成米制 Z 值。遮罩和深度只对应静帧预演，真实成片需要重新跟踪。
- `flux.seeds` 使用不重复的候选种子。多候选必须显式选齐每个时刻，选择结果写入 `selection.json` 和 `selected.png`。输入、资产表、预演图、候选图和选择记录会核对 SHA-256。保留 `flux.seed` 单种子用法时可跳过选择。预演和选择阶段只需要 CPU。转绘和视频阶段才会申请 GPU 租约。
- 选片后使用 `--stage video` 一次完成两采，或先 `--stage preview` 查看 `checkpoint/preview.mp4`，再用 `--stage resume` 输出 `checkpoint/final.mp4`。两种方式选其一，分阶段续跑依赖有效检查点。视频命令都会把选中的图与同一组帧号交给下游，查看预演和一采时重点比较抬足方向、阴影和落点。

本次验证覆盖 1440×832 Cycles CPU 三次静帧渲染、两对象各三张遮罩和六个 Flux 任务的干跑。候选挑选、防篡改、视频及断点入口参数由 `tests/test_previs_selection.py` 模拟验证。该示例的 GPU 转绘效果和成片动作尚未实测。

### 排队和中断恢复

`run_previs_shot.py` 将 GPU 调度交给各阶段的执行脚本，避免同一任务反复申请租约。Flux 和单独调用的 Blender `cycles_gpu`、`eevee` 都使用共享租约。显卡繁忙时默认每 30 分钟复查占用、负载、共享锁与相关队列。确认持续空闲后再申请租约。预演默认使用 `cycles_cpu`，不占用队列。

若转绘中断，使用原输出目录重新执行 `--stage keyframes`。每张候选 PNG 的同名 `.png.flux.json` 记录提示词、种子、尺寸、步数、输入图片和结果的 SHA-256。脚本在排队时、拿到租约后和提交每张图前核对完成状态，只生成缺失的候选。旧批次若已完整写入 `previs.json`，仍可用该清单跳过。输出缺少可验证记录、内容改变或与新请求冲突时会保留原文件并报错。Blender 可选 GPU 模式按整次预演校验 `blender-gpu.json`。队列行为用 `tests/test_previs_queue.py` 在 CPU 模拟验证。

### 跨镜复用和追溯

选片后查看 `selection.json`。例如 `source.assets.grazer.asset` 指向资产表中的 `archback`。相同角色在不同镜头内可使用不同角色 ID，通过资产 ID 和摘要关联。以下字段适合跨镜对照。

| 字段 | 含义 |
| --- | --- |
| `source.library` | 整份资产表的文件 SHA-256，包含场景和灯光 |
| `source.assets.grazer.sha256` | 单独对该资产的 JSON 排序、去除格式空白、编码为 UTF-8 后计算的 SHA-256。修改其他角色不会改变它 |
| `source.assets.grazer.views.mid` | 中间帧的 `view` 视角名。若使用实图，另有 `image` 绝对路径和文件 `sha256`，可核查同一路径的图片是否换版 |
| `frames.mid` | 已选候选的 `seed`、`out` 路径与 `sha256` |

`previs.json.selection_sha256` 校验整份选择。旧选择可能只有资产表和参考图的整体摘要。若只用单个种子，也可显式执行 `--stage select` 留下选择记录。资产版本只能说明输入是否一致，仍需对照角色形体、纹理和光向。

本扩展在**不修改 `main` 基线资产与默认 T2VA/I2VA 主线**的前提下，将本地无头 **Blender 4.5.10 LTS** 接入 `minimax-h3-hq-pipeline`，形成三段式电影调度管线：

```text
[Stage 1: CPU 零显存]  blender_previs.py (Blender 4.5 LTS Cycles CPU)
    ├─ 3D 场景与人物比例建模 + 真实焦段/机位高度/景深/冷暖主光
    ├─ 自动 180° 关系轴线越轴检测 (axis_check.json) + 俯视机位蓝图 (floorplan_overhead.png)
    ├─ 输出 1440×832 首帧及可选中、尾帧白模图 (*_whitebox.png)、Mist 深度图 (*_depth.png)、可选可见区域遮罩与可编辑 .blend
    ↓
[Stage 2: GPU ~8s/张]  render_flux2_from_previs.py (ComfyUI 0.46.0 + Flux2-Klein 4B FP8)
    ├─ Ref 1 = Blender 3D 白模图（锁定构图、焦距透视、人物前后景纵深与动作姿态）
    ├─ Ref 2..N = 角色身份设定图（锁定真人面孔与服化道一致性）
    └─ 输出 1440×832 电影级实拍首帧（及可选尾帧）
    ↓
[Stage 3: GPU ~7min]   run_two_pass_fl2va.py (ComfyUI 0.46.0 + MiniMax-H3 FL2VA)
    ├─ Pass 1 (960×544, 8步) → 3D 潜空间放大 → Pass 2 (1440×832, 4步 denoise=0.35)
    ├─ 原生支持 first_frame + last_frame（首尾帧驱动真实推轨/走位调度）及可选 mid_frame 锚点
    └─ 保留 32 kHz 立体声原生中文对白与环境音
```

---

## 一、本机环境配置

1. **Blender 路径**：已通过官方免安装 ZIP + SHA-256 校验部署至 `C:\AI\Blender\4.5.10\blender.exe`（在 `config/paths.local.json` 中配置 `"blender"`，代码统一通过 `scripts/config_loader.py` 解析，无硬编码路径）。
2. **Flux2-Klein 模型挂载**：在 `config/extra-model-paths.yaml`（Git 忽略）中添加 `flux2_klein` 段落指向 `C:\AI\Flux2-Klein\models`。
3. **单卡串行安全**：Stage 1（Blender）默认运行在 `cycles_cpu` 模式，**零 GPU 显存占用**，可在任意时刻并行排镜预演；Stage 2（Flux2）与 Stage 3（MiniMax-H3）均严格经由 `drama_studio.gpu_lease.GpuLease` 串行获取 `gpu.lock`。

---

## 二、标准调用命令

```powershell
# 1. Stage 1：干跑 180° 轴线检查（零耗时，先排越轴雷）
C:\AI\pi-H3\python\python.exe -X utf8 scripts\blender_previs.py `
  --spec <scene.json> --out-dir <previs_out> --dry-run

# 2. Stage 1：无头渲染 3D 白模、深度图、俯视机位图与可编辑 .blend（CPU ~8s/镜）
C:\AI\pi-H3\python\python.exe -X utf8 scripts\blender_previs.py `
  --spec <scene.json> --out-dir <previs_out> --engine cycles_cpu --samples 20

# 3. Stage 2：Flux2-Klein 空间锁帧转绘（先 --dry-run 校验）
C:\AI\pi-H3\python\python.exe -X utf8 scripts\render_flux2_from_previs.py `
  --jobs <flux2_jobs.json> --dry-run
C:\AI\pi-H3\python\python.exe -X utf8 scripts\render_flux2_from_previs.py `
  --jobs <flux2_jobs.json>

# 4. Stage 3：MiniMax-H3 FL2VA 两阶段原生音画生成（首帧 + 尾帧锁运动调度）
C:\AI\pi-H3\python\python.exe -X utf8 scripts\run_two_pass_fl2va.py `
  --first-frame <start_kf.png> --last-frame <end_kf.png> `
  --prompt-file <prompt.txt> --out <out.mp4> --dry-run
```

---

## 三、电影级站位与机位编排要点

- **打破一字排开**：在 `scene.json` 中强制错开角色沿镜头纵深方向（至少 `0.5–0.8 m`），并利用门框、餐车、人物肩部（OTS 过肩）制造前中后三层遮挡。
- **同侧 180° 轴线约束**：配置 `"axis_pair": ["actor_a", "actor_b"]`，所有对话机位在 `axis_check.json` 中必须位于同一侧（`axis_ok: true`），严防正反打视线错位。
- **首尾帧真运镜（FL2VA）**：在镜头配置中同时填写 `camera` 与 `end_camera`（以及 `end_actors` 走位变化），如从 `32mm` 推进至 `42mm` 配合主角前压破门，再将两张 Flux2 关键帧同时送入 `run_two_pass_fl2va.py`。
- **多参考防重影**：尾帧或反打机位避免混入另一焦距的整张场景图，以免两套构图相互竞争。`Ref 1` 用当前机位白模，`Ref 2..N` 用裁切干净的独立人物卡。转绘后仍需检查脸、姿态和构图。
- **GUI 手动微调**：每次预演自动输出 `<scene_id>.blend`，可直接用 `C:\AI\Blender\4.5.10\blender.exe` 打开手动拖拽相机或道具位置，再复渲白模。

---

## 四、首次端到端实测基准（2026-12-09 · `S05` 电影纵深推轨对比）

| 阶段 | 执行入口 | 实测耗时 | 显存峰值 | 核验结果 |
|---|---|---:|---:|---|
| Stage 1：3D 白模与 180° 轴线 | `scripts/blender_previs.py`（Cycles CPU 20 spp） | `24 s`（3 镜 + 深度图 + 俯视图 + `.blend`） | `0 MiB`（纯 CPU） | 3 机位同侧 `axis_ok: true`，左前景门框 + 纵深错位成型 |
| Stage 2：白模转实拍关键帧 | `scripts/render_flux2_from_previs.py`（Flux2-Klein 4B FP8） | `9.7–14.2 s / 张` | `< 9.5 GiB` | 首尾帧与 50mm OTS 100% 锁定白模构图，隔离人物卡零重影 |
| Stage 3：首尾帧原生音画 | `scripts/run_two_pass_fl2va.py`（`960×544 → 1440×832`, 124f） | `473.97 s` | `11,727 / 12,227 MiB` | `technical_ok: true`，双盲 ASR `0` 字符错漏，32mm→42mm 真推轨流畅无串音 |

