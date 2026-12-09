# Blender 3D 白模导演预演接入指南（`feat/blender-previs`）

本扩展在**不修改 `main` 基线资产与默认 T2VA/I2VA 主线**的前提下，将本地无头 **Blender 4.5.10 LTS** 接入 `minimax-h3-hq-pipeline`，形成三段式电影调度管线：

```text
[Stage 1: CPU 零显存]  blender_previs.py (Blender 4.5 LTS Cycles CPU)
    ├─ 3D 场景与人物比例建模 + 真实焦段/机位高度/景深/冷暖主光
    ├─ 自动 180° 关系轴线越轴检测 (axis_check.json) + 俯视机位蓝图 (floorplan_overhead.png)
    ├─ 输出 1440×832 首帧/尾帧 3D 白模图 (*_whitebox.png)、Z 深度图 (*_depth.png) 与可编辑 .blend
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
- **多参考防重影铁律（实测排雷）**：生成尾帧或反打机位时，**切勿把另一焦距的整张实拍场景图作为 `ReferenceLatent` 与新白模混传**（Flux2 会同时套用两套机位导致人物重影）。正确做法是：**`Ref 1` 仅传当前机位 3D 白模独占构图控制权，`Ref 2..N` 仅传裁切干净的独立人物设定卡（如从首帧中裁出配角胸像）**，可兼得 100% 空间还原与跨帧人脸一致。
- **GUI 手动微调**：每次预演自动输出 `<scene_id>.blend`，可直接用 `C:\AI\Blender\4.5.10\blender.exe` 打开手动拖拽相机或道具位置，再复渲白模。

---

## 四、首次端到端实测基准（2026-12-09 · `S05` 电影纵深推轨对比）

| 阶段 | 执行入口 | 实测耗时 | 显存峰值 | 核验结果 |
|---|---|---:|---:|---|
| Stage 1：3D 白模与 180° 轴线 | `scripts/blender_previs.py`（Cycles CPU 20 spp） | `24 s`（3 镜 + 深度图 + 俯视图 + `.blend`） | `0 MiB`（纯 CPU） | 3 机位同侧 `axis_ok: true`，左前景门框 + 纵深错位成型 |
| Stage 2：白模转实拍关键帧 | `scripts/render_flux2_from_previs.py`（Flux2-Klein 4B FP8） | `9.7–14.2 s / 张` | `< 9.5 GiB` | 首尾帧与 50mm OTS 100% 锁定白模构图，隔离人物卡零重影 |
| Stage 3：首尾帧原生音画 | `scripts/run_two_pass_fl2va.py`（`960×544 → 1440×832`, 124f） | `473.97 s` | `11,727 / 12,227 MiB` | `technical_ok: true`，双盲 ASR `0` 字符错漏，32mm→42mm 真推轨流畅无串音 |

