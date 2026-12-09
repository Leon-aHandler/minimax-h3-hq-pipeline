# MiniMax H3 电影质感、序列镜头与声画品味规范（Cinematic Craft Spec）

本规范是 [`agent.md`](../agent.md) 底层高画质二采基线的上层导演/摄影/剪辑品味规范，用于把多镜头 H3 项目从“单镜清晰但偏 AI 切片感”升级为真正的电影语汇，且 100% 保持纯本地离网与官方三段式结构兼容。

---

## 一、开拍前必备 3 件套（全部纯 CPU 校验，零显存占用）

1. **`look_bible.json`（光学与影调圣经）**
   - 锁定全片统一画幅（如 `1.85:1` / `2.39:1` / `16:9`）、焦段族（`35/50/85mm`）、主光物理动机、**光比（`4:1` / `6:1` / `8:1`）**与**负补光吸光侧**。
   - 写明分幕 `color_script`（60% 底色 / 30% 环境色 / 10% 焦点色）与 Bruce Block `visual_intensity`（1–5）。
   - 声明 `texture_lock_en`（毛孔、湿发、织物褶皱、雨雾介质、温和 print 高光滚降），禁止裸用 `cinematic lighting / epic / dramatic / 8k / masterpiece / ultra-sharp`。
2. **可变 `17k + 5` 帧长编排（打破 124 帧等长方块网格）**
   - 不要把整部片子的所有镜头都设为 `124` 帧（`5.17 s`）。按节拍混排合法 `17k+5` 档位：
     - **短切反应 / 道具细节插镜（Snap Beat）**：`56` 帧（`2.33 s`）或 `73` 帧（`3.04 s`）
     - **常规叙事对白（Narrative Mid）**：`90` 帧（`3.75 s`）或 `107` 帧（`4.46 s`）
     - **情绪凝视 / 冷幽默定格（Held Gaze）**：`124` 帧（`5.17 s`）或 `141` 帧（`5.88 s`）
   - 完整短片中，无台词呼吸/反应/道具插镜占比应 `>= 25%`，单镜中文对白推荐 `<= 16` 字（上限 `20` 字），前后留气口与表演余韵。
3. **跨镜运镜与三段式声画设计**
   - `integrated_multimodal_description`：单镜唯一单轴运镜，**禁止连续 `>= 3` 镜慢推（push-in）**；铺垫与冷幽默默认 `Locked-off tripod`。
   - `overall_soundscape`：明确同一物理空间的连续环境底噪（Room Tone）与可听微拟音（瓷碗摩擦、雨打雨衣、木筷轻磕）。
   - `non_diegetic_music`：多镜叙事短片默认设为 `None`（留到后期按 Murch 规则统一混音与 J/L-Cut 声画错位，避免每镜独立生成互不连贯的碎片配乐）。

---

## 二、后期统一显影与 Murch 装配规范（纯 CPU）

1. **分屏 / 正反打色彩与黑位对齐**：跨镜或双屏同框镜头必须在装配脚本中校准黑位、中间调亮度与色温，消除“两台相机拼贴感”。
2. **Yedlin 思路轻量胶片显影**：
   - 温和 S 曲线 + 高光肩部滚降（防止灯箱/霓虹高光数码死白）；
   - 轻量亮度通道细颗粒（`luma-only grain`）消除 AI 帧间平滑塑料感；
   - **禁止**在人物特写上堆粗暴 `unsharp`（易产生白边振铃与数码塑料肤质）。
3. **Walter Murch 声画桥接**：
   - 使用 **J-Cut（声先画后）** / **L-Cut（画换声留）** 衔接情绪与空间转场；
   - 同空间跨镜铺设统一连续 **Room Tone** 底噪轨；
   - 高潮反转或冷幽默笑点使用**音乐瞬断静音张力（Audio Vacuum）**。
4. **接触表硬门禁**：任何遮幅（如 `1.85:1`）和字幕样式输出前，必须抽帧核对全片接触表，确保**不切人物头顶、不遮核心道具文字、不压缩暗部死黑**。

---

## 三、一键静态审校命令

```powershell
C:\AI\pi-H3\python\python.exe scripts\lint_h3_cinema.py `
  --shots <path\to\shots.json> `
  --edit-plan <path\to\edit_plan.json> `
  --look-bible <path\to\look_bible.json> `
  --profile strong_conflict_short
```
