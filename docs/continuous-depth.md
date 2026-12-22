# 把连续动作预演送入 H3

先在三维场景里定下接触、分离、回弹三个时刻。把摄影机和道具放进同一条时间线，用同一近远范围输出每一帧的灰度深度。保留另一份带材质的彩色预演，便于检查剪影、遮挡与接触时刻。逐帧深度不包含角色颜色、花纹和声音。

## 在 CPU 上准备控制片

使用仓库已配置的 FFmpeg 和 FFprobe。在独立目录放一套无透明通道的 8 位灰度 PNG。文件名用纯数字，例如 `000.png` 到 `123.png`。画面近白远黑，整段共用一个深度范围。不要对每帧单独拉伸明暗。原始三维距离需要先映射到这一范围。

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
& $py -B -X utf8 scripts/pack_depth_control.py --input runtime/shot/z --frames 124 --width 832 --height 1440 --out-dir runtime/shot/control01
```

- 从 1 开始编号时加 `--start 1`。脚本检查完整序列及重复编号，拒绝缺帧、多帧、尺寸不符、纯色空序列及已有输出目录。
- 可用 `--background runtime/shot/booth.png --cutoff 0` 合入一张静态布景深度图。前景小于或等于阈值的像素会被替换。只有在前景为这个区间预留了空值时才使用。
- 输出 `depth.mp4` 和 `control.json`。前者是无声 24 fps 控制片，后者记录输入摘要、各帧灰度范围与成品摘要。打包后逐帧检查时间戳、尺寸和帧数。

## 交给实验分支

先用 [H3 视频控制](h3-variants.md) 的独立入口预检。以下路径和种子仅为示例，使用与本镜相符的三段式提示词及分辨率。

```powershell
& $py -B -X utf8 scripts/run_auxiliary.py control --input runtime/shot/control01/depth.mp4 --prompt-file runtime/shot/h3.txt --pass1-width 544 --pass1-height 960 --width 832 --height 1440 --frames 124 --seed1 901943 --seed2 901948 --out-dir runtime/shot/take01 --dry-run
```

确认动作和画幅后，在获准拍摄的任务中去掉 `--dry-run`。使用原入口的单卡调度与共享租约。保留两采原片、音轨、运行回执和关机记录。检查两次接触之前、之间和之后的原像素画面，独立核对声音是否同步。控制片里的接触时刻只能作为目标，最终表演要从生成片复核。多图外观参考另走 Ref2VA。本工具不改动默认拍摄配方。
