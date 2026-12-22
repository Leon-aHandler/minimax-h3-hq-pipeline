# H3 多图参考和视频控制实验

[`variant_graph`](../scripts/h3_variants.py) 只组装 ComfyUI API 图。两条路径沿用本仓 Base 20 + 8 步、3D 潜空间放大和两组原生音画 MP4，输出节点仍为 `14` 和 `28`。两条实验均不加载 FL2VA Turbo LoRA，不修改已经验收的工作流。权重文件名取自 [optional_models.py](../scripts/optional_models.py)。

## 多图参考

适合比较同一主体换视角后的外形、服装、体量与表面材质。先用同一角色的一个角度，再加第二个角度，观察侧脸、甲片分布和光向能否保持。多图参考描述主体外观，无法指定动作在第几帧发生。有精确时间要求时另测 [首中尾引导](blender-previs-pipeline.md)。

`reference` 使用独立 Ref2VA 扩散权重和 `MiniMaxH3ReferenceToVideo`。按传入文件顺序列 1 到 9 张静图，每张都要在提示词中引用。第一张的 API 输入键为 `ref_images.ref_image_0`，提示词标签为 `<Picture 1>`。图片送入文本编码器和视频 VAE。为限制参考图开销，采用 `ref_image_size=match`，在一采画布下准备参考条件，两次采样共用这份条件。先从一张图开始，支持的输入槽数量不能作为 12 GB 显卡的容量保证。

以下命令在本仓根目录执行。先完成[潮汐观测站预演](blender-previs-pipeline.md)，用白模检查[双图提示词](../examples/tidal-reference.txt)和图片顺序。外观测试时，改用审核过的两个角度的主体图片。

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
$src = 'runtime/previs/tide01'
& $py -X utf8 scripts/run_auxiliary.py reference `
  --input "$src/T01_start_whitebox.png" "$src/T01_end_whitebox.png" `
  --prompt-file examples/tidal-reference.txt --out-dir runtime/previs/tide-ref --dry-run
```

## 视频控制

适合比较固定轨迹、落点和遮挡时机。准备与生成帧数相等、画幅相符的 24 fps 恒定帧率 MP4，例如连续渲染的深度序列。保持全段深度范围统一。离散的三张预演图无法提供每一帧的位置。控制视频缺帧会被底层节点用末帧补满，过长会被截断，画幅不符时会居中裁切，提交前需检查实际素材。

`control` 保留 FL2VA 的纯文本输入，用 `ModelPatchLoader` 加载 Fun ControlNet。`LoadVideo` 接入 `GetVideoComponents` 的视频输入，后者的第 0 路图像帧送到 `MiniMaxH3FunControlNetApply.control_video`。控制片声音不传入模型。两采的引导器和调度器使用加了控制补丁的同一模型。强度 1，作用区间 0 到 1，底层补丁在潜空间尺寸变化后重新编码控制片。不要给纯控制模式写 `<Picture 1>`、`<Video 1>` 或 `<Audio 1>`。

以下示例使用预演生成的提示词。先将与提示词匹配的 124 帧连续控制片放到 `$src/depth.mp4`。两个模式的 `--dry-run` 均只检查素材并组图，`weight_present` 仅表示文件存在。正式运行会验证权重摘要并使用单卡队列，保存 `pass1.mp4`、`pass2.mp4` 和结果清单。

```powershell
& $py -X utf8 scripts/run_auxiliary.py control `
  --input "$src/depth.mp4" --frames 124 --prompt-file "$src/h3.txt" `
  --out-dir runtime/previs/tide-control --dry-run
```

## 验证边界

```powershell
& $py -B -X utf8 -m unittest discover -s tests -p 'test_h3_variants.py' -v
```

CPU 测试检查输入列表与标签、两采图连接、原生音轨和输出。组图函数接收暂存后的扁平文件名，不读取视频内容。命令行另用两张潮汐白模及 124 帧、24 fps 的合成测试片通过干跑。

2026-12-13 两项权重落盘并核验 SHA-256 后，以 `scripts/check_staged_comfy.py` 在本机 ComfyUI 0.46.0 复核了两条实际权重路径。调用 `execution.validate_prompt` 校验两张图，均识别出输出 14 和 28。此次节点校验未运行 H3 模型推理。显存峰值、耗时、动作和主体一致性仍需分别实测。
