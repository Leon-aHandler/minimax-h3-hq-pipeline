# 先看一采，再决定是否精修

`scripts/run_staged_h3.py` 适合容易跳切、遮挡或变形的 I2VA / FL2VA 镜头。运行 `preview` 只生成一采和可恢复的音视频潜变量，检查后显式运行 `resume` 才会二采。常规一次完成的镜头仍可使用 `run_two_pass_fl2va.py`。本入口未启用实验性控制模型。

## 同一镜头的两次调用

使用已有项目配置和 ComfyUI 配套 Python。示例里的首帧和提示词应替换成同一个镜头的素材。首次拍摄使用新的目录。

```powershell
$py = 'C:\AI\pi-H3\python\python.exe'
$take = 'runtime/staged/shot01-take01'
$argsShot = @('--checkpoint-dir', $take, '--first-frame', 'keyframes/shot01.png',
              '--prompt-file', 'prompts/shot01.txt', '--frames', 124,
              '--seed1', 711, '--seed2', 712, '--denoise', 0.35)

& $py -B -X utf8 scripts/run_staged_h3.py --stage preview @argsShot --dry-run
& $py -B -X utf8 scripts/run_staged_h3.py --stage preview @argsShot
```

1. 播放 `preview.mp4` 并看 `preview/preview-contact.png`。核对人物、起止景别、手与道具的接触、遮挡前后和对白时点。若这一步已跳切，调整参考图、动作或一采种子，在新目录重拍。到这里停下就不会生成二采。
2. 确认要精修后再执行下列命令。预览干跑会给出两张节点图，续跑干跑必须已有完整预览，并会核验文件。两种干跑均不启动 ComfyUI，也不申请显卡。

```powershell
& $py -B -X utf8 scripts/run_staged_h3.py --stage resume @argsShot --dry-run
& $py -B -X utf8 scripts/run_staged_h3.py --stage resume @argsShot
```

3. 播放 `final.mp4`，对照 `resume/motion-contact.png` 和 `resume/motion.json`。两阶段都有 `decode.json`、`workflow-api.json` 和 `performance-summary.json`，原始日志位置见各自 `result.json` 的 `evidence_dir`。

可选的 `--last-frame`、`--mid-frame`、`--mid-frame-idx` 和 `--audio-guide` 在两次调用中保持一致。画幅、帧长、提示词、图像、音频、第一颗种子、模型配方和工作流都会绑定到预览。二采前可以调整 `--seed2` 或 `--denoise`。已存在的成片不会被覆盖。通过预演入口运行时，使用同一 `--out-dir` 依次执行 [preview 与 resume](blender-previs-pipeline.md)，检查点位于其 `checkpoint` 子目录。

## 双采验收

按照[镜头复核说明](shot-diagnostics.md)，新路线实跑后再做逐帧音视频检查、100% 局部对照及盲听写。下面沿用前文的 `$take` 和 124 帧。裁切配置可参照 [JSON 格式](../config/crop-regions.rainy-car.json)，自行在当前镜头选择帧号和二采画布坐标。

```powershell
$qa = @('--pass1', "$take/preview.mp4", '--pass2', "$take/final.mp4",
        '--evidence-dir', "$take/qa", '--export-dir', "$take/comparison")
& $py -B -X utf8 scripts/qa_media.py inspect @qa --frames 124
& $py -B -X utf8 scripts/qa_media.py compare @qa --regions 'config/crop-regions.shot01.json'
& $py -B -X utf8 scripts/qa_media.py asr @qa
```

## 恢复与校验

- H3 在 ComfyUI 0.46.0 中使用视频、音频两个张量组成的 `NestedTensor`。普通 `SaveLatent` 只处理单个张量。这里把节点 10 的原始输出以 safetensors 保存为 `pass1-av.safetensors`，保留各自的数据类型、形状和可支持的附加元数据，遇到不支持的对象会停止。预览 MP4 仅供审片。旧 MP4 没有对应潜变量时无法从该位置续跑。
- 续跑从节点 901 读取这对潜变量，再经原节点 22 放大视频并透传音频。二采仍按目标分辨率重建图像和音频引导，沿用节点 23、24、25 采样与原生双路解码。不会运行一采采样器，也不会用引导音覆盖生成音轨。
- `manifest.sha256` 校验 `manifest.json`，清单含预览、潜变量、工作流和输入的 SHA-256。程序从传入参数重新构图，比较原图及输入的指纹。另校验本地模型路径配置、部分关键 ComfyUI 源码和自有节点代码。模型权重以工作流中的文件名绑定，未逐次读完整权重计算哈希。替换同名权重后请另开新目录。清单用于检测意外损坏和错配，没有数字签名，只应使用可信本机产物。
- 每次运行使用独立的输入、输出和临时目录，通过 `--base-directory` 隔离自定义节点，保留原模型目录。仅白名单加载项目的 `h3_checkpoint_node.py`，不往已安装的 ComfyUI 写入扩展。若项目或 ComfyUI 自带的模型路径 YAML 额外注册了 `custom_nodes`，该入口会拒绝启动。
- 两次运行分别经过共享租约，空闲检查、轮询和完成后释放与主线一致。生成完成后先留下 `generated.json`，再关闭服务、释放租约并执行 CPU 复核。重复调用会核对产物并跳过已完成的渲染。若复核中断，原命令可重试复核。遇到缺失或不匹配的清单，不会回退为重跑一采。保留现场，优先从同一镜头的备份恢复文件。
- 若二采服务启动或采样失败，一采检查点仍在。排除失败原因后可重复运行原 `resume` 命令，新日志独立存放。若复制文件时中断，目录里只留下部分文件而没有生成完成标记，程序将拒绝覆盖这些残留文件。确认并备份残留内容后，用完整的一采文件集（含 `preview` 子目录、`preview.mp4`、潜变量和清单两文件）恢复到新目录续跑。

## 验证边界

CPU 测试覆盖 ComfyUI 的真实嵌套张量、视频 BF16 和音频 FP32 往返、失败重试、重复提交拦截、租约释放，以及输入、图、清单与文件损坏时的拒绝逻辑。运行 `python -B -m unittest discover -s tests -p test_h3_checkpoint.py`。使用本机 ComfyUI 配套 Python 执行 `python -B scripts/check_staged_comfy.py` 可验证自有节点的实际读写，并通过 ComfyUI 的 `validate_prompt` 校验两图。此检查不启动服务、不加载模型权重，缺少本地 H3 ComfyUI 时跳过。

实际检查点读写需要 ComfyUI 配套的 PyTorch 和 safetensors。分阶段流程尚需本机同种子的 GPU 对拍，无法承诺跨进程结果逐像素一致。合格镜头会增加一次服务启动和加载，主要节约来自提前停掉无法使用的镜头。
