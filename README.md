# ComfyUI Live2D Layers

在 ComfyUI 里将单张立绘拆成可编辑的透明图层，也可以从已有分层 PSD 开始。节点支持逐层 2× 超分、图层顺序与位置调整、PSD 导出，以及可选的 Live2D 动作预览。

ComfyUI nodes and example workflows for illustration-to-layered-PSD, per-layer upscaling, layer adjustment, and optional Live2D motion preview on Windows.

[观看 B 站演示 / Watch the demo on Bilibili](https://www.bilibili.com/video/BV1NEkYztErw/)

## 原作与适配

**guanzhong2007 负责 ComfyUI 节点和工作流适配。** 本仓库提供节点封装、图层编辑、安装脚本及示例工作流。

- 单图拆层来自 **shitagaki-lab 的 See-through 研究团队**。Windows 便携环境由 **iamtie34** 提供。 [See-through 原作](https://github.com/shitagaki-lab/see-through) · [See-through Portable](https://github.com/iamtie34/see-through-portable)
- Live2D 绑定和导出使用 **tsunehimatoi 创建的 PSD2Live**。 [PSD2Live 原作](https://github.com/tsunehimatoi/psd2live)

The ComfyUI integration is maintained by **guanzhong2007**. See-through provides the original layer decomposition, and PSD2Live provides model rigging and export. Full author credits and licenses are listed in [NOTICE.md](NOTICE.md).

## Windows 安装

1. 在 ComfyUI 的 `custom_nodes` 下克隆本仓库。也可以解压到其他位置，在解压目录运行下方安装脚本。填入包含 `main.py` 的 ComfyUI 目录。

   ```powershell
   .\Install-ComfyUI.ps1 -ComfyUI (Read-Host 'ComfyUI directory')
   ```

2. 按 [See-through Portable 安装说明](https://github.com/iamtie34/see-through-portable) 准备 Windows CUDA 环境。将它放在用户目录的 `Live2D` 下，或在启动 ComfyUI 前设置 `LIVE2D_ENGINE_HOME` 指向该安装的上级目录。插件识别根目录带 `app.py` 和 `venv/Scripts/python.exe` 的便携版布局。已有 PSD 的读写也使用这个 Python 环境。
3. AI 拆层需要提前下载 [LayerDiff](https://huggingface.co/layerdifforg/seethroughv0.0.2_layerdiff3d) 和 [Marigold](https://huggingface.co/layerdifforg/seethroughv0.0.1_marigold)，缓存按便携版说明放在 `models/hub`。逐层超分使用 ComfyUI 的模型加载节点，在 `models/upscale_models` 中安装并选取相应模型。
4. 重启 ComfyUI，打开 `example_workflows` 中的 JSON，在第一个节点选择自己的立绘或 PSD。PSD 放在 ComfyUI 的 `input` 里，使用 8 位 RGB 像素图层。导出的 PSD 和预览位于 `output/Live2D`。

## 示例工作流

| 工作流 | 用途 |
| --- | --- |
| [单图拆层与 2× 超分](example_workflows/Live2D-单图拆层与2x超分.json) | 从一张立绘生成分层 PSD。 |
| [已有 PSD 逐层 2× 超分](example_workflows/Live2D-已有PSD逐层2x超分.json) | 放大已有 PSD 的像素图层，保留图层名称、顺序和位置。 |
| [单图拆层、超分与动作预览](example_workflows/Live2D-单图拆层超分与动作预览.json) | 拆层后预览绑定结果。 |
| [单图拆层、微调与动作预览](example_workflows/Live2D-单图拆层微调与动作预览.json) | 先调整图层位置、缩放和层序，再导出 PSD 并预览动作。 |

### 动作预览

安装带命令行导出功能的 [PSD2Live 3.6.7](https://github.com/tsunehimatoi/psd2live/releases)，将 `LIVE2D_EXPORTER_PATH` 设为 `PSD2Live.exe` 的完整路径。把以下三个依赖文件放到同一目录，将 `LIVE2D_VENDOR_DIR` 指向该目录，再启动 ComfyUI。

- `pixi.min.js` 来自 [PixiJS 6](https://github.com/pixijs/pixijs)。
- `cubism4.min.js` 来自 [pixi-live2d-display](https://github.com/guansss/pixi-live2d-display)。
- `live2dcubismcore.min.js` 来自 [Live2D Cubism SDK for Web](https://www.live2d.com/en/sdk/download/web/)。

预览支持眨眼、转头和嘴部开合调节。绑定结果位于 `output/Live2D/Motion`。

## 许可

本仓库适配代码采用 [GPL-3.0](LICENSE)。上游模型、工具和 SDK 各自适用原始许可。 [作者与依赖说明](NOTICE.md)
