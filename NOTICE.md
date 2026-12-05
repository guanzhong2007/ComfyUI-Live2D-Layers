# 作者与依赖

**ComfyUI 适配**由 guanzhong2007 维护。适配内容包括节点封装、分层 PSD 读写、逐层超分、图层编辑、动作预览，以及 Windows 安装和工作流。

**See-through** 原研究由 Jian Lin、Chengze Li、Haoyun Qin、Kwun Wang Chan、Yanhua Jin、Stephen Chun Wang Choy 和 Xueting Liu 完成。该项目提供单图语义拆层方案。上游代码采用 Apache-2.0。 [shitagaki-lab/see-through](https://github.com/shitagaki-lab/see-through)

**See-through Portable** 由 iamtie34 提供，采用 Apache-2.0。适配节点在用户安装的便携版环境中调用拆层和深度估计。 [iamtie34/see-through-portable](https://github.com/iamtie34/see-through-portable)

**PSD2Live** 由 tsunehimatoi 创建，采用 GPL-3.0。适配节点通过用户安装的 `PSD2Live.exe` 调用其绑定和导出功能。 [PSD2Live 项目](https://github.com/tsunehimatoi/psd2live) · [第三方声明](https://github.com/tsunehimatoi/psd2live/blob/master/THIRD_PARTY_NOTICES.md)

网页预览依赖用户安装的 [PixiJS](https://github.com/pixijs/pixijs)、[pixi-live2d-display](https://github.com/guansss/pixi-live2d-display) 和 [Live2D Cubism SDK for Web](https://www.live2d.com/en/sdk/about/)。Cubism Core 适用 Live2D 的专有许可。

本仓库发布源代码、安装脚本和示例工作流。模型权重与第三方运行组件通过各上游项目获取。
