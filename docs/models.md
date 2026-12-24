# 模型文件 · v1.1.0

Git 仅跟踪推理源码、配置和 [SHA-256 清单](../app/manifest.json)。启动前需要两组文件。无需训练集或标注。

## 项目权重

从 [v1.1.0 发布页](https://github.com/xuanleil28-web/TraceView/releases/tag/v1.1.0) 获取 `traceview-sdxl-v1.1.0.zip`，解压至仓库根目录。解压后 `weights/` 下应直接包含 13 个 safetensors 文件及两个 NumPy 参数包。若发布页尚未提供该文件，源码仅可用于阅读和运行结构测试。

| 文件 | 用途 |
| --- | --- |
| arm2、arm3、tune6 | 多尺度分割与可选补充区域 |
| exp27、exp44_ce | 残差与局部痕迹 |
| exp41、exp42 和 exp50 开头的六个头 | 两组三模型局部复核 |
| head、spatial | 双定位融合头 |
| screen.npz、blockgate.npz | 整图分类与压缩分支选择 |

## 上游资源

根据上游许可自行获取以下文件，按左栏命名放入 `external/`。保留代码 ZIP 原样，程序校验后从压缩包加载。已有本地副本时可将环境变量 `TRACEVIEW_EXTERNAL` 设为包含这三个文件的目录。

| 文件 | 上游固定版本 |
| --- | --- |
| src.zip | [FUSED 官方代码](https://codeload.github.com/AntonNuzhdin/FUSED/zip/e8580ebad33decf0787a96133af4fafee640e024) |
| fused_opensdi.pth | [OpenSDID 检测与定位权重](https://huggingface.co/aonuzhdin/FUSED/resolve/6caca246edb2ed0a8dbac16bc4d5150fa77e9bc1/fused_opensdi.pth) |
| model.safetensors | [ConvNeXt-XXL 冻结编码器](https://huggingface.co/timm/convnext_xxlarge.clip_laion2b_soup/resolve/f25f8c3fd36fa4dc604e47abbd204d815e50a0b9/model.safetensors) |

运行 `python app/assets.py` 检查所有文件。摘要不符时请检查下载是否完整、是否使用指定版本和文件名。请勿通过修改清单跳过校验。

开发环境使用 Python 3.10、torch 2.12.0.dev20260408+cu128、torchvision 0.27.0.dev20260407+cu128、Pillow 10.4.0、timm 1.0.24 和 safetensors 0.6.2。其他组合未完整验证。
