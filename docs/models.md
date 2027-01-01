# 模型文件 · v1.5.0

[返回首页](../README.md) · [English](guide.en.md) · [SHA-256 清单](../app/manifest.json)

完整推理需要项目权重与上游资源，无需训练集或标注。没有项目权重时，可以下载[离线示例](TraceView-demo.html)查看一条已保存的检测结果。

## 项目权重

项目权重包 `traceview-sdxl-v1.2.0.zip` 与源码分开管理，解压到仓库根目录。主流程需要 14 个 safetensors 和 3 个 NumPy 文件。仅有源码时可运行结构测试。当前提交不包含权重下载，已有旧版资源的用户可按 README 回退。新版除下列两个新增文件外，沿用旧版全部项目权重。

| 文件 | 用途 |
| --- | --- |
| arm2、arm3、tune6 | 多尺度分割与可选补充区域 |
| exp27、exp44_ce | 残差与局部痕迹 |
| exp41、exp42 和 exp50 开头的六个头 | 两组三模型局部复核 |
| head、spatial | 双定位融合头 |
| screen.npz、blockgate.npz | 整图分类与压缩分支选择 |
| visual.safetensors | 新增，三个视觉预测头 |
| regions.npz | 新增，两组排序树的节点与根索引 |

## 可选蓝框复核

在主流程的 17 个文件之外，放入 `weights/review.safetensors` 后启用 Exp292-M。文件缺失时只运行主流程，校验失败则停止加载。旧版模式跳过蓝框。校验值见 [assets.py](../app/assets.py) 的 `REVIEW_HASH`。

如果已有经核验的 M292.pt 和 M293.pt 两个研究检查点，可在仓库根目录运行 `python tools/export_review.py <检查点目录>`。脚本核对来源摘要、种子与 14 轮历史，只导出两个预测头的参数，拒绝覆盖同名文件。研究检查点不随本仓库分发。

## 上游资源

根据上游许可自行获取以下文件，按左栏命名放入 `external/`。保留代码 ZIP 原样，程序校验后从压缩包加载。已有本地副本时可将环境变量 `TRACEVIEW_EXTERNAL` 设为包含这些文件的目录。

| 文件 | 上游固定版本 |
| --- | --- |
| src.zip | [FUSED 官方代码](https://codeload.github.com/AntonNuzhdin/FUSED/zip/e8580ebad33decf0787a96133af4fafee640e024) |
| fused_opensdi.pth | [OpenSDID 检测与定位权重](https://huggingface.co/aonuzhdin/FUSED/resolve/6caca246edb2ed0a8dbac16bc4d5150fa77e9bc1/fused_opensdi.pth) |
| model.safetensors | [ConvNeXt-XXL 冻结编码器](https://huggingface.co/timm/convnext_xxlarge.clip_laion2b_soup/resolve/f25f8c3fd36fa4dc604e47abbd204d815e50a0b9/model.safetensors) |
| dinov2_vits14_pretrain.pth | 新增，[DINOv2 ViT-S/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) |
| maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth | 新增，[TorchVision Mask R-CNN](https://download.pytorch.org/models/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth) |

运行 `python app/assets.py` 检查所有文件。摘要不符时请检查下载是否完整、是否使用指定版本和文件名。请勿通过修改清单跳过校验。

开发环境使用 Python 3.10、torch 2.12.0.dev20260408+cu128、torchvision 0.27.0.dev20260407+cu128、Pillow 10.4.0、timm 1.0.24 和 safetensors 0.6.2。其他组合未完整验证。
