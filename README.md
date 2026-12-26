# TraceView

**面向 SDXL 局部编辑的图像检测与定位工具** · [English summary](#english-summary)

[![License](https://img.shields.io/badge/License-MITNC--1.0-9b2948)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10-306998)
![Runtime](https://img.shields.io/badge/PyTorch-CUDA-237667)

给定一张图片，TraceView 分别回答两个问题。整张图有没有 SDXL 编辑迹象？哪些像素值得复核？推理时只需输入待检图片。浏览器界面在本机运行，可导出叠加预览、两层二值掩码和 JSON 检测记录。

[快速开始](#快速开始) · [模型文件](docs/models.md) · [评测说明](docs/evaluation.md) · [版本记录](CHANGELOG.md)

## 看懂检测结果

| 输出 | 如何使用 |
| --- | --- |
| 整图筛查 | 判断图像是否具有 SDXL 编辑迹象。分数与阈值的差值不等于编辑概率。 |
| 局部复核 | 独立检查局部证据。两路结论不一致时，保留分歧供人工查看。 |
| 红色精细定位区 | 优先检查这些位置。 |
| 黄色斜纹区 | 仅显示额外区域。红黄并集为宽覆盖。翻转复核可只看两次预测的交集。 |

图片经过整体重建时，筛查可能报警却无法指出改动位置。面积小于 1% 的编辑尤其容易漏检。请勿单凭输出判定图片真伪或归责。

## 快速开始

推荐 Windows、Python 3.10 和 NVIDIA GPU。开发环境使用 RTX 5060 8 GB。当前版本需要 CUDA，未提供 CPU 推理路径。

1. 在仓库根目录建立并激活虚拟环境。
2. 依据 [PyTorch 安装指引](https://pytorch.org/get-started/locally/) 在该环境安装匹配显卡和驱动的 CUDA 版 torch 与 torchvision。
3. 安装其余依赖，按照[模型清单](docs/models.md)放置权重和上游资源，再运行校验与启动命令。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
# 在此安装 CUDA 版 PyTorch 和 torchvision
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
python app/assets.py
python app/server.py
```

浏览器将打开本地地址。等待 GPU 就绪后选择一张单帧 PNG、JPEG、WebP 或 BMP，文件上限 25 MB。结果默认留在页面内，点击保存后写入 `app/outputs/`。导出文件可能包含原图内容、设备名称和文件名，请检查后再分享。

## 架构与技术路线

```mermaid
flowchart TD
    A[单张图片] --> B[多尺度分割与 FUSED]
    A --> C[残差与压缩特征]
    B --> D[整图筛查]
    B --> E[局部证据复核]
    C --> E
    B --> F[六路预测图融合]
    C --> F
    D --> F
    A --> G[Mask R-CNN 实例轮廓]
    A --> H[DINOv2 双尺度视觉特征]
    G --> I[图内候选排序]
    H --> I
    F --> I
    F --> J[像素支持与候选分差检查]
    I --> J
    J --> K[精细定位]
    J --> L[宽覆盖]
```

1. **整图判断沿用 v1.1**。筛查分数影响基础定位，另一路根据压缩特征选择复核模型。两路结果分别展示。整图阴性时也可能出现局部标记。
2. **先定位，再比较物体**。基础分支在 128 × 128 网格融合六路预测。基础掩码为空时直接返回空结果。否则 Mask R-CNN 提供最多 25 个候选，冻结的 DINOv2 ViT-S/14 在 448 和 672 两种分辨率提取特征。两个 ExtraTrees 回归器分别利用取证与视觉上下文、双尺度视觉特征，等权合并得分。
3. **何时收紧轮廓**。首选得分超过 0.25 才进入排序决策。得分至少 0.35、领先其他物体至少 0.15，且至少 10% 的轮廓内像素得到基础高分区支持时，精细层只保留首选轮廓。否则保留轮廓与高分区的并集。低分时按重叠回退，无候选时沿用基础掩码。详见 [regions.py](app/regions.py)。

导出为 384 × 384 二值图。红色对应 `core.png`，黄色斜纹对应 `extra.png`。对两图逐像素取并集可恢复宽覆盖。两层可能完全重合，此时额外掩码为空。

## SDXL 开发集结果

| 定位方案 | 原文件 F1 | 小区域 F1 | JPEG90 F1 | 原文件零重合 |
| --- | ---: | ---: | ---: | ---: |
| v1.1 两层并集 | 0.4313 | 0.2083 | 0.4367 | 23/341 |
| v1.2 两层并集 | 0.5411 | 0.3055 | 0.5380 | 24/341 |
| v1.2 精细层 | 0.5807 | 0.3981 | 0.5801 | 27/341 |

小区域指原文件中编辑面积不足 1% 的 85 张。精细层的原文件像素召回为 0.6697，宽覆盖为 0.7109。完整重绘可能在背景留下痕迹，物体候选也可能漏掉非物体编辑。

以上为按原图 ID 分组的五折开发结果。该集合参与过选型，部署时重新拟合了排序器。表中数值不能代表发布权重的独立测试成绩或未知生成器表现。详见[评测与消融](docs/evaluation.md)。

## 回退到旧版

退出正在运行的服务。在已激活的 PowerShell 环境中执行以下命令，旧模式只校验并加载 v1.1 所需文件。

```powershell
$env:TRACEVIEW_LEGACY = "1"
python app/server.py
```

退出后执行 `Remove-Item Env:TRACEVIEW_LEGACY` 并重新启动即可恢复新版。完整旧源码保留在 [v1.1.0](https://github.com/xuanleil28-web/TraceView/tree/v1.1.0)。

## 开发与版本

`app/server.py` 负责本地 HTTP 服务，`app/engine.py` 组织推理和融合，`app/nets.py` 定义网络，`app/backbone.py` 适配外部 FUSED。运行以下命令可在没有 GPU、数据集和权重的环境中检查发布文件。

```bash
python -m unittest discover -s tests -v
```

当前版本为 **v1.2.0 · SDXL**。提交问题时请附运行环境及脱敏错误信息，避免上传私人图片。

## English summary

TraceView screens a single image for SDXL edits and highlights regions for manual review. It runs locally with PyTorch and CUDA. The two mask layers can be exported separately. See the [model inventory](docs/models.md) before starting the server. The reported scores are development estimates on SDXL only.

## 许可与致谢

项目原创部分采用 [MIT + NO CLAUDE License 1.0](LICENSE)（`LicenseRef-MITNC-1.0`）。该许可包含特定主体限制，属于源码可用许可。第三方代码、数据集和预训练权重适用各自条款。

感谢 [DINOv2](https://github.com/facebookresearch/dinov2)、[TorchVision](https://github.com/pytorch/vision)、[FUSED](https://github.com/AntonNuzhdin/FUSED)、[timm](https://github.com/huggingface/pytorch-image-models) 与 [PyTorch](https://pytorch.org/) 项目。开发评估使用 TGIF 的 SDXL 数据，仓库不分发数据集。
