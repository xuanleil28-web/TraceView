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
| 红色重点区 | 优先检查这些位置。 |
| 黄色斜纹区 | 扩大覆盖范围。可关闭微调分支补充的区域，或翻转复核后只看两次预测的交集。 |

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

## 设计

```mermaid
flowchart TD
    A[输入图片] --> B[多尺度分割与 FUSED]
    A --> C[原分辨率残差和压缩特征]
    B --> D[整图筛查]
    B --> E[局部证据复核]
    C --> E
    B --> F[双定位头融合]
    C --> F
    D --> F
    F --> G[重点区与可疑区]
```

定位分支整合六路预测图，在 128 × 128 网格上融合特征，输出 384 × 384 掩码。整图筛查影响定位阈值和补充层，阴性结果仍可显示局部区域。界面将掩码映射回预览尺寸。

## SDXL 开发集结果

| 输入 | 整图检出 | 原图误报 | 逐图平均定位 F1 | 零重合 |
| --- | ---: | ---: | ---: | ---: |
| 原文件 | 330/341 | 15/341 | 0.4313 | 23/341 |
| JPEG 质量 90 | 333/341 | 17/341 | 0.4367 | 26/341 |

新增分类与融合头按原图 ID 分组进行五折评估。该开发集参与了方案选择，结果不能代表独立测试或未知生成器表现。详见[统计口径与局限](docs/evaluation.md)。

## 开发与版本

`app/server.py` 负责本地 HTTP 服务，`app/engine.py` 组织推理和融合，`app/nets.py` 定义网络，`app/backbone.py` 适配外部 FUSED。运行以下命令可在没有 GPU、数据集和权重的环境中检查发布文件。

```bash
python -m unittest discover -s tests -v
```

当前基线为 **v1.1.0 · SDXL**。后续版本将单独记录小区域定位和跨生成器评估，不回填本版成绩。提交问题时请附运行环境及脱敏错误信息，避免上传私人图片。

## English summary

TraceView screens a single image for SDXL edits and highlights regions for manual review. It runs locally with PyTorch and CUDA. The two mask layers can be exported separately. See the [model inventory](docs/models.md) before starting the server. The reported scores are development estimates on SDXL only.

## 许可与致谢

项目原创部分采用 [MIT + NO CLAUDE License 1.0](LICENSE)（`LicenseRef-MITNC-1.0`）。该许可包含特定主体限制，属于源码可用许可。第三方代码、数据集和预训练权重适用各自条款。

感谢 [FUSED](https://github.com/AntonNuzhdin/FUSED)、[timm](https://github.com/huggingface/pytorch-image-models) 与 [PyTorch](https://pytorch.org/) 项目。开发评估使用 TGIF 的 SDXL 数据，仓库不分发数据集。
