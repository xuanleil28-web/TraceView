<p align="center">
  <img src="app/TraceView.png" alt="" width="76">
</p>
<h1 align="center">TraceView SDXL</h1>
<p align="center"><strong>选择一张待检图，查看哪些位置可能经过 AI 局部编辑。</strong><br>本机推理 · 双层定位 · 无需提供修改前的照片</p>
<p align="center">
  <strong>简体中文</strong> · <a href="README.en.md">English</a>
</p>
<p align="center">
  <a href="https://github.com/xuanleil28-web/TraceView/actions/workflows/checks.yml"><img alt="源码检查" src="https://github.com/xuanleil28-web/TraceView/actions/workflows/checks.yml/badge.svg?branch=main"></a>
  <a href="CHANGELOG.md"><img alt="版本 1.5.0" src="https://img.shields.io/badge/version-1.5.0-096959"></a>
  <a href="docs/models.md"><img alt="Python 3.10 和 CUDA" src="https://img.shields.io/badge/Python_3.10-CUDA-315b7d"></a>
</p>

![TraceView 在同一张甜甜圈待检图上的实际输出。右侧甜甜圈被标为红色，边缘有黄色补充区域，右下方有一个蓝色复核框。](docs/images/traceview-zh.jpg)

**哪一个甜甜圈值得检查？** 左边是输入，右边是同一张图叠加模型预测。红色标出优先检查的区域，黄色斜纹补充边缘，蓝框提供一个可放大复核的位置。图中的百分比表示标记面积。

**[打开交互示例文件](docs/TraceView-demo.html)** · [快速开始](#快速开始) · [评测结果](#评测结果) · [工作原理](#工作原理) · [模型清单](docs/models.md)

> [!TIP]
> 无需安装即可回放。打开上方示例文件，在 GitHub 文件页点击 **Download raw file**，再用浏览器打开下载的 HTML。可切换中英文、隐藏图层、调整透明度和查看推理字段。回放只包含这一条记录，不能检测新图片。

<sub>示例来自 [TGIF](https://github.com/IDLabMedia/tgif-dataset) 的 SDXL-FR 开发样本 109798。图中展示 v1.5.0 的预测，未叠加真实标注。[来源与许可](docs/images/README.md)</sub>

## 快速开始

| 你想做什么 | 需要什么 | 从哪里开始 |
| --- | --- | --- |
| 看一次真实检测 | 浏览器 | 下载 [TraceView-demo.html](docs/TraceView-demo.html) |
| 阅读源码、运行基础测试 | Python 3.10 | 克隆仓库，执行下面的测试命令 |
| 检测自己的图片 | 项目权重、上游资源和 NVIDIA CUDA 环境 | [准备模型](docs/models.md)，再按下方说明启动 |

**项目训练权重未公开下载。** 仓库提供推理代码、配置、校验摘要、测试和评测说明。仅下载上游预训练模型无法完成推理。

```bash
git clone https://github.com/xuanleil28-web/TraceView.git
cd TraceView
python -m unittest discover -s tests -v
```

缺少推理依赖时，测试会跳过依赖这些包的用例。基础测试不需要权重或 GPU。

<details>
<summary><strong>已有项目权重？展开 Windows 本机安装与启动步骤</strong></summary>

开发环境为 Windows、Python 3.10 和 RTX 5060 Laptop GPU（8 GB）。完整推理需要 CUDA。先按[模型清单](docs/models.md)将项目文件放入 `weights/`，将上游资源放入 `external/`。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

在激活的环境中，按 [PyTorch 安装指引](https://pytorch.org/get-started/locally/) 安装与显卡驱动匹配的 CUDA 版 PyTorch 和 torchvision，然后执行以下命令。

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
python app/assets.py
python app/server.py
```

确认 CUDA 检查返回 `True`，所有资源校验通过。浏览器打开本机页面后，等待“可以检测”。再次使用时可双击 `TraceView.cmd`。启动脚本优先使用当前目录，也兼容同级 `TraceView-release` 的已有环境和外部资源。

如需回退，先退出服务，再执行 `.\TraceView.cmd legacy` 使用 v1.1 主流程。[旧版源码](https://github.com/xuanleil28-web/TraceView/tree/v1.1.0)

</details>

## 怎么读结果

选择、拖入或粘贴单张图片。支持单帧 PNG、JPEG、WebP 和 BMP，最大 25 MB。图片在本机处理。

| 画面 | 如何解读 |
| --- | --- |
| **整图概率** | 来自整图筛查，按原图和 SDXL 编辑图各占一半校准。预警线约为 24.4%。实际图库的编辑比例不同，概率也可能失准。[校准说明](docs/calibration.md) |
| **文字结论** | 整图和局部检查均阳性时提示疑似编辑。只有一项阳性时建议核对。两项均阴性仍可能漏检。 |
| **红色与黄色** | 先看红色精细区域，再打开黄色斜纹扩大检查范围。按住“看原图”可暂时隐藏所有标记。 |
| **蓝框复核** | 选装的 Exp292-M 在首次输入上独立定位一个 64 × 64 像素窗口。超过阈值后可勾选查看，不改变主判定。 |
| **增强复核** | 将输入水平翻转并重新检测，对齐后只看两次都标出的位置。可能漏掉细小编辑。首次概率和蓝框保持不变。 |

保存后，`app/outputs/` 的新目录包含当前预览 `overlay.png`、两张 384 × 384 二值图 `core.png` 和 `extra.png`，以及 `result.json`。两张掩码取并集得到宽覆盖区域。蓝框坐标 `review.window_xywh` 使用方向校正后的原图像素，以左上角为原点。分享前请检查图片内容、文件名与设备信息。

## 评测结果

以下是 **SDXL-FR 开发集的五折结果**。341 个源 ID 各配一张原图和一张完整编辑图。同一 ID 的所有压缩版本放在同一折。JPEG90 是相同图片的重编码版本。

| 指标 | 原样 | JPEG90 |
| --- | ---: | ---: |
| 整图筛查检出 | 330 / 341 | 333 / 341 |
| 原图误报 | 15 / 341 | 17 / 341 |
| 精细层平均 F1 | 0.5807 | 0.5801 |
| 小区域平均 F1（编辑面积 < 1%，85 张） | 0.3981 | 0.3965 |
| 宽覆盖像素召回率 | 71.09% | 69.73% |

**为什么不选 F1 最高的版本？** 强制收紧到首选轮廓时，平均 F1 达到 0.5924，但 45 张图完全没有命中编辑区。改成有条件收紧后，平均 F1 为 0.5807，零重合减至 27 张。为便于人工复核，TraceView 还保留了宽覆盖层。[定位消融](docs/evaluation.md)

> [!IMPORTANT]
> 整图计数只对应筛查分支。定位 F1 逐图平均，像素召回汇总计算。数据参与过选型，部署权重经过重拟合。以上结果不能推断未知生成器上的性能，也不能证明图片真伪。
>
> 后续候选在内部神经补纹样本上将窗口命中从 53/406 提至 162/406，但在 JPEG88 下仍为 65/406，未达到两档都提升的要求，因此未合入。[跨压缩对照](docs/review.md)

## 工作原理

```mermaid
flowchart TD
    A[单张 RGB 图片] --> B[多尺度分割与痕迹特征]
    A --> C[物体候选与视觉特征]
    A --> D[可选复核头]
    B --> E[整图筛查与局部检查]
    B --> F[六路预测图融合]
    E -->|整图分数| F
    C --> G[候选排序与轮廓选择]
    F --> G
    E --> H[文字结论]
    G --> I[精细层与宽覆盖层]
    D --> J[蓝框提示]
```

1. **整图与局部检查。** [推理引擎](app/engine.py)从三张响应图提取 18 个统计量进行筛查。另一路依据图像特征选择局部检查分支。二者共同决定文字提示。
2. **从像素到物体。** 在 128 × 128 网格上融合六路预测。Mask R-CNN 提供最多 25 个候选，DINOv2 在 448 和 672 两个尺度提取视觉特征。两组 ExtraTrees 回归器对候选打分。[区域排序代码](app/regions.py)
3. **决定是否收紧。** 首选候选必须得分够高、领先竞争者且有足够的高分像素支持，才能收紧轮廓。否则保留更宽区域或回退到基础掩码。[独立复核头](app/review.py)只提供蓝框。

## 许可与致谢

项目原创代码采用 [MIT + NO CLAUDE License 1.0](LICENSE)（`LicenseRef-MITNC-1.0`），含特定主体限制。示例图及其图像改编采用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。第三方模型、数据和代码沿用各自许可。

感谢 [TGIF](https://github.com/IDLabMedia/tgif-dataset)、[FUSED](https://github.com/AntonNuzhdin/FUSED)、[DINOv2](https://github.com/facebookresearch/dinov2)、[TorchVision](https://github.com/pytorch/vision)、[timm](https://github.com/huggingface/pytorch-image-models) 和 [PyTorch](https://pytorch.org/)。

[版本记录](CHANGELOG.md) · [反馈问题](https://github.com/xuanleil28-web/TraceView/issues) · [English](README.en.md)
