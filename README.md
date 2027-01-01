<p align="center">
  <img src="app/TraceView.png" alt="" width="76">
</p>
<h1 align="center">TraceView SDXL</h1>
<p align="center"><strong>TraceView 从单张照片中检测 SDXL 局部编辑痕迹，标出可疑区域。</strong><br>在本机运行，无需提供修改前的照片。</p>
<p align="center">
  <strong>简体中文</strong> · <a href="README.en.md">English</a>
</p>
<p align="center">
  <a href="https://github.com/xuanleil28-web/TraceView/actions/workflows/checks.yml"><img alt="源码检查" src="https://github.com/xuanleil28-web/TraceView/actions/workflows/checks.yml/badge.svg?branch=main"></a>
  <a href="CHANGELOG.md"><img alt="版本 1.5.0" src="https://img.shields.io/badge/version-1.5.0-096959"></a>
  <a href="docs/models.md"><img alt="Python 3.10 和 CUDA" src="https://img.shields.io/badge/Python_3.10-CUDA-315b7d"></a>
</p>

![TraceView 在同一张甜甜圈待检图上的实际输出。右侧甜甜圈被标为红色，边缘有黄色补充区域，右下方有一个蓝色复核框。](docs/images/traceview-zh.jpg)

左图是输入照片。右图中，模型标出了右下方的甜甜圈。红色覆盖主体，黄色斜纹补充部分边缘，百分比表示各自占整张照片的面积。蓝框圈出一处可放大查看的细节。

**[打开交互示例文件](docs/TraceView-demo.html)** · [快速开始](#快速开始) · [评测结果](#评测结果) · [工作原理](#工作原理) · [模型清单](docs/models.md)

> [!TIP]
> 在示例文件页点击 **Download raw file**，用浏览器打开下载的 HTML 即可回放，无需安装。点“只看输入图”可隐藏全部标记。也可以单独开关图层或调整透明度。页面支持中英文切换，可展开查看推理字段。回放只包含这张图的检测结果，无法分析新图片。

<sub>示例来自 [TGIF](https://github.com/IDLabMedia/tgif-dataset) 的 SDXL-FR 开发样本 109798。图中展示 v1.5.0 的预测，未叠加真实标注。[来源与许可](docs/images/README.md)</sub>

## 快速开始

| 你想做什么 | 需要什么 | 从哪里开始 |
| --- | --- | --- |
| 看一次真实检测 | 浏览器 | 下载 [TraceView-demo.html](docs/TraceView-demo.html) |
| 阅读源码、运行基础测试 | Python 3.10 | 克隆仓库，执行下面的测试命令 |
| 检测自己的图片 | 项目权重、上游资源和 NVIDIA CUDA 环境 | [准备模型](docs/models.md)，再按下方说明启动 |

**项目训练权重未公开。** 仅下载上游模型还不能检测新图片。仓库提供推理代码、配置文件和模型校验值。你可以直接查看评测结果，或运行下面的基础测试。

```bash
git clone https://github.com/xuanleil28-web/TraceView.git
cd TraceView
python -m unittest discover -s tests -v
```

基础测试无需 GPU 或权重。缺少推理依赖时，相关用例会自动跳过。

<details>
<summary><strong>Windows 安装与启动（需项目权重）</strong></summary>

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
| **文字结论** | 整图筛查和局部检查都报警时，界面会提示“发现疑似 SDXL 编辑迹象”。只有一项报警时，建议人工核对。两项都没报警，也可能漏掉细小改动。 |
| **红色与黄色** | 先看红色精细区域，再打开黄色斜纹扩大检查范围。按住“看原图”可暂时隐藏所有标记。 |
| **蓝框复核** | 可选模块 Exp292-M 在首次检测时单独打分。分数过线后，可勾选蓝框查看它标出的 64 × 64 像素区域。这个分数不影响检测结论。 |
| **增强复核** | 将输入水平翻转并重新检测，对齐后只看两次都标出的位置。可能漏掉细小编辑。首次概率和蓝框保持不变。 |

每次保存都会在 `app/outputs/` 下新建目录，存放预览图 `overlay.png`、检测记录 `result.json` 和两张 384 × 384 的二值掩码 `core.png` 与 `extra.png`。取两张掩码的并集即可得到宽覆盖区域。蓝框坐标 `review.window_xywh` 以方向校正后的原图左上角为原点，单位为像素。分享前请检查图片内容、文件名与设备信息。

## 评测结果

以下是 **SDXL-FR 开发集的五折结果**。341 个源 ID 各配一张原图和一张完整编辑图。同一 ID 的所有压缩版本放在同一折。JPEG90 是相同图片的重编码版本。

| 指标 | 原样 | JPEG90 |
| --- | ---: | ---: |
| 整图筛查检出 | 330 / 341 | 333 / 341 |
| 原图误报 | 15 / 341 | 17 / 341 |
| 精细层平均 F1 | 0.5807 | 0.5801 |
| 小区域平均 F1（编辑面积 < 1%，85 张） | 0.3981 | 0.3965 |
| 宽覆盖像素召回率 | 71.09% | 69.73% |

只保留得分最高的物体轮廓时，平均 F1 为 0.5924，但有 45 张图的预测区域与编辑区完全不重合。TraceView 还会检查这个轮廓领先其他物体多少，以及像素预测是否支持它。加上这两项检查后，平均 F1 降到 0.5807，完全没命中的图片减至 27 张。复核时仍可打开黄色图层查看周边区域。[定位消融](docs/evaluation.md)

> [!IMPORTANT]
> 整图计数只对应筛查分支。定位 F1 逐图平均，像素召回汇总计算。数据参与过选型，部署权重经过重拟合。以上结果不能推断未知生成器上的性能，也不能证明图片真伪。
>
> 另一项实验用神经网络给 406 张图片补全局部纹理。加入颜色统计核验后，复核框命中编辑区的比例从 53/406 升至 162/406。但在同一批图片的 JPEG88 版本上，两种方案都是 65/406。实验要求原样和压缩后都有改善，因此发布版没有加入这一步。[内部实验记录](docs/review.md)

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

1. [推理引擎](app/engine.py)从三张响应图中提取 18 个统计量，用于整图筛查。局部检查走哪条分支取决于图像特征。两项检查共同决定界面的文字提示。
2. 模型先在 128 × 128 的网格上合并六路预测，得到初步的编辑区域。Mask R-CNN 找出最多 25 个物体轮廓，DINOv2 分别在 448 和 672 两个尺度上提取视觉特征。两组 ExtraTrees 回归器给每个轮廓打分。[区域排序代码](app/regions.py)
3. 排名第一的轮廓得分要达到 0.35，并领先其他物体至少 0.15。模型还要求轮廓内至少 10% 的像素落在高分区。三项条件都满足时，精细层只保留这个轮廓。否则，模型会保留更大的区域或退回基础掩码。[独立复核头](app/review.py)仅负责蓝框。

## 许可与致谢

项目原创代码采用 [MIT + NO CLAUDE License 1.0](LICENSE)（`LicenseRef-MITNC-1.0`），含特定主体限制。示例图及其图像改编采用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。第三方模型、数据和代码沿用各自许可。

感谢 [TGIF](https://github.com/IDLabMedia/tgif-dataset)、[FUSED](https://github.com/AntonNuzhdin/FUSED)、[DINOv2](https://github.com/facebookresearch/dinov2)、[TorchVision](https://github.com/pytorch/vision)、[timm](https://github.com/huggingface/pytorch-image-models) 和 [PyTorch](https://pytorch.org/)。

[版本记录](CHANGELOG.md) · [反馈问题](https://github.com/xuanleil28-web/TraceView/issues) · [English](README.en.md)
