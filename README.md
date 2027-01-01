<img src="app/TraceView.png" width="72" alt="TraceView">

# TraceView SDXL · v1.5.0

单张图片输入，检查与 SDXL 局部编辑相似的痕迹，输出整图筛查、局部检查与两层定位掩码。图像解码和 GPU 推理在本机完成。适合研究与人工复核，不能据此鉴定真伪、归因到某个生成器或证明图片未经修改。

**此仓库提供推理源码、模型清单、验证记录与测试。** 项目训练权重独立保管，未提供公开下载。仅克隆仓库可运行源码检查，完整推理需已有项目权重、上游模型和 CUDA 环境。详见[模型清单](docs/models.md)。

## 怎么读一次结果

| 画面 | 解读 |
| --- | --- |
| SDXL 编辑概率 | 整图分数经 [Platt 校准](docs/calibration.md)得到。参考数据中编辑与原图各半，预警线约 24.4%。日常图库的编辑比例可能远低于此。 |
| 文字结论 | 整图和局部检查均阳性时提示疑似编辑。仅一项阳性时建议核对。两项均阴性仍可能漏检，已有标记默认隐藏。 |
| 红区与黄色斜纹 | 红区是优先查看的精细层，红黄并集是宽覆盖层。面积百分比只反映标记大小。 |
| 蓝框复核 · 可选 | Exp292-M 在首次输入上独立找出一个 64 × 64 像素窗口。安装权重后自动计算，过线后可勾选显示。蓝框不参与主判定、掩码或翻转交集。 |
| 增强复核 | 服务端将首次输入按 EXIF 校正后水平翻转，再次推理并对齐红黄层。可只看共同标记，可能漏掉细小改动。整图概率保持首次结果。 |

支持拖入、粘贴或选择单帧图片。按住“看原图”暂时隐藏叠加层。保存结果会导出当前预览、两张黑白图及 JSON。蓝框坐标 `review.window_xywh` 以校正方向后的原始尺寸计，原点在左上角。蓝框只会绘制在勾选后的预览里。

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

配置好环境后也可在 Windows 双击 `TraceView.cmd`。优先使用本目录的虚拟环境及资源，兼容同级 `TraceView-release` 的已有环境与外部模型。浏览器将打开本地地址。等待 GPU 就绪后选择一张单帧 PNG、JPEG、WebP 或 BMP，文件上限 25 MB。结果默认留在页面内，点击保存后写入 `app/outputs/`。导出文件可能包含原图内容、设备名称和文件名，请检查后再分享。

## 架构与技术路线

```mermaid
flowchart TD
    A[单张图片] --> B[多尺度分割与 FUSED]
    A --> M[可选的单图复核头]
    M --> N[蓝框人工复核]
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

## 为什么保留两套输出

整图筛查可以利用整图重建留下的痕迹，像素定位还要找到真正改动的位置。开发集上强制收紧轮廓虽能得到更高的平均 F1（0.5924），却让零重合从 27 张增至 45 张。因此产品使用有条件收紧，并保留宽覆盖层。

Exp292-M 通过联合负例训练提高了同源窗口命中率，同时也增加了原图报警。后续候选在内部神经补纹原样图上有效，JPEG88 条件下无增益，未通过预设门槛。v1.5 保留已有主流程，将 M 单列为研究提示。主流程与蓝框没有合并评测，不承诺未知生成器泛化。见[取舍与证据](docs/review.md)。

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

当前版本为 **v1.5.0 · SDXL**。提交问题时请附运行环境及脱敏错误信息，避免上传私人图片。

## English summary

TraceView screens a single image for SDXL edits and highlights regions for manual review. It runs locally with PyTorch and CUDA. The two mask layers can be exported separately. Project weights are not included. See the [model inventory](docs/models.md) before starting the server. The reported scores are development estimates on SDXL only.

## 许可与致谢

项目原创部分采用 [MIT + NO CLAUDE License 1.0](LICENSE)（`LicenseRef-MITNC-1.0`）。该许可包含特定主体限制，属于源码可用许可。第三方代码、数据集和预训练权重适用各自条款。

感谢 [DINOv2](https://github.com/facebookresearch/dinov2)、[TorchVision](https://github.com/pytorch/vision)、[FUSED](https://github.com/AntonNuzhdin/FUSED)、[timm](https://github.com/huggingface/pytorch-image-models) 与 [PyTorch](https://pytorch.org/) 项目。开发评估使用 TGIF 的 SDXL 数据，仓库不分发数据集。
