# 示例图来源与许可 · Image credits

[简体中文](../../README.md) · [English](../../README.en.md)

本目录的两张对照图及[交互回放](../TraceView-demo.html)使用同一条 TGIF 开发样本。左图是已经经过 SDXL 编辑的输入，右图在同一输入上叠加模型预测。没有使用修改前的自然原图作为网络输入，也没有显示真实标注。

The two figures and the [interactive replay](../TraceView-demo.html) use the same SDXL-edited input. The left panel is the input to TraceView. The right panel adds predictions to that input. The network received no pristine reference image or ground-truth mask.

## Source

Hannes Mareen, Dimitrios Karageorgiou, Glenn Van Wallendael, Peter Lambert and Symeon Papadopoulos. [TGIF: Text-Guided Inpainting Forgery Dataset](https://github.com/IDLabMedia/tgif-dataset), IEEE International Workshop on Information Forensics and Security, 2024.

| Field | Value |
| --- | --- |
| Underlying source | MS COCO image ID 109798 |
| TGIF split and variant | Validation · SDXL-FR · donut · segmentation mask · variation 0 |
| Input | `109798_mask_segm.png_sdxl-1024_0.png`, 800 × 528 pixels |
| Input file SHA-256 | `858007a0f439ab11061b1f09a899780de7413af475eb7337cff8d51754bc34eb` |
| Inference | [TraceView v1.5.0](https://github.com/xuanleil28-web/TraceView/tree/ff9bdb8051384d56dd8e206d487427ae5a71f343), first pass, no mirror intersection |
| Display | Red core, hatched yellow extension at 55% opacity and optional review box at `[553, 411, 64, 64]` |

## Adaptations and license

The example image and its visual adaptations are shared under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/). Changes include rendering predicted masks, adding a review box and captions, arranging comparison panels and encoding display copies. The replay embeds the decoded input and two predicted masks. These are documentation examples, not independent test data. No endorsement by the original creators is implied.

示例图、对照图与回放中的图像改编均采用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。改动包括叠加预测、添加复核框和中英文说明、并排排版及转码。上述图像许可与项目原创代码的[许可](../../LICENSE)分开。
