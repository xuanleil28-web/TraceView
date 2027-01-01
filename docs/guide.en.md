# TraceView SDXL 1.5 · Model and evaluation notes

[English README](../README.en.md) · [中文模型清单](models.md) · [中文评测](evaluation.md) · [中文复核实验](review.md)

## Model inventory

**Project weights are distributed separately and there is no public download.** If you do not already have them, try the [offline example](TraceView-demo.html) or run the source checks in the README. No training data is required for inference.

The existing `traceview-sdxl-v1.2.0.zip` project bundle supplies 14 safetensors and three NumPy archives. Extract it to the repository root. Confirm that the files in [the manifest](../app/manifest.json) are directly under `weights/`.

| Files or prefixes | Role |
| --- | --- |
| `arm2`, `arm3`, `tune6` | Multi-scale segmentation and legacy supplementary mask |
| `exp27`, `exp44_ce` | Residual and forensic features |
| Six heads beginning with `exp41`, `exp42` or `exp50` | Two groups of three local checks |
| `head`, `spatial` | Map fusion |
| `screen.npz`, `blockgate.npz` | Image screening and selection of local checks |
| `visual.safetensors`, `regions.npz` | Visual heads and candidate-ranking trees |

### Optional review weights

The blue review box uses `weights/review.safetensors` in addition to the 17 files above. A missing file disables review. A checksum mismatch stops initialization. Legacy mode skips this head.

If you already have the verified research checkpoints `M292.pt` and `M293.pt`, run `python tools/export_review.py <checkpoint-directory>`. The [exporter](../tools/export_review.py) checks the source hashes, seeds and 14-epoch histories. It exports only the heads and refuses to overwrite an existing output. Check the expected hash in [assets.py](../app/assets.py).

### Upstream resources

Follow the terms of each upstream project. Store the following files in `external/`, or set `TRACEVIEW_EXTERNAL` to their directory. Keep the source archive intact.

| Local filename | Pinned resource |
| --- | --- |
| `src.zip` | [FUSED source](https://codeload.github.com/AntonNuzhdin/FUSED/zip/e8580ebad33decf0787a96133af4fafee640e024) |
| `fused_opensdi.pth` | [OpenSDID detection and localization weights](https://huggingface.co/aonuzhdin/FUSED/resolve/6caca246edb2ed0a8dbac16bc4d5150fa77e9bc1/fused_opensdi.pth) |
| `model.safetensors` | [ConvNeXt-XXL encoder](https://huggingface.co/timm/convnext_xxlarge.clip_laion2b_soup/resolve/f25f8c3fd36fa4dc604e47abbd204d815e50a0b9/model.safetensors) |
| `dinov2_vits14_pretrain.pth` | [DINOv2 ViT-S/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) |
| `maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth` | [TorchVision Mask R-CNN](https://download.pytorch.org/models/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth) |

Run `python app/assets.py` before starting the server. If a checksum fails, verify the file version, name and download integrity.

The development environment used Python 3.10, torch 2.12.0.dev20260408+cu128, torchvision 0.27.0.dev20260407+cu128, Pillow 10.4.0, timm 1.0.24 and safetensors 0.6.2. Other combinations have not been fully validated.

## Localization

The comparison uses 341 SDXL-FR edited images, including 85 whose edits cover less than 1% of the image. Mirrored verification was off. Each source ID and its recompressions stayed in one fold. F1 is the mean of per-image foreground scores on the 384 × 384 grid. A complete miss means that the predicted region and ground truth share no pixels, including empty predictions.

| Strategy | Native F1 | Small edits | Misses | JPEG90 F1 | Small edits | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Context ranking (Exp124) | .5383 | .2974 | 27 | .5375 | .3028 | 29 |
| Wide union | .5411 | .3055 | 24 | .5380 | .3064 | 26 |
| Always tighten after entry | .5924 | .4402 | 45 | .5881 | .4350 | 46 |
| Conditional tightening | .5807 | .3981 | 27 | .5801 | .3965 | 28 |

In [select](../app/regions.py), the best score must exceed 0.25 to enter candidate selection. For a tight contour, the score must reach 0.35, beat the strongest distinct rival by at least 0.15 and have high-response support on at least 10% of the contour. Distinct rivals have Dice below 0.1 with the leading candidate. High-response pixels have fusion logits above 2.

The tight layer has 0.6697 pooled pixel recall on native inputs, compared with 0.7109 for the wider layer. Model selection used these data, the deployed rankers were refitted, and upstream COCO pretraining may overlap the image source. Interpret these results as development estimates.

## Calibration

The image screen distinguishes SDXL-FR edits from their corresponding originals. There are 1,364 records from 341 source IDs, two labels and two encodings. For each outer fold, the Platt calibrator was trained on inner out-of-fold screen scores from the remaining IDs. The deployed calibrator was fitted on the full set of out-of-fold scores.

`p = sigmoid(1.03114853 × s − 1.13182477)` maps the screening cutoff `s > 0` to approximately `p > 0.2438`. The assumed edit prevalence is 50%. See [calibration.json](../app/calibration.json) for full precision.

| Lower is better | Plain sigmoid | Calibrated |
| --- | ---: | ---: |
| Brier score | .03390 | .02937 |
| Log loss | .15230 | .13013 |
| Expected calibration error, 10 equal-width bins | 4.44% | 0.93% |

A different editing tool, compression history or prevalence can change calibration. These averages do not bound the error on an individual image.

## Review experiment

Exp292 used a frozen DINOv2 backbone, 768 training IDs and two heads trained for 14 epochs each. The control ranked edited cells against the corresponding original. The alternative also used unchanged positions in another edit and high-scoring background and original regions. Each variant raised six alarms on 348 calibration originals, using separate thresholds.

At inference, the model processes one 392 × 392 RGB input. It averages the two 28 × 28 logit maps. The average of the four highest cells must exceed 2.1545472145080566. The highest cell sets the center of one 64 × 64 window, clipped to the image. Inputs with a side shorter than 64 pixels skip this step.

A hit requires both an alert and at least 1,024 edited pixels in that predicted window. Very small edits can therefore be impossible to count as hits. Averaging equally over the 341- and 406-ID partitions and the native and JPEG83 conditions, hits rose from 30.95% to 41.11%. The paired 95% interval for the gain was +7.67 to +12.76 percentage points. False alarms on originals also rose, from 2.42% to 3.61%, with a paired difference interval of +0.14 to +2.31 points. The product keeps this output separate.

A later candidate added a color check on an internal VGG-based texture task. In a 406-ID confirmation, hits increased from 53 to 162 on native images and stayed at 65 after JPEG88 re-encoding. The requirement for improvement in both conditions failed. No claim is made for unseen commercial editing models.
