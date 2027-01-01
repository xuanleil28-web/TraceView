<p align="center">
  <img src="app/TraceView.png" alt="" width="76">
</p>
<h1 align="center">TraceView SDXL</h1>
<p align="center"><strong>Find regions worth checking for signs of AI editing in a single image.</strong><br>Local inference · Two mask layers · No reference photo required</p>
<p align="center">
  <a href="README.md">简体中文</a> · <strong>English</strong>
</p>
<p align="center">
  <a href="https://github.com/xuanleil28-web/TraceView/actions/workflows/checks.yml"><img alt="Source checks" src="https://github.com/xuanleil28-web/TraceView/actions/workflows/checks.yml/badge.svg?branch=main"></a>
  <a href="CHANGELOG.md"><img alt="Version 1.5.0" src="https://img.shields.io/badge/version-1.5.0-096959"></a>
  <a href="docs/guide.en.md"><img alt="Python 3.10 and CUDA" src="https://img.shields.io/badge/Python_3.10-CUDA-315b7d"></a>
</p>

![The input shows three doughnuts. TraceView highlights the right-hand doughnut in red, with a thin yellow fringe and a blue review box near the lower edge.](docs/images/traceview-en.jpg)

**Which doughnut would you inspect?** The left panel shows the image TraceView received. The right panel overlays its predictions on the same image. Red marks the core region, yellow extends the search area, and the blue box points to a detail worth inspecting. Percentages measure image area.

**[Interactive example file](docs/TraceView-demo.html)** · [Quick start](#quick-start) · [Results](#results) · [How it works](#how-it-works) · [Model inventory](docs/guide.en.md)

> [!TIP]
> Open the example file above, select **Download raw file** on GitHub, then open the downloaded HTML in a browser. Switch languages, toggle layers, adjust opacity, and inspect prediction fields. This offline replay contains one saved prediction. It cannot analyze new images.

<sub>Recorded with v1.5.0 on [TGIF](https://github.com/IDLabMedia/tgif-dataset) SDXL-FR development example 109798. Only model predictions are shown. [Image credits and license](docs/images/README.md)</sub>

## Quick start

| Goal | Requirements | Start here |
| --- | --- | --- |
| Explore a real result | Web browser | Download [TraceView-demo.html](docs/TraceView-demo.html) |
| Read the code and run basic checks | Python 3.10 | Clone the repository and run the commands below |
| Analyze your own image | Project weights, upstream assets and an NVIDIA CUDA environment | [Prepare the models](docs/guide.en.md) and follow the setup below |

**Project-trained weights are not publicly available.** This repository includes inference code, configuration, checksums, tests and evaluation notes. The upstream models alone are insufficient for inference.

```bash
git clone https://github.com/xuanleil28-web/TraceView.git
cd TraceView
python -m unittest discover -s tests -v
```

Basic checks run without a GPU or model weights. Tests that require missing inference dependencies are skipped.

<details>
<summary><strong>Already have the project weights? Set up local inference on Windows</strong></summary>

The development machine used Windows, Python 3.10 and an RTX 5060 Laptop GPU with 8 GB of VRAM. Full inference requires CUDA. Place project files under `weights/` and upstream resources under `external/` following the [model inventory](docs/guide.en.md).

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

In the activated environment, install CUDA builds of PyTorch and torchvision compatible with your driver using the [PyTorch installation guide](https://pytorch.org/get-started/locally/). Then run the following commands.

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
python app/assets.py
python app/server.py
```

Confirm that the CUDA check prints `True` and the assets pass verification. The local browser UI is in Chinese. Wait for **可以检测** (ready) and choose **选择图片** (select image). For subsequent launches, double-click `TraceView.cmd`. The launcher prefers the local environment and can reuse a sibling `TraceView-release` environment and external assets.

To use the v1.1 pipeline, stop the service and run `.\TraceView.cmd legacy`. [Legacy source](https://github.com/xuanleil28-web/TraceView/tree/v1.1.0)

</details>

## Reading a result

Choose, drop or paste a single image. TraceView processes single-frame PNG, JPEG, WebP and BMP files up to 25 MB on your computer.

| Display | Interpretation |
| --- | --- |
| **Image score** | The screening score is calibrated on a 50/50 mix of original and SDXL-edited images. The alert threshold is about 24.4%. Estimates may drift when the mix changes. [Calibration](docs/guide.en.md#calibration) |
| **Verdict** | Both checks positive suggests an edit. A disagreement calls for review. Two negative checks can still miss an edit. |
| **Red and yellow** | Start with the red core, then toggle the yellow fringe to widen the search. Hold **看原图** to hide the overlays. |
| **Blue review box** | The optional Exp292-M head proposes a 64 × 64 pixel window on the first input. If its score exceeds the threshold, the box can be displayed. It has no vote in the verdict. |
| **Mirror check** | **增强复核** runs the full input through the model after a horizontal flip. Compare the aligned masks or keep only their intersection. Small edits may disappear. The first-pass probability and blue box stay unchanged. |

Saving creates a folder in `app/outputs/` containing the current preview `overlay.png`, two 384 × 384 binary masks `core.png` and `extra.png`, and `result.json`. The union of the masks gives the wider region. The box in `review.window_xywh` uses pixels of the orientation-corrected image, measured from the top left. Review image content, filenames and device details before sharing exports.

## Results

These are **five-fold SDXL-FR development results** on 341 source IDs. Each ID has an original image and a fully regenerated edit. All versions of an ID stayed in the same fold. JPEG90 is a re-encoding of the same images.

| Metric | As supplied | JPEG90 |
| --- | ---: | ---: |
| Edited images flagged by the screen | 330 / 341 | 333 / 341 |
| Originals falsely flagged | 15 / 341 | 17 / 341 |
| Mean core F1 | 0.5807 | 0.5801 |
| Mean F1 on small edits (< 1% of the image, 85 cases) | 0.3981 | 0.3965 |
| Pixel recall of the wider mask | 71.09% | 69.73% |

**Why ship a lower mean F1?** Always tightening the mask to the top candidate yielded 0.5924 mean F1 but missed the edited region entirely in 45 images. Conditional tightening yielded 0.5807 and reduced complete misses to 27. TraceView also keeps the wider mask for manual inspection. [Ablation results](docs/guide.en.md#localization)

> [!IMPORTANT]
> Image counts refer to screening alone. F1 is averaged per image, whereas recall pools pixels. The development set informed model selection and the deployed models were refitted. These figures cannot establish accuracy on unseen generators or authenticate a photo.
>
> A later candidate increased window hits from 53/406 to 162/406 on an internal neural texture task. At JPEG88, both versions scored 65/406. It failed the requirement to improve in both conditions and was left out. [Review experiment](docs/guide.en.md#review-experiment)

## How it works

```mermaid
flowchart TD
    A[Single RGB image] --> B[Segmentation and forensic features]
    A --> C[Object proposals and visual features]
    A --> D[Optional review head]
    B --> E[Image and local checks]
    B --> F[Six-map fusion]
    E -->|Screening score| F
    C --> G[Candidate ranking and selection]
    F --> G
    E --> H[Verdict]
    G --> I[Core and wider masks]
    D --> J[Review box]
```

1. **Screen the image.** The [inference engine](app/engine.py) computes 18 statistics from three response maps. A second path selects a local check based on image features. Both checks inform the verdict.
2. **Rank candidate regions.** Six maps are fused on a 128 × 128 grid. Mask R-CNN supplies up to 25 proposals. DINOv2 extracts visual features at 448 and 672 pixels. Two ExtraTrees regressors score each candidate. [Region selection](app/regions.py)
3. **Choose the contour.** Tightening requires a high score, a clear lead over rivals and enough supporting pixels. Ambiguous cases keep a wider region or fall back to the base mask. The [optional review head](app/review.py) supplies only the blue box.

## License and acknowledgments

Original code uses the [MIT + NO CLAUDE License 1.0](LICENSE) (`LicenseRef-MITNC-1.0`), which includes an entity-specific restriction. The example image and its visual adaptations use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Third-party models, datasets and code retain their own terms.

Thanks to [TGIF](https://github.com/IDLabMedia/tgif-dataset), [FUSED](https://github.com/AntonNuzhdin/FUSED), [DINOv2](https://github.com/facebookresearch/dinov2), [TorchVision](https://github.com/pytorch/vision), [timm](https://github.com/huggingface/pytorch-image-models) and [PyTorch](https://pytorch.org/).

[Changelog (Chinese)](CHANGELOG.md) · [Report an issue](https://github.com/xuanleil28-web/TraceView/issues) · [简体中文](README.md)
