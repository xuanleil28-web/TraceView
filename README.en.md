<p align="center">
  <img src="app/TraceView.png" alt="" width="76">
</p>
<h1 align="center">TraceView SDXL</h1>
<p align="center"><strong>TraceView checks a photo for signs of local edits made with SDXL and highlights the areas to inspect.</strong><br>It runs on your computer and needs only the image you want to check.</p>
<p align="center">
  <a href="README.md">简体中文</a> · <strong>English</strong>
</p>
<p align="center">
  <a href="https://github.com/xuanleil28-web/TraceView/actions/workflows/checks.yml"><img alt="Source checks" src="https://github.com/xuanleil28-web/TraceView/actions/workflows/checks.yml/badge.svg?branch=main"></a>
  <a href="CHANGELOG.md"><img alt="Version 1.5.0" src="https://img.shields.io/badge/version-1.5.0-096959"></a>
  <a href="docs/guide.en.md"><img alt="Python 3.10 and CUDA" src="https://img.shields.io/badge/Python_3.10-CUDA-315b7d"></a>
</p>

![The input shows three doughnuts. TraceView highlights the right-hand doughnut in red, with a thin yellow fringe and a blue review box near the lower edge.](docs/images/traceview-en.jpg)

TraceView highlights the doughnut at the lower right of the input photo. Red covers most of the doughnut. Yellow hatching extends the mask along its edge. The percentages give each layer’s share of the image area. The blue box marks a detail for closer inspection.

**[Interactive example file](docs/TraceView-demo.html)** · [Quick start](#quick-start) · [Results](#results) · [How it works](#how-it-works) · [Model inventory](docs/guide.en.md)

> [!TIP]
> Click **Download raw file** on the example page and open the HTML file in a browser. Select **Input only** to hide the overlays, or toggle individual layers and adjust their opacity. The replay includes the recorded scores and works offline in English and Chinese. It cannot analyze new images.

<sub>Recorded with v1.5.0 on [TGIF](https://github.com/IDLabMedia/tgif-dataset) SDXL-FR development example 109798. Only model predictions are shown. [Image credits and license](docs/images/README.md)</sub>

## Quick start

| Goal | Requirements | Start here |
| --- | --- | --- |
| Explore a real result | Web browser | Download [TraceView-demo.html](docs/TraceView-demo.html) |
| Read the code and run basic checks | Python 3.10 | Clone the repository and run the commands below |
| Analyze your own image | Project weights, upstream assets and an NVIDIA CUDA environment | [Prepare the models](docs/guide.en.md) and follow the setup below |

**The trained TraceView weights are not public.** The upstream models alone cannot run the full detector. This repository includes the inference code, configuration files and model checksums. You can read the evaluation notes and run the basic tests without weights.

```bash
git clone https://github.com/xuanleil28-web/TraceView.git
cd TraceView
python -m unittest discover -s tests -v
```

Basic checks need no GPU or weights. The test runner skips cases that require packages you haven’t installed.

<details>
<summary><strong>Windows setup and launch (requires project weights)</strong></summary>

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
| **Verdict** | If both checks flag the image, TraceView reports a possible SDXL edit. If only one does, it recommends manual review. Both checks can miss small edits. |
| **Red and yellow** | Start with the red core, then toggle the yellow fringe to widen the search. Hold **看原图** to hide the overlays. |
| **Blue review box** | If you installed the optional Exp292-M head and its first-pass score exceeds the threshold, you can display a 64 × 64 pixel box for closer inspection. This score does not affect the verdict. |
| **Mirror check** | **增强复核** runs the full input through the model after a horizontal flip. Compare the aligned masks or keep only their intersection. Small edits may disappear. The first-pass probability and blue box stay unchanged. |

TraceView saves the preview (`overlay.png`), the detection record (`result.json`) and two 384 × 384 binary masks (`core.png` and `extra.png`) in a new folder under `app/outputs/`. Take the union of the two masks to recover the wider region. `review.window_xywh` gives the box position and size in pixels, measured from the top left of the orientation-corrected image. Check the photo, filename and device details before sharing exports.

## Results

These are **five-fold SDXL-FR development results** on 341 source IDs. Each ID has an original image and a fully regenerated edit. All versions of an ID stayed in the same fold. JPEG90 is a re-encoding of the same images.

| Metric | As supplied | JPEG90 |
| --- | ---: | ---: |
| Edited images flagged by the screen | 330 / 341 | 333 / 341 |
| Originals falsely flagged | 15 / 341 | 17 / 341 |
| Mean core F1 | 0.5807 | 0.5801 |
| Mean F1 on small edits (< 1% of the image, 85 cases) | 0.3981 | 0.3965 |
| Pixel recall of the wider mask | 71.09% | 69.73% |

Keeping only the highest-scoring object contour gave a mean F1 of 0.5924. In 45 of the 341 images, that contour missed the edit entirely. TraceView only tightens the mask when the scores and pixel predictions agree. Mean F1 fell to 0.5807, but complete misses dropped from 45 to 27. The yellow layer still lets you inspect a wider area. [Localization results](docs/guide.en.md#localization)

> [!IMPORTANT]
> Image counts refer to screening alone. F1 is averaged per image, whereas recall pools pixels. The development set informed model selection and the deployed models were refitted. These figures cannot establish accuracy on unseen generators or authenticate a photo.
>
> An internal experiment tested an extra color check on 406 images edited with neural texture synthesis. The review window hit the edited region in 162/406 images, up from 53/406. After JPEG88 recompression, both versions hit 65/406. The experiment required improvement in both conditions, so TraceView ships without this check. [Review experiment](docs/guide.en.md#review-experiment)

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

1. The [inference engine](app/engine.py) uses 18 statistics from three response maps to screen the image. It also selects a local check based on image features. Both results contribute to the verdict.
2. The model combines six prediction maps on a 128 × 128 grid to estimate the edited area. Mask R-CNN proposes up to 25 object contours. DINOv2 extracts visual features at 448 and 672 pixels. Two ExtraTrees regressors score each contour. [Region selection](app/regions.py)
3. The core mask keeps just the top contour if it scores at least 0.35, leads the best distinct rival by at least 0.15 and has at least 10% of its pixels in the high-response region. Otherwise, the model keeps a wider region or falls back to the base mask. A [separate review head](app/review.py) supplies the blue box.

## License and acknowledgments

Original code uses the [MIT + NO CLAUDE License 1.0](LICENSE) (`LicenseRef-MITNC-1.0`), which includes an entity-specific restriction. The example image and its visual adaptations use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Third-party models, datasets and code retain their own terms.

Thanks to [TGIF](https://github.com/IDLabMedia/tgif-dataset), [FUSED](https://github.com/AntonNuzhdin/FUSED), [DINOv2](https://github.com/facebookresearch/dinov2), [TorchVision](https://github.com/pytorch/vision), [timm](https://github.com/huggingface/pytorch-image-models) and [PyTorch](https://pytorch.org/).

[Changelog (Chinese)](CHANGELOG.md) · [Report an issue](https://github.com/xuanleil28-web/TraceView/issues) · [简体中文](README.md)
