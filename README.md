# MTL-XMPIQA 🔍

**MTL-XMPIQA: Multitask Learning for Explainable Macro Photography Image Quality Assessment**

[Jiashuo Chang](https://github.com/SJHPCJS)<sup>1</sup>, Zhengyi Li<sup>2</sup>, Hui Men<sup>3,*</sup>, Hanhe Lin<sup>4</sup>

<sup>1</sup> College of Computing and Data Science, Nanyang Technological University, Singapore.<br>
<sup>2</sup> Information Hub, Hong Kong University of Science and Technology (Guangzhou), China.<br>
<sup>3</sup> School of Software, Dalian University of Foreign Languages, China.<br>
<sup>4</sup> Faculty of Science, Engineering, and Business, University of Dundee, United Kingdom.

<sup>*</sup> Corresponding author: [huimen1217@gmail.com](mailto:huimen1217@gmail.com).

Official PyTorch implementation of MTL-XMPIQA, including the model, five-fold pretrained weights, and single-image inference.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)

[Overview](#overview) · [Pretrained Models](#pretrained-models) · [Quick Start](#usage) · [Dataset](#dataset)

## Overview

MTL-XMPIQA jointly predicts perceptual quality and structured distortion attributes for macro photographs. A shared ResNet-50 backbone supports MOS prediction, distortion presence, spatial location, cell-level severity, and a quality degradation map. The predictions are converted into readable reports describing which distortions occur, where they occur, and how severe they are.

## Installation

The code has been tested with Python 3.11 and PyTorch 2.5.1. Clone the repository with Git LFS and install the dependencies:

```bash
git lfs install
git clone https://github.com/Future-IQA/MTL-XMPIQA.git
cd MTL-XMPIQA
git lfs pull
pip install -r requirements.txt
```

## Pretrained Models

The five-fold checkpoints are provided in `weights/fold0.pth` through `weights/fold4.pth`. Each checkpoint includes its fold-specific distortion presence thresholds.

**Fold 0 is the default inference model**, selected by the highest saved validation composite score. Select a different checkpoint with `--weights`.

## Usage

**Quick start 🚀** — assess a single image and export its quality report and maps:

```bash
python inference.py --image path/to/image.jpg --output prediction.json --map-dir maps
```

CUDA is used when available. To run on CPU with another fold:

```bash
python inference.py --image path/to/image.jpg --weights weights/fold1.pth --device cpu --output prediction.json --map-dir maps
```

### Outputs

- `prediction.json`: MOS, distortion probabilities, selected cells, severity levels, and degradation maps.
- `prediction.txt`: a readable quality and distortion report.
- `maps/`: raw maps (`.npy`), grayscale maps, heatmaps, and overlays, including the 3 x 3 representation.

MOS is returned on both the 0-1 and 0-100 scales; higher values indicate better quality. The five distortion categories are underexposure, overexposure, out of focus, motion blur, and noise and artifact.

Distortion reports use the stored presence thresholds and a position threshold of 0.5. Cells are grouped by type and severity using the MMP-2K position vocabulary. Complete outer rows or columns are merged; more than four remaining location items are summarized as `entire image`. The original cell predictions are retained in JSON.

Map displays use per-image min-max normalization and 40% overlay opacity. Raw map values are retained in the `.npy` files.

Example readable report:

```text
MOS: 66.3
The image is good in quality.
There is mild overexposure in the center left, center, center right, and bottom right.
There is mild noise and artifact across the entire image.
There is medium noise and artifact in the bottom right.
```

## Dataset

MMP-2K contains 2,000 macro photographs with subjective quality scores and structured distortion annotations. Dataset downloads and annotation details are available in the [MMP-2K repository](https://github.com/Future-IQA/MMP-2k).
