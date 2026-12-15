---
title: Leaf micro-CT Scan Segmentation Web-Application
emoji: 🌿
colorFrom: green
colorTo: green
sdk: gradio
sdk_version: "6.11.0"
app_file: app.py
pinned: true
license: mit
short_description: Segment leaf X-ray micro-CT scans into tissue types
tags:
  - plant-phenotyping
  - leaf-anatomy
  - micro-ct
  - image-segmentation
  - agriculture
---

# Leaf micro-CT Scan Segmentation Web-Application

![License](https://img.shields.io/badge/License-MIT-blue.svg)
![Open Source](https://img.shields.io/badge/Open%20Source-Yes-brightgreen.svg)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Platform](https://img.shields.io/badge/Platform-Gradio%20%7C%20Colab-orange.svg)](https://gradio.app/)
![Science](https://img.shields.io/badge/Science-Plant%20Phenomics-green.svg)
![Research](https://img.shields.io/badge/Research-USDA--ARS-navy.svg)

Web application for automatic leaf micro-CT scan segmentation with transformer-based models. Choose the **5 Classes** tab to segment Background, Epidermis, Vascular Region, Mesophyll, and Air Space using one of four models, or the **7 Classes** tab to use a separately trained **Mask2Former (Swin-B)** model. The seven-class model separates Vascular Region into **Bundle Sheath** and **Vascular Tissue**, and Mesophyll into **Palisade Mesophyll** and **Spongy Mesophyll**, while retaining Background, Epidermis, and Air Space.

📖 **[User Manual](./MANUAL.md)** — full step-by-step guide for all deployment options, outputs, and troubleshooting.

## How to Run

### Option 1 — HuggingFace Spaces (CPU)
Visit the live app — no setup required:
[https://huggingface.co/spaces/WorasitSangjan/Leaf-CT-Segmentation](https://huggingface.co/spaces/WorasitSangjan/Leaf-CT-Segmentation)

### Option 2 — Google Colab (GPU, recommended)
Run on a free T4 GPU:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/WorasitSangjan/WebApp-Leaf-microCT-Segmentation/blob/main/run_colab.ipynb)

1. Click the "Open in Colab" button above 
2. In the Google Colab notebook, set runtime to **T4 GPU** (Runtime → Change runtime type)
3. Click **Run All**
4. Click the `gradio.live` link that appears

### Option 3 — Run Locally (Python 3.10+)

For users who prefer to run the application on their own computers instead of the cloud, follow these detailed steps using your computer's **Terminal** (Mac/Linux) or **Command Prompt / PowerShell** (Windows).

**Prerequisites:**
- Ensure you have **Python 3.10 or newer** installed ([Download Python](https://www.python.org/downloads/)). Python 3.11 is recommended.
  - Check your version with `python3 --version` (Mac/Linux) or `python --version` (Windows).
  - **Mac users:** macOS comes with Python 3.9, which is too old. If you see `Python 3.9.x`, install Python 3.11 from [python.org](https://www.python.org/downloads/), then use `python3.11` instead of `python3` in step 2.
- About **5 GB of free disk space** (PyTorch and its libraries are large) and **8 GB of RAM** recommended.
- **A GPU is optional.** The app runs on a normal CPU (slower). On Apple Silicon Macs (M1 and newer) it uses the Mac's GPU automatically. On Windows, the standard install is CPU-only; to use an NVIDIA GPU, install the CUDA version of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) before step 3.
- An internet connection the first time you run a model (the app downloads it from Hugging Face).
- Ensure you have **Git** installed ([Download Git](https://git-scm.com/downloads)). *(Alternatively, you can click "Code" > "Download ZIP" at the top of this page and extract it).*

**For faster processing (recommended hardware):**

| Hardware | Speed | Notes |
|---|---|---|
| NVIDIA GPU (Windows/Linux) | Fastest | About 2 to 21 s per slice on a T4 GPU, depending on image size and model. Install the CUDA version of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) before step 3. A GPU with 8 GB of memory or more is recommended. |
| Apple Silicon Mac (M1 or newer) | Fast | The app uses the Mac's GPU automatically. No extra setup. |
| CPU only (any computer) | Slow | Works, but a single slice can take a few minutes. Fine for trying the app; use a GPU or Google Colab (Option 2) for many slices or stacks. |

No GPU? **Google Colab (Option 2)** gives you a free T4 GPU in the browser.

**Do I need to set anything up for my GPU?**
- **Apple Silicon Mac:** No. Use a Python built for Apple Silicon (the python.org installer is).
- **NVIDIA GPU on Linux:** No. Just keep your NVIDIA driver up to date.
- **NVIDIA GPU on Windows:** Yes, one extra command. After step 2, install the GPU version of PyTorch with the command that [pytorch.org](https://pytorch.org/get-started/locally/) gives you (choose *Pip*, *Windows* and a *CUDA* version), then continue with step 3. Keep your NVIDIA driver up to date; you do not need to install the CUDA Toolkit separately.

To check what the app is using, look at the terminal after your first **Run Segmentation**: it prints `loaded on cuda` (NVIDIA GPU), `loaded on mps` (Apple Silicon GPU) or `loaded on cpu`.

**Step-by-step Instructions:**

**1. Download the repository**
Open your Terminal or Command Prompt and run the following commands:
```bash
# Optional: Move to your Desktop first so the resulting folder is easy to find
cd Desktop

# Download the repository
git clone https://github.com/WorasitSangjan/WebApp-Leaf-microCT-Segmentation.git
cd WebApp-Leaf-microCT-Segmentation
```

> **Only if you downloaded the ZIP instead of using `git clone`:** unzip it, then move into the unzipped folder. GitHub adds `-main` to its name:
> ```bash
> cd WebApp-Leaf-microCT-Segmentation-main
> ```

**2. Create an isolated Python environment**
This prevents dependency conflicts with other Python software on your computer:
```bash
# On Mac/Linux:
python3 -m venv venv
source venv/bin/activate

# On Windows:
python -m venv venv
venv\Scripts\activate
```

Then check that the environment uses Python 3.10 or newer:
```bash
python --version
```

> **Seeing Python 3.9 or older?** Delete the environment and create it again with a newer Python, for example Python 3.11:
> ```bash
> # Mac/Linux
> rm -rf venv
> python3.11 -m venv venv
> source venv/bin/activate
>
> # Windows (Command Prompt)
> rmdir /s /q venv
> py -3.11 -m venv venv
> venv\Scripts\activate
> ```
> If `pip install` in step 3 says `No matching distribution found for gradio==6.11.0`, this is the cause.

**3. Install requirements**
With the environment activated, download the necessary packages:
```bash
pip install -r requirements.txt
```

**4. Start the application**
Run the main script to start the web server:
```bash
python app.py
```

**5. Open the app**
Once the terminal says `Running on local URL:  http://127.0.0.1:7860`, open your web browser (Chrome, Firefox, Safari, Edge) and go to that address. The first time you click **Run Segmentation**, the app downloads the selected model (a few hundred MB), so the first run takes longer.

> **To stop the application:** Go back to your terminal window and press `Ctrl + C`.

## Features
- **Single Image** — upload a PNG/JPG/TIF and run segmentation
- **Stack Image** — upload a multi-page TIFF stack, process all slices, and export volume statistics
- **Segmentation tabs and model selector** — choose among four models in **5 Classes**, or use the separately trained Mask2Former (Swin-B) model in **7 Classes** (see [Models](#models)); the selected model's weights download once on first use and are then cached

## Output
| Output | Description |
|---|---|
| Class Label Mask | Grayscale mask with class indices |
| Color Mask | Per-class color visualization |
| Overlay | Mask blended on original image |
| Area Statistics (CSV) | Pixel count & percentage per class |
| Volume Statistics (CSV) | Voxel count & volume % across all slices (stack only) |
| Per-Slice Statistics (CSV) | Per-slice breakdown (stack only) |
| Full Stack TIFF | All slice masks as multi-page TIFF (stack only) |

## Tissue Classes

The app has two tabs, one per segmentation version.

**5 classes** (four models)

| Class | Color |
|---|---|
| Background | Black |
| Epidermis | Red |
| Vascular Region | Green |
| Mesophyll | Blue |
| Air Space | Yellow |

**7 classes** (Mask2Former, Swin-B)

| Class | Color |
|---|---|
| Background | Black |
| Epidermis | Red |
| Bundle Sheath | Orange |
| Vascular Tissue | Purple |
| Palisade Mesophyll | Green |
| Spongy Mesophyll | Blue |
| Air Space | Yellow |

The 7-class statistics table also reports a combined **Vein** row (Bundle Sheath + Vascular Tissue). The two vein classes are the hardest to tell apart, so the combined row is the more reliable number.

## Models

Choose a segmentation tab first, then select a model from its **Segmentation Model** list. The **5 Classes** tab offers the four models below, which share the same five output classes and differ in architecture, size, and speed/accuracy trade-offs. The **7 Classes** tab uses a separate Mask2Former (Swin-B) checkpoint with seven output classes. Both tabs use patch-based inference.

**5-class models**

| Model | Architecture | Backbone | Weights file | Approx. size |
|---|---|---|---|---|
| EoMT (DINOv3 ViT-L) | Encoder-only Mask Transformer | DINOv3 ViT-L/16 | `EoMT_DinoV3.pth` | ~3.5 GB |
| Mask2Former (Swin-B) | Mask2Former | Swin-Base | `Mask2Former_SwinB.pth` | ~1.6 GB |
| SegFormer-B4 | SegFormer | MiT-B4 | `Segformer_B4.pth` | ~490 MB |
| FPN (MiT-B4) | Feature Pyramid Network | MiT-B4 | `FPN_MiTB4.pth` | ~480 MB |

**7-class model**

This model predicts Background, Epidermis, Bundle Sheath, Vascular Tissue, Palisade Mesophyll, Spongy Mesophyll, and Air Space. Use it when you need separate labels for the vein tissues or the two mesophyll types.

| Model | Architecture | Backbone | Weights file | Approx. size |
|---|---|---|---|---|
| Mask2Former (Swin-B), 7 classes | Mask2Former | Swin-Base | `Mask2Former_SwinB_7class.pth` | ~430 MB |

It was trained with the datasets from [Leaf CT Hub](https://leafcthub.github.io/) as the base training data. On held-out leaves (not used in training) it reaches a mean IoU of 0.76. **Caution:** Bundle Sheath (IoU 0.62) and Vascular Tissue (0.52) are often confused with each other, so their separate accuracy is lower; counted together as one vein class (Bundle Sheath + Vascular Tissue) the IoU is 0.80, so use the combined **Vein** row for measurements. Each 320 × 320 patch is normalised separately, and 16/32-bit TIFF slices are rescaled to 8-bit automatically.

- **Weights repo**: [WorasitSangjan/Leaf-CT-Segmentation-Model](https://huggingface.co/WorasitSangjan/Leaf-CT-Segmentation-Model)
- Weights download lazily from the HuggingFace Hub the first time a model is selected, then are cached. The `.pth` files must be uploaded to the weights repo with the exact filenames above.

---

## Contact

- **Lead Author:** Worasit Sangjan - [worasitsangjan.github.io](https://worasitsangjan.github.io/)
- **Corresponding Author:** Devin A. Rippner - devin.rippner@usda.gov
