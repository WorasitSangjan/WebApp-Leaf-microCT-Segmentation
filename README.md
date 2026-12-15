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

### Option 3 — Run on Your Own Computer (double-click)

**What you need:** an **Apple silicon Mac** (M1 or newer) or a **64-bit Windows PC**, an internet connection for the first setup, and about **6 GB of free disk space**. *An M-chip Mac or an NVIDIA GPU on Windows makes the app faster, and setup uses them automatically.*

**1. Download the app:** [⬇️ **Download the ZIP**](https://github.com/WorasitSangjan/WebApp-Leaf-microCT-Segmentation/archive/refs/heads/main.zip). On Mac, double-click the ZIP. On Windows, right-click the ZIP and choose **Extract All**.

**2. Double-click the launcher** in the unzipped folder:

| Computer | Double-click |
| --- | --- |
| Mac (M1 or newer) | `start_mac.command` |
| Windows | `start_windows.bat` |

**3. Choose Install** when asked. The first time, the launcher downloads Python and the libraries into the app folder. This takes a few minutes.

- *Mac says it can't open the file?* Open **System Settings** > **Privacy & Security**, scroll down and click **Open Anyway** ([Apple's help page](https://support.apple.com/en-us/102445)).
- *Windows shows "Windows protected your PC"?* Click **More info** > **Run anyway**.

**4. Use the app.** It opens in your web browser. Keep the launcher window open while you work, and close it to stop the app. The first time you click **Run Segmentation**, the app downloads the model (about 1.7 GB), so that run takes a minute or two longer. Next time, just double-click the launcher again; it opens straight away.

> **To uninstall:** delete the app folder. Python, the libraries and the models are all inside it.

<details>
<summary><b>Linux, or setting up with the command line instead</b></summary>

**1. Install Python 3.11 (one time only)**
Copy and paste the commands for your computer into Terminal / Command Prompt.

```bash
# On Mac (it will ask for your Mac password; nothing shows while you type, which is normal):
cd ~/Downloads
curl -O https://www.python.org/ftp/python/3.11.9/python-3.11.9-macos11.pkg
sudo installer -pkg python-3.11.9-macos11.pkg -target /

# On Windows:
winget install -e --id Python.Python.3.11

# On Linux (Ubuntu/Debian):
sudo apt install -y python3 python3-venv
```
Then **close and reopen** your Terminal / Command Prompt. *(Prefer clicking? Download the Python 3.11 installer from [python.org](https://www.python.org/downloads/) instead.)*

You also need **Git** ([Download Git](https://git-scm.com/downloads)). Mac users usually have it already. *(No Git? Click "Code" > "Download ZIP" at the top of this page instead.)*

**2. Download the repository**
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

**3. Create an isolated Python environment**
```bash
# On Mac:
python3.11 -m venv venv
source venv/bin/activate

# On Windows:
py -3.11 -m venv venv
venv\Scripts\activate

# On Linux:
python3 -m venv venv
source venv/bin/activate
```

**4. Install requirements**
With the environment activated, download the necessary packages:
```bash
pip install --no-cache-dir -r requirements.txt
```

**5. Start the application**
Run the main script to start the web server:
```bash
python app.py
```

**6. Open the app**
Once the terminal says `Running on local URL:  http://127.0.0.1:7860`, open your web browser (Chrome, Firefox, Safari, Edge) and go to that address. The first time you click **Run Segmentation**, the app downloads the selected model (about 1.7 GB for Mask2Former), so the first run takes a minute or two longer.

> **To stop the application:** Go back to your terminal window and press `Ctrl + C`.

</details>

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
