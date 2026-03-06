# Real-time 2-D Object Recognition

CS 5330 - Pattern Recognition and Computer Vision (Project 3)

**Authors:** Sourav Das, Joseph Defendre  
**Date:** February 2026

A complete real-time 2-D object recognition system for webcam and still-image input. The pipeline performs thresholding, morphology, connected-components segmentation, feature extraction, and two classification modes:

- Hand-crafted feature nearest-neighbor classification
- CNN embedding nearest-neighbor classification (ResNet18 ONNX)

## Table of Contents

1. [Project Overview](#project-overview)
2. [Tech Stack](#tech-stack)
3. [How the System Works](#how-the-system-works)
4. [Repository Structure](#repository-structure)
5. [Prerequisites](#prerequisites)
6. [Build](#build)
7. [Run](#run)
8. [Controls](#controls)
9. [Training and Database Workflow](#training-and-database-workflow)
10. [Data Formats](#data-formats)
11. [Results and Evaluation](#results-and-evaluation)
12. [Screenshots](#screenshots)
13. [Troubleshooting](#troubleshooting)
14. [Acknowledgments](#acknowledgments)
15. [License](#license)

## Project Overview

This project implements an interactive object-recognition application with:

- Real-time webcam mode and static image mode
- Custom thresholding using ISODATA + manual binary conversion
- Morphological cleanup (open + close)
- Two-pass connected-components with union-find (from scratch)
- Rotation-aware shape features (percent filled, aspect ratio, Hu moments)
- Hand-crafted feature classification using scaled Euclidean distance
- CNN embedding classification using ResNet18 ONNX + SSD distance
- In-app data collection for both feature and embedding databases
- GUI control panel for mode switching, label input, DB updates, and status

## Tech Stack

| Area | Technology |
|---|---|
| Language | C++17 |
| Build | Make |
| Computer Vision / DNN | OpenCV 4 (`core`, `imgproc`, `highgui`, `videoio`, `dnn`) |
| Model | `resnet18-v2-7.onnx` |
| Data Storage | CSV (`data/object_db.csv`, `data/embedding_db.csv`) |
| Utility Script | Python (`embedding.py`, optional/reference) |

## How the System Works

### Pipeline

1. Acquire frame (`webcam`) or load static image.
2. Build threshold source from grayscale + saturation cues.
3. Estimate threshold using ISODATA clustering.
4. Produce binary mask with custom pixel-wise thresholding.
5. Clean mask via morphology (open then close).
6. Segment regions using two-pass connected components + union-find.
7. Filter small regions (`minArea = 500`).
8. Compute per-region features:
   - principal orientation (`theta`)
   - oriented bounding box extents
   - `percentFilled`
   - `aspectRatio`
   - 7 log-transformed Hu moments
9. Choose a primary region for classification/training.
10. Classify using either:
    - feature mode (`c`): nearest neighbor with scaled Euclidean distance
    - embedding mode (`e`): 512-D embedding + SSD nearest neighbor

### Core source modules

| Module | Responsibility |
|---|---|
| `src/thresholding.cpp` | Threshold source, ISODATA, custom thresholding |
| `src/morphology.cpp` | Binary cleanup |
| `src/segmentation.cpp` | Two-pass connected components + filtering |
| `src/features.cpp` | Feature extraction + overlays |
| `src/classifier.cpp` | Feature DB I/O + nearest-neighbor classifier |
| `src/embedding.cpp` | Embedding DB I/O + embedding classifier |
| `src/main.cpp` | App loop, display modes, GUI, keyboard controls |
| `utilities.cpp` | Embedding preprocess + DNN forward helper |

## Repository Structure

```text
.
├── src/                  # C++ implementation files
├── include/              # Header files
├── data/                 # CSV training databases
├── assets/               # Screenshots and generated outputs
├── Proj03Examples/       # Provided test/example images
├── resnet18-v2-7.onnx    # CNN model for embedding mode
├── Makefile              # Build rules
├── report.html           # Project report (HTML)
├── report.pdf            # Project report (PDF)
└── README.md
```

## Prerequisites

- macOS or Linux
- `clang++` or `g++` with C++17 support
- OpenCV 4 with pkg-config metadata (`opencv4`)
- `make`
- `resnet18-v2-7.onnx` present in project root

### Install dependencies (examples)

**macOS (Homebrew):**

```bash
brew install opencv pkg-config
```

**Ubuntu/Debian:**

```bash
sudo apt update
sudo apt install -y build-essential pkg-config libopencv-dev
```

## Build

From project root:

```bash
make
```

Build output:

- executable: `./objrec`
- object files: `build/*.o`

Clean build artifacts:

```bash
make clean
```

## Run

### Webcam mode

```bash
./objrec
```

### Static image mode

```bash
./objrec Proj03Examples/img2P3.png
```

Application windows:

- `Object Recognition` (main visualization)
- `OR Control Panel` (GUI controls)

## Controls

### Keyboard

| Key | Action |
|---|---|
| `o` | Original image |
| `t` | Thresholded image |
| `m` | Morphologically cleaned image |
| `r` | Region map (colored) |
| `f` | Feature overlays (axis + oriented box) |
| `c` | Hand-crafted feature classification |
| `e` | CNN embedding classification |
| `n` | Add primary region to feature DB |
| `N` | Add primary region to embedding DB |
| `i` | Toggle label input mode |
| `x` | Clear typed label |
| `u` | Reload both DBs from CSV |
| `s` | Save screenshot to `assets/` |
| `q` | Quit |

### Control panel actions

- Mode buttons: `Original`, `Threshold`, `Morphed`, `Regions`, `Features`, `Classify`, `Embedding`
- Label entry: `Toggle Input`, type label, press Enter
- DB actions: `Add to Feature DB`, `Add to Embedding DB`, `Reload DB from CSV`
- Utility actions: `Save Screenshot`, `Clear Label`, `Quit`
- Live status: active mode, detected region count, DB label counts

## Training and Database Workflow

### Feature database (`data/object_db.csv`)

1. Run app (`./objrec` or `./objrec <image>`).
2. Ensure your object is segmented cleanly (`m`, `r`, or `f` modes help verify).
3. Enter a label (`i` key or `Toggle Input` in GUI).
4. Press `n` or click `Add to Feature DB`.
5. Entry is appended and available immediately.

### Embedding database (`data/embedding_db.csv`)

1. Ensure model file `resnet18-v2-7.onnx` exists.
2. Enter label as above.
3. Press `N` or click `Add to Embedding DB`.
4. Entry is appended and used by embedding mode (`e`).

## Data Formats

### Feature DB row format

```text
label,percentFilled,aspectRatio,hu0,hu1,hu2,hu3,hu4,hu5,hu6
```

Example:

```text
set_square,0.314841,1.3476,0.392564,1.25312,2.375,1.63449,3.66439,2.37856,4.11975
```

### Embedding DB row format

```text
label,e0,e1,e2,...,e511
```

Each row stores one label and a full embedding vector.

## Results and Evaluation

### Task 7 (hand-crafted classifier)

- 5-class confusion-matrix evaluation (`keyboard`, `hairdryer`, `bottle`, `ironbox`, `kettlebell`)
- Reported accuracy: **100.0% (17/17)**

### Task 9 (feature vs embedding comparison)

On the report's 5-class holdout split:

- Hand-crafted features: **100.0% (12/12)**
- CNN embeddings: **83.3% (10/12)**

Demo video: https://youtu.be/lbXP6ihaBhQ

## Screenshots

### GUI + pipeline stages

| Control Panel | Thresholding |
|---|---|
| ![Control Panel](assets/gui_control_panel.png) | ![Threshold](assets/img1P3_threshold.png) |

| Morphology | Region Map |
|---|---|
| ![Morphed](assets/img1P3_cleaned.png) | ![Regions](assets/img1P3_regions.png) |

| Features | Feature Classification |
|---|---|
| ![Features](assets/img1P3_features.png) | ![Classify](assets/img1P3_classify.png) |

| Embedding Classification | Demo Preview |
|---|---|
| ![Embedding](assets/task9_embedding.png) | ![Video Thumbnail](assets/task8_video_thumbnail.png) |

### Additional classification examples

| Keyboard | Hairdryer |
|---|---|
| ![Keyboard](assets/task7_keyboard_classify.png) | ![Hairdryer](assets/task7_hairdryer_classify.png) |

| Bottle | Ironbox |
|---|---|
| ![Bottle](assets/task7_bottle_classify.png) | ![Ironbox](assets/task7_ironbox_classify_alt2.png) |

| Kettlebell | Extension Sample |
|---|---|
| ![Kettlebell](assets/task7_kettlebell_classify.png) | ![EXT 13 Feature](assets/EXT_13_feature_recog.png) |

## Troubleshooting

- `pkg-config --cflags --libs opencv4` fails:
  - OpenCV pkg-config metadata is missing from your environment.
- Webcam does not open:
  - Check camera permissions and ensure no other app is using camera index `0`.
- Embedding mode shows no prediction:
  - Verify `resnet18-v2-7.onnx` exists and loads correctly.
  - Ensure at least one embedding sample exists in `data/embedding_db.csv`.
- No regions detected:
  - Improve object/background contrast and lighting.
  - Try switching scene/background to improve threshold separation.

## Acknowledgments

- CS 5330 course materials and project specification
- OpenCV documentation: https://docs.opencv.org/
- Provided utility pipeline (`utilities.cpp`) and reference script (`embedding.py`)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for full text.
