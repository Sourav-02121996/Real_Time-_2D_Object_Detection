# Project 3: Real-time 2-D Object Recognition

**CS 5330 - Pattern Recognition and Computer Vision**
**Authors:** Joseph Defendre, Sourav Das
**Date:** February 2026

## Overview

A complete 2D object recognition system that thresholds input images, cleans them with morphology, segments regions via connected components, extracts rotation/scale/translation-invariant features, trains a nearest-neighbor classifier, and includes CNN embedding-based classification using a pre-trained ResNet18 model.

## Build

```bash
make
```

Requires:
- clang++ with C++17 support
- OpenCV 4 (via pkg-config)
- resnet18-v2-7.onnx model file (provided)

## Usage

**Webcam mode:**
```bash
./objrec
```

**Static image mode:**
```bash
./objrec Proj03Examples/img2P3.png
```

## Controls

| Key | Action |
|-----|--------|
| `o` | Original image |
| `t` | Thresholded binary image |
| `m` | Morphologically cleaned image |
| `r` | Colored region map |
| `f` | Feature display (axis + oriented bounding box) |
| `c` | Classification using hand-crafted features |
| `e` | Classification using CNN embeddings |
| `n` | Train: add largest region to feature database |
| `N` | Train: add largest region to embedding database |
| `s` | Save screenshot to assets/ |
| `q` | Quit |

## From-Scratch Implementations

1. **Thresholding** (`src/thresholding.cpp`): ISODATA adaptive thresholding with custom pixel-by-pixel binary threshold (no cv::threshold)
2. **Connected Components** (`src/segmentation.cpp`): Two-pass algorithm with union-find (path compression + union by rank)

## Project Structure

```
src/              Source files
include/          Header files
data/             Training databases (CSV)
assets/           Screenshots
Proj03Examples/   Example images
utilities.cpp     Provided CNN helper functions
```
