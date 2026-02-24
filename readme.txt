================================================================================
                    CS 5330 - Pattern Recognition and Computer Vision
                    Project 3: Real-time 2-D Object Recognition
================================================================================

Name: Joseph Defendre, Sourav Das
Date: February 22 2026
Course: CS 5330 Pattern Recognition and Computer Vision
Project: Project 3 - Real-time 2-D Object Recognition

================================================================================
                                  DESCRIPTION
================================================================================

This project implements a real-time 2-D object recognition pipeline for webcam
input or static images. The system thresholds each frame, cleans masks with
morphological operations, segments connected components, extracts hand-crafted
shape features, and classifies objects with nearest-neighbor matching.

Key features include:
- Real-time webcam or single-image processing
- Custom thresholding pipeline with ISODATA threshold estimation
- Morphological mask cleanup (open/close)
- Two-pass connected-components segmentation with union-find
- Feature extraction (orientation, oriented bounding box, Hu moments)
- Hand-crafted feature nearest-neighbor classification
- CNN embedding-based classification using a pre-trained ResNet18 ONNX model
- Interactive training by appending new samples to CSV databases
- Screenshot saving for result snapshots

================================================================================
                            BUILDING INSTRUCTIONS
================================================================================

Prerequisites:
--------------
- OpenCV 4.x
- C++ compiler with C++17 support (clang++ used in Makefile)
- Make build system
- resnet18-v2-7.onnx model file in project root

Build Steps:
------------
1. Navigate to the project root directory.

2. Build the project:
   make

3. The executable will be generated as:
   ./objrec

To clean the build:
   make clean

================================================================================
                         DEVELOPMENT ENVIRONMENT
================================================================================

Operating System:
-----------------
- macOS (Apple Silicon)

IDE / Editor:
-------------
- Visual Studio Code
- Terminal build and run workflow using zsh + Make

================================================================================
                             RUNNING INSTRUCTIONS
================================================================================

Webcam Mode:
------------
   ./objrec

   Opens the default camera and runs real-time recognition.

Static Image Mode:
------------------
   ./objrec <image_path>

   Example:
   ./objrec Proj03Examples/img2P3.png

GUI Usage (Control Panel):
--------------------------
The application opens two windows:
- `Object Recognition` (main visualization)
- `OR Control Panel` (interactive GUI)

Use the GUI in this order:
1. Read `File name` at the top of the control panel to confirm the current source
   (`Webcam (Camera 0)` in webcam mode or the input file name in static mode).
2. Choose the display mode using:
   - Original, Threshold, Morphed, Regions
   - Features, Classify, Embedding
3. Click `Toggle Input` to enable label entry, type the label, and press Enter.
4. Verify the typed label in `Current Label`.
5. Add data to databases:
   - `Add to Feature DB` appends current primary object features to `data/object_db.csv`
   - `Add to Embedding DB` appends current primary embedding to `data/embedding_db.csv`
6. Use `Reload DB from CSV` to refresh in-memory DB data after any manual CSV edits.
7. Use `Save Screenshot` to store the current main window image in `assets/`.
8. Use `Quit` to close the application.

Additional GUI information:
- The panel shows `Active Mode` and current detected `Regions`.
- The DB Summary lists per-label counts in both databases:
  `label : FeatureCount / EmbeddingCount`.
- The status bar reports action results and validation messages.

================================================================================
                              KEYBOARD CONTROLS
================================================================================

   Key     Effect
   ---     ------
   q       Quit the application
   s       Save the current display to assets/
   o       Show original image
   t       Show thresholded binary image
   m       Show morphologically cleaned binary image
   r       Show colorized connected-component regions
   f       Show extracted features (axis + oriented bounding box)
   c       Classify using hand-crafted features
   e       Classify using CNN embeddings
   n       Add current primary region to feature training database
   N       Add current primary region to embedding training database
   i       Toggle label input mode
   x       Clear typed label
   u       Reload feature and embedding DB from CSV files

================================================================================
                               REQUIRED FILES
================================================================================

Source Files:
- src/main.cpp            - Main loop, visualization modes, and interaction
- src/thresholding.cpp    - Threshold source construction and ISODATA thresholding
- src/morphology.cpp      - Binary mask cleanup
- src/segmentation.cpp    - Two-pass connected-components and region filtering
- src/features.cpp        - Feature extraction and overlay drawing
- src/classifier.cpp      - Feature DB I/O and nearest-neighbor classifier
- src/embedding.cpp       - Embedding DB I/O and embedding classifier
- src/utils.cpp           - Timestamp and label prompt helpers
- utilities.cpp           - Provided embedding utility functions
- Makefile                - Build configuration

Header Files:
- include/vision.h        - Shared data structures
- include/thresholding.h  - Thresholding declarations
- include/morphology.h    - Morphology declarations
- include/segmentation.h  - Segmentation declarations
- include/features.h      - Feature extraction declarations
- include/classifier.h    - Feature classifier declarations
- include/embedding.h     - Embedding classifier declarations
- include/utils.h         - Utility declarations

Data/Model Files:
- data/object_db.csv        - Hand-crafted feature training database
- data/embedding_db.csv     - Embedding training database
- resnet18-v2-7.onnx        - CNN model used for embedding inference
- assets/gui_control_panel.png - GUI control panel screenshot used in report

================================================================================
                              TIME TRAVEL DAYS
================================================================================

Time travel days used: 0

================================================================================
                              ACKNOWLEDGEMENTS
================================================================================

- Claude (Anthropic)
  Used as a generative AI assistant for help with code implementation,
  debugging, and report writing.

- OpenCV Documentation: https://docs.opencv.org/
  Reference for image processing functions, video capture, and Haar cascades.

- CS 5330 Course Materials
  Lecture notes and project specifications provided guidance on filter
  implementations.

- ResNet18 ONNX Model: resnet18-v2-7.onnx
  Pretrained CNN model used for embedding extraction in Task 9.

- Provided Course Utility Code
  `utilities.cpp` helper functions for object crop preparation and embedding
  extraction were used as part of the project requirements.

================================================================================
