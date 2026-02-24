/**
 * @file main.cpp
 * @brief Application entry point and real-time object recognition pipeline orchestration.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#include <iostream>
#include <string>
#include <cmath>
#include <set>
#include <map>
#include <cctype>
#include <algorithm>
#include "opencv2/opencv.hpp"
#include "thresholding.h"
#include "morphology.h"
#include "segmentation.h"
#include "features.h"
#include "classifier.h"
#include "embedding.h"
#include "utils.h"
#include "vision.h"

static const std::string DB_PATH = "data/object_db.csv";
static const std::string EMB_DB_PATH = "data/embedding_db.csv";
static const std::string MODEL_PATH = "resnet18-v2-7.onnx";
static const int MIN_REGION_AREA = 500;
static const double UNKNOWN_DIST_THRESHOLD = 40.0;
static const int UNKNOWN_MIN_DB_ENTRIES = 5;

/**
 * @brief Checks whether a region touches any image border.
 * @param r Region statistics for the connected component.
 * @param rows Number of image rows.
 * @param cols Number of image columns.
 * @return true if the region touches at least one boundary, otherwise false.
 */
static bool touchesBoundary(const RegionStats &r, int rows, int cols) {
    return (r.minRow <= 0 || r.minCol <= 0 || r.maxRow >= rows - 1 || r.maxCol >= cols - 1);
}

/**
 * @brief Selects the best candidate region for classification/training.
 * @param regions Detected regions in the current frame.
 * @param rows Number of image rows.
 * @param cols Number of image columns.
 * @return Index of the selected region in `regions`, or -1 when no regions exist.
 */
static int selectPrimaryRegion(const std::vector<RegionStats> &regions, int rows, int cols) {
    if (regions.empty()) return -1;

    const double centerX = cols / 2.0;
    const double centerY = rows / 2.0;
    const double diag = std::sqrt(static_cast<double>(rows * rows + cols * cols));
    const double imageArea = static_cast<double>(rows) * static_cast<double>(cols);

    int bestIdx = 0;
    double bestScore = 1e30;
    for (size_t i = 0; i < regions.size(); i++) {
        const RegionStats &r = regions[i];
        double dx = r.cx - centerX;
        double dy = r.cy - centerY;
        double centerNorm = (diag > 0.0) ? std::sqrt(dx * dx + dy * dy) / diag : 1.0;
        double areaNorm = (imageArea > 0.0) ? static_cast<double>(r.area) / imageArea : 0.0;
        double boundaryPenalty = touchesBoundary(r, rows, cols) ? 1.0 : 0.0;

        // Lower score is better.
        double score = centerNorm + boundaryPenalty - 0.7 * areaNorm;
        if (score < bestScore) {
            bestScore = score;
            bestIdx = static_cast<int>(i);
        }
    }
    return bestIdx;
}

/**
 * @brief Determines whether classification output should be forced to "unknown."
 * @param db Feature training database.
 * @param minDist Nearest-neighbor distance for the current query.
 * @return true when the distance is above threshold and the DB is sufficiently populated.
 */
static bool shouldShowUnknown(const std::vector<TrainingEntry> &db, double minDist) {
    if (static_cast<int>(db.size()) < UNKNOWN_MIN_DB_ENTRIES) return false;

    std::set<std::string> uniqueLabels;
    for (const auto &entry : db) uniqueLabels.insert(entry.label);
    if (uniqueLabels.size() < 2) return false;

    return minDist > UNKNOWN_DIST_THRESHOLD;
}

/**
 * @brief Computes text scale for region overlays based on region size.
 * @param r Region statistics used to estimate visual scale.
 * @return Font scale factor clamped to a readable range.
 */
static double regionTextScale(const RegionStats &r) {
    double w = std::max(1, r.maxCol - r.minCol + 1);
    double h = std::max(1, r.maxRow - r.minRow + 1);
    double diag = std::sqrt(w * w + h * h);
    return std::clamp(diag / 230.0, 0.85, 3.0);
}

/**
 * @brief Draws a predicted label and distance annotation near a region.
 * @param display Input/output BGR frame used for display.
 * @param region Region geometry used for text placement.
 * @param label Predicted class label.
 * @param dist Distance value associated with the prediction.
 * @param labelColor Color used for the main class label text.
 * @return None.
 */
static void drawLabelWithDistance(cv::Mat &display, const RegionStats &region,
                                  const std::string &label, double dist,
                                  const cv::Scalar &labelColor) {
    double labelScale = regionTextScale(region);
    int labelThickness = std::max(1, static_cast<int>(std::round(2.1 * labelScale)));
    int baseline = 0;
    cv::Size labelSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, labelScale,
                                         labelThickness, &baseline);

    int x = static_cast<int>(std::round(region.cx - 0.5 * labelSize.width));
    int y = static_cast<int>(std::round(region.cy - 0.2 * (region.maxRow - region.minRow + 1)));
    x = std::clamp(x, 5, std::max(5, display.cols - labelSize.width - 5));
    y = std::clamp(y, labelSize.height + 5, std::max(labelSize.height + 5, display.rows - 30));

    cv::putText(display, label, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX,
                labelScale, labelColor, labelThickness);

    std::string distStr = "d=" + std::to_string(dist).substr(0, 6);
    double distScale = std::clamp(labelScale * 0.78, 0.6, 2.1);
    int distThickness = std::max(1, static_cast<int>(std::round(1.7 * distScale)));
    cv::Size distSize = cv::getTextSize(distStr, cv::FONT_HERSHEY_SIMPLEX, distScale,
                                        distThickness, &baseline);
    int dx = static_cast<int>(std::round(region.cx - 0.5 * distSize.width));
    int dy = y + static_cast<int>(std::round(28.0 * distScale));
    dx = std::clamp(dx, 5, std::max(5, display.cols - distSize.width - 5));
    dy = std::clamp(dy, distSize.height + 5, std::max(distSize.height + 5, display.rows - 5));
    cv::putText(display, distStr, cv::Point(dx, dy), cv::FONT_HERSHEY_SIMPLEX,
                distScale, cv::Scalar(220, 220, 220), distThickness);
}

struct GuiButton {
    std::string id;
    std::string text;
    cv::Rect rect;
};

struct GuiState {
    std::vector<GuiButton> buttons;
    std::string pendingAction;
    std::string statusMessage = "Ready.";
    std::string typedLabel;
    bool labelInputMode = false;
};

/**
 * @brief Trims leading and trailing spaces from a label string.
 * @param label Input label string.
 * @return Trimmed label.
 */
static std::string trimLabel(const std::string &label) {
    const std::string whitespace = " \t\r\n";
    size_t start = label.find_first_not_of(whitespace);
    if (start == std::string::npos) return "";
    size_t end = label.find_last_not_of(whitespace);
    return label.substr(start, end - start + 1);
}

/**
 * @brief Returns a filename-like view of a path string.
 * @param path Input path.
 * @return Basename component after the last slash or backslash.
 */
static std::string baseName(const std::string &path) {
    size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

/**
 * @brief Checks whether a key is valid for label text entry.
 * @param key Key code from `cv::waitKey`.
 * @return true if the key should be appended to the label.
 */
static bool isAllowedLabelKey(int key) {
    if (key < 32 || key > 126) return false;
    char ch = static_cast<char>(key);
    return std::isalnum(static_cast<unsigned char>(ch)) || ch == '_' || ch == '-' || ch == ' ';
}

/**
 * @brief Builds label frequency map for feature database entries.
 * @param db Feature training database.
 * @return Map from label string to entry count.
 */
static std::map<std::string, int> featureLabelCounts(const std::vector<TrainingEntry> &db) {
    std::map<std::string, int> counts;
    for (const auto &entry : db) counts[entry.label]++;
    return counts;
}

/**
 * @brief Builds label frequency map for embedding database entries.
 * @param db Embedding training database.
 * @return Map from label string to entry count.
 */
static std::map<std::string, int> embeddingLabelCounts(const std::vector<EmbeddingEntry> &db) {
    std::map<std::string, int> counts;
    for (const auto &entry : db) counts[entry.label]++;
    return counts;
}

/**
 * @brief Mouse callback for clicking buttons in the control panel window.
 * @param event OpenCV mouse event type.
 * @param x Mouse x position.
 * @param y Mouse y position.
 * @param flags Event flags (unused).
 * @param userdata Pointer to `GuiState`.
 * @return None.
 */
static void onControlPanelMouse(int event, int x, int y, int flags, void *userdata) {
    (void)flags;
    if (event != cv::EVENT_LBUTTONDOWN || userdata == nullptr) return;

    auto *gui = static_cast<GuiState *>(userdata);
    for (const auto &button : gui->buttons) {
        if (button.rect.contains(cv::Point(x, y))) {
            gui->pendingAction = button.id;
            return;
        }
    }
}

/**
 * @brief Renders the GUI control panel used to operate the application.
 * @param gui GUI state including typed label, buttons, and status message.
 * @param displayMode Active display mode character.
 * @param sourceName Current source name shown in the control panel.
 * @param numRegions Number of detected regions in current frame.
 * @param featureDB Feature database entries.
 * @param embeddingDB Embedding database entries.
 * @return Rendered BGR image for the control panel window.
 */
static cv::Mat renderControlPanel(GuiState &gui, char displayMode, const std::string &sourceName, int numRegions,
                                  const std::vector<TrainingEntry> &featureDB,
                                  const std::vector<EmbeddingEntry> &embeddingDB) {
    const int panelW = 600;
    const int panelH = 800;
    cv::Mat panel(panelH, panelW, CV_8UC3, cv::Scalar(245, 245, 245));

    cv::rectangle(panel, cv::Rect(0, 0, panelW, 52), cv::Scalar(60, 60, 60), cv::FILLED);
    cv::putText(panel, "Object Recognition Control Panel", cv::Point(16, 33),
                cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(255, 255, 255), 2);

    std::string shownSource = baseName(sourceName);
    if (shownSource.size() > 46) shownSource = shownSource.substr(0, 43) + "...";
    cv::putText(panel, "File name:", cv::Point(16, 80), cv::FONT_HERSHEY_SIMPLEX, 0.56, cv::Scalar(30, 30, 30), 1);
    cv::putText(panel, shownSource, cv::Point(124, 80), cv::FONT_HERSHEY_SIMPLEX, 0.56, cv::Scalar(30, 30, 30), 1);

    gui.buttons.clear();
    auto addButton = [&](const std::string &id, const std::string &text, const cv::Rect &r) {
        gui.buttons.push_back({id, text, r});
    };

    // Mode buttons (requested arrangement).
    addButton("mode_o", "Original", cv::Rect(16, 98, 135, 34));
    addButton("mode_t", "Threshold", cv::Rect(160, 98, 135, 34));
    addButton("mode_m", "Morphed", cv::Rect(304, 98, 135, 34));
    addButton("mode_r", "Regions", cv::Rect(448, 98, 135, 34));
    addButton("mode_f", "Features", cv::Rect(16, 138, 182, 34));
    addButton("mode_c", "Classify", cv::Rect(208, 138, 182, 34));
    addButton("mode_e", "Embedding", cv::Rect(400, 138, 183, 34));

    addButton("toggle_input", gui.labelInputMode ? "Toggle Input (ON)" : "Toggle Input", cv::Rect(16, 184, 567, 36));

    cv::putText(panel, "Current Label:", cv::Point(16, 244), cv::FONT_HERSHEY_SIMPLEX, 0.56, cv::Scalar(30, 30, 30), 1);
    cv::Rect labelBox(16, 252, panelW - 32, 36);
    cv::Scalar labelBorder = gui.labelInputMode ? cv::Scalar(30, 140, 255) : cv::Scalar(140, 140, 140);
    cv::rectangle(panel, labelBox, cv::Scalar(255, 255, 255), cv::FILLED);
    cv::rectangle(panel, labelBox, labelBorder, 2);
    std::string shownLabel = gui.typedLabel.empty() ? "<empty>" : gui.typedLabel;
    cv::putText(panel, shownLabel, cv::Point(labelBox.x + 10, labelBox.y + 24),
                cv::FONT_HERSHEY_SIMPLEX, 0.60, cv::Scalar(35, 35, 35), 1);

    addButton("train_feature", "Add to Feature DB", cv::Rect(16, 304, 278, 38));
    addButton("train_embedding", "Add to Embedding DB", cv::Rect(304, 304, 279, 38));
    addButton("reload_db", "Reload DB from CSV", cv::Rect(16, 350, 278, 36));
    addButton("quit_app", "Quit", cv::Rect(304, 350, 279, 36));
    addButton("save_screenshot", "Save Screenshot", cv::Rect(16, 392, 278, 34));
    addButton("clear_label", "Clear Label", cv::Rect(304, 392, 279, 34));

    auto modeFromButton = [](const std::string &id) -> char {
        if (id == "mode_o") return 'o';
        if (id == "mode_t") return 't';
        if (id == "mode_m") return 'm';
        if (id == "mode_r") return 'r';
        if (id == "mode_f") return 'f';
        if (id == "mode_c") return 'c';
        if (id == "mode_e") return 'e';
        return '\0';
    };

    for (const auto &button : gui.buttons) {
        cv::Scalar fill(228, 228, 228);
        cv::Scalar border(120, 120, 120);
        char buttonMode = modeFromButton(button.id);
        if (buttonMode == displayMode) {
            fill = cv::Scalar(190, 235, 190);
            border = cv::Scalar(90, 150, 90);
        } else if (button.id == "quit_app") {
            fill = cv::Scalar(210, 210, 245);
            border = cv::Scalar(100, 100, 170);
        } else if (button.id == "toggle_input" && gui.labelInputMode) {
            fill = cv::Scalar(220, 235, 255);
            border = cv::Scalar(110, 140, 200);
        }

        cv::rectangle(panel, button.rect, fill, cv::FILLED);
        cv::rectangle(panel, button.rect, border, 1);
        cv::putText(panel, button.text, cv::Point(button.rect.x + 8, button.rect.y + 23),
                    cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(35, 35, 35), 1);
    }

    std::string regionStr = (numRegions >= 0) ? std::to_string(numRegions) : std::string("n/a");
    cv::putText(panel, "Active Mode: " + std::string(1, displayMode) + "    Regions: " + regionStr,
                cv::Point(16, 448), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(40, 40, 40), 1);
    cv::line(panel, cv::Point(16, 462), cv::Point(panelW - 16, 462), cv::Scalar(170, 170, 170), 1);
    cv::putText(panel, "DB Summary (label : FeatureCount / EmbeddingCount)", cv::Point(16, 472),
                cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(35, 35, 35), 1);

    std::map<std::string, int> featureCounts = featureLabelCounts(featureDB);
    std::map<std::string, int> embeddingCounts = embeddingLabelCounts(embeddingDB);
    std::set<std::string> labels;
    for (const auto &kv : featureCounts) labels.insert(kv.first);
    for (const auto &kv : embeddingCounts) labels.insert(kv.first);

    int y = 496;
    int shown = 0;
    for (const auto &label : labels) {
        if (shown >= 13 || y > panelH - 80) break;
        int fCount = featureCounts.count(label) ? featureCounts[label] : 0;
        int eCount = embeddingCounts.count(label) ? embeddingCounts[label] : 0;
        std::string row = label + " : " + std::to_string(fCount) + " / " + std::to_string(eCount);
        cv::putText(panel, row, cv::Point(24, y), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(45, 45, 45), 1);
        y += 20;
        shown++;
    }
    if (labels.empty()) {
        cv::putText(panel, "<no labels in DB>", cv::Point(24, y), cv::FONT_HERSHEY_SIMPLEX, 0.50,
                    cv::Scalar(70, 70, 70), 1);
    }

    cv::rectangle(panel, cv::Rect(0, panelH - 62, panelW, 62), cv::Scalar(235, 235, 235), cv::FILLED);
    cv::line(panel, cv::Point(0, panelH - 62), cv::Point(panelW, panelH - 62), cv::Scalar(170, 170, 170), 1);
    cv::putText(panel, "Status:", cv::Point(16, panelH - 38), cv::FONT_HERSHEY_SIMPLEX, 0.50,
                cv::Scalar(40, 40, 40), 1);
    std::string status = gui.statusMessage;
    if (status.size() > 74) status = status.substr(0, 74) + "...";
    cv::putText(panel, status, cv::Point(78, panelH - 38), cv::FONT_HERSHEY_SIMPLEX, 0.50,
                cv::Scalar(40, 40, 40), 1);
    cv::putText(panel, "Keyboard: o/t/m/r/f/c/e, n/N, s, i, x, u, q", cv::Point(16, panelH - 14),
                cv::FONT_HERSHEY_SIMPLEX, 0.43, cv::Scalar(70, 70, 70), 1);

    return panel;
}

/**
 * @brief Runs webcam/image processing, display, training, and recognition loops.
 * @param argc Number of command-line arguments.
 * @param argv Command-line argument list (`argv[1]` may be an image path).
 * @return 0 on normal exit, negative value on initialization failure.
 */
int main(int argc, char *argv[]) {
    // Determine input source: image file or webcam
    cv::Mat staticImage;
    cv::VideoCapture cap;
    bool useCamera = true;
    std::string sourceName = "Webcam (Camera 0)";

    if (argc > 1) {
        staticImage = cv::imread(argv[1]);
        if (staticImage.empty()) {
            std::cerr << "Error: could not read image " << argv[1] << std::endl;
            return -1;
        }
        useCamera = false;
        sourceName = argv[1];
        std::cout << "Using static image: " << argv[1] << std::endl;
    } else {
        cap.open(0);
        if (!cap.isOpened()) {
            std::cerr << "Error: could not open webcam" << std::endl;
            return -1;
        }
        std::cout << "Using webcam" << std::endl;
    }

    // Initialize DNN for embedding
    cv::dnn::Net net = initNetwork(MODEL_PATH);

    // Load training databases
    std::vector<TrainingEntry> trainingDB = loadTrainingDB(DB_PATH);
    std::vector<EmbeddingEntry> embeddingDB = loadEmbeddingDB(EMB_DB_PATH);

    const std::string windowTitle = "Object Recognition";
    const std::string controlWindowTitle = "OR Control Panel";
    cv::namedWindow(windowTitle, cv::WINDOW_AUTOSIZE);
    cv::namedWindow(controlWindowTitle, cv::WINDOW_AUTOSIZE);

    GuiState gui;
    gui.statusMessage = "Ready. Select a mode and label in the control panel.";
    cv::setMouseCallback(controlWindowTitle, onControlPanelMouse, &gui);

    // Display mode: o=original, t=threshold, m=morphed, r=regions,
    //               f=features, c=classify, e=embedding classify
    char displayMode = 'o';

    std::cout << "\nControls:\n"
              << "  o - Original image\n"
              << "  t - Thresholded image\n"
              << "  m - Morphologically cleaned image\n"
              << "  r - Region map (colored)\n"
              << "  f - Features (axis + oriented bbox)\n"
              << "  c - Classification (hand-crafted features)\n"
              << "  e - Embedding classification (CNN)\n"
              << "  n - Train: add current object to feature DB\n"
              << "  N - Train: add current object to embedding DB\n"
              << "  i - Toggle label input mode\n"
              << "  x - Clear typed label\n"
              << "  u - Reload DB from CSV files\n"
              << "  s - Save screenshot\n"
              << "  q - Quit\n" << std::endl;

    while (true) {
        cv::Mat frame;
        if (useCamera) {
            cap >> frame;
            if (frame.empty()) break;
        } else {
            frame = staticImage.clone();
        }

        // Compute pipeline stages lazily so simple display modes stay fast.
        cv::Mat binary, cleaned, labels;
        std::vector<RegionStats> regions;
        std::vector<FeatureVector> features;
        int numRegions = -1;
        int primaryIdx = -1;
        bool hasBinary = false;
        bool hasCleaned = false;
        bool hasRegions = false;
        bool hasFeatures = false;

        auto ensureBinary = [&]() {
            if (hasBinary) return;
            binary = thresholdFrame(frame);
            hasBinary = true;
        };

        auto ensureCleaned = [&]() {
            if (hasCleaned) return;
            ensureBinary();
            cleaned = cleanBinary(binary);
            hasCleaned = true;
        };

        auto ensureRegions = [&]() {
            if (hasRegions) return;
            ensureCleaned();
            int cc = twoPassConnectedComponents(cleaned, labels, regions);
            (void)cc;
            filterSmallRegions(labels, regions, MIN_REGION_AREA);
            numRegions = static_cast<int>(regions.size());
            primaryIdx = selectPrimaryRegion(regions, frame.rows, frame.cols);
            hasRegions = true;
        };

        auto ensureFeatures = [&]() {
            if (hasFeatures) return;
            ensureRegions();
            features.clear();
            features.reserve(regions.size());
            for (const auto &reg : regions) {
                features.push_back(computeFeatures(labels, cleaned, reg));
            }
            hasFeatures = true;
        };

        // Determine display
        cv::Mat display;

        if (displayMode == 'o') {
            display = frame.clone();
        } else if (displayMode == 't') {
            ensureBinary();
            cv::cvtColor(binary, display, cv::COLOR_GRAY2BGR);
        } else if (displayMode == 'm') {
            ensureCleaned();
            cv::cvtColor(cleaned, display, cv::COLOR_GRAY2BGR);
        } else if (displayMode == 'r') {
            ensureRegions();
            display = colorizeRegions(labels, numRegions);
        } else if (displayMode == 'f') {
            ensureFeatures();
            display = frame.clone();
            for (int i = 0; i < numRegions; i++) {
                cv::Scalar color(0, 255, 0);
                drawAxis(display, regions[i], features[i], color);
                drawOrientedBBox(display, regions[i], features[i], cv::Scalar(0, 255, 255));
                // Label with feature info
                std::string info = "fill:" + std::to_string(features[i].percentFilled).substr(0, 4)
                                 + " ar:" + std::to_string(features[i].aspectRatio).substr(0, 4);
                double infoScale = std::clamp(regionTextScale(regions[i]) * 0.65, 0.55, 1.8);
                int infoThickness = std::max(1, static_cast<int>(std::round(1.8 * infoScale)));
                cv::putText(display, info,
                            cv::Point((int)regions[i].cx - 40, (int)regions[i].cy - 20),
                            cv::FONT_HERSHEY_SIMPLEX, infoScale, cv::Scalar(255, 255, 255), infoThickness);
            }
        } else if (displayMode == 'c') {
            ensureFeatures();
            display = frame.clone();
            if (primaryIdx >= 0 && primaryIdx < numRegions) {
                double dist;
                std::string label = classifyNearest(features[primaryIdx], trainingDB, dist);
                if (shouldShowUnknown(trainingDB, dist)) {
                    label = "unknown";
                }
                drawOrientedBBox(display, regions[primaryIdx], features[primaryIdx], cv::Scalar(0, 255, 0));
                drawLabelWithDistance(display, regions[primaryIdx], label, dist, cv::Scalar(0, 255, 0));
            }
        } else if (displayMode == 'e') {
            ensureFeatures();
            display = frame.clone();
            if (primaryIdx >= 0 && primaryIdx < numRegions) {
                cv::Mat emb = computeEmbedding(frame, regions[primaryIdx], features[primaryIdx], net);
                if (!emb.empty()) {
                    double dist;
                    std::string label = classifyByEmbedding(emb, embeddingDB, dist);
                    drawOrientedBBox(display, regions[primaryIdx], features[primaryIdx], cv::Scalar(255, 0, 255));
                    drawLabelWithDistance(display, regions[primaryIdx], label, dist, cv::Scalar(255, 0, 255));
                }
            }
        } else {
            display = frame.clone();
        }

        auto addToFeatureDB = [&](const std::string &rawLabel) {
            ensureFeatures();
            std::string label = trimLabel(rawLabel);
            if (label.empty()) {
                gui.statusMessage = "Label is empty. Toggle input mode and type a label first.";
                return;
            }
            if (primaryIdx < 0 || primaryIdx >= numRegions) {
                gui.statusMessage = "No valid region to add to feature DB.";
                return;
            }
            TrainingEntry entry;
            entry.label = label;
            entry.features = features[primaryIdx];
            appendTrainingEntry(DB_PATH, entry);
            trainingDB.push_back(entry);
            gui.typedLabel = label;
            gui.statusMessage = "Added '" + label + "' to feature DB.";
        };

        auto addToEmbeddingDB = [&](const std::string &rawLabel) {
            ensureFeatures();
            std::string label = trimLabel(rawLabel);
            if (label.empty()) {
                gui.statusMessage = "Label is empty. Toggle input mode and type a label first.";
                return;
            }
            if (primaryIdx < 0 || primaryIdx >= numRegions) {
                gui.statusMessage = "No valid region to add to embedding DB.";
                return;
            }
            if (net.empty()) {
                gui.statusMessage = "Embedding network is not loaded.";
                return;
            }
            cv::Mat emb = computeEmbedding(frame, regions[primaryIdx], features[primaryIdx], net);
            if (emb.empty()) {
                gui.statusMessage = "Failed to compute embedding for current region.";
                return;
            }

            appendEmbeddingEntry(EMB_DB_PATH, label, emb);
            EmbeddingEntry entry;
            entry.label = label;
            for (int j = 0; j < emb.cols; j++) entry.embedding.push_back(emb.at<float>(0, j));
            embeddingDB.push_back(entry);
            gui.typedLabel = label;
            gui.statusMessage = "Added '" + label + "' to embedding DB.";
        };

        auto saveScreenshot = [&]() {
            std::string fname = "assets/screenshot_" + getTimestamp() + ".png";
            if (cv::imwrite(fname, display)) {
                gui.statusMessage = "Saved screenshot: " + fname;
            } else {
                gui.statusMessage = "Failed to save screenshot.";
            }
        };

        auto executeGuiAction = [&](const std::string &action) -> bool {
            if (action.empty()) return false;
            if (action == "mode_o") { displayMode = 'o'; gui.statusMessage = "Mode switched to original."; return false; }
            if (action == "mode_t") { displayMode = 't'; gui.statusMessage = "Mode switched to threshold."; return false; }
            if (action == "mode_m") { displayMode = 'm'; gui.statusMessage = "Mode switched to morphed."; return false; }
            if (action == "mode_r") { displayMode = 'r'; gui.statusMessage = "Mode switched to regions."; return false; }
            if (action == "mode_f") { displayMode = 'f'; gui.statusMessage = "Mode switched to features."; return false; }
            if (action == "mode_c") { displayMode = 'c'; gui.statusMessage = "Mode switched to feature classification."; return false; }
            if (action == "mode_e") { displayMode = 'e'; gui.statusMessage = "Mode switched to embedding classification."; return false; }
            if (action == "train_feature") { addToFeatureDB(gui.typedLabel); return false; }
            if (action == "train_embedding") { addToEmbeddingDB(gui.typedLabel); return false; }
            if (action == "save_screenshot") { saveScreenshot(); return false; }
            if (action == "toggle_input") {
                gui.labelInputMode = !gui.labelInputMode;
                gui.statusMessage = gui.labelInputMode
                    ? "Label input mode ON. Type a label and press Enter."
                    : "Label input mode OFF.";
                return false;
            }
            if (action == "clear_label") { gui.typedLabel.clear(); gui.statusMessage = "Label cleared."; return false; }
            if (action == "reload_db") {
                trainingDB = loadTrainingDB(DB_PATH);
                embeddingDB = loadEmbeddingDB(EMB_DB_PATH);
                gui.statusMessage = "Reloaded feature and embedding DB from CSV.";
                return false;
            }
            if (action == "quit_app") return true;
            return false;
        };

        // Show region count
        double hudScale = std::clamp(std::min(frame.rows, frame.cols) / 820.0, 0.75, 2.1);
        int hudThickness = std::max(1, static_cast<int>(std::round(2.4 * hudScale)));
        std::string regionHud = (numRegions >= 0) ? std::to_string(numRegions) : std::string("n/a");
        cv::putText(display, "Regions: " + regionHud,
                    cv::Point(10, static_cast<int>(std::round(30 * hudScale))),
                    cv::FONT_HERSHEY_SIMPLEX, hudScale, cv::Scalar(0, 255, 0), hudThickness);
        cv::putText(display, std::string("Mode: ") + displayMode,
                    cv::Point(10, static_cast<int>(std::round(65 * hudScale))),
                    cv::FONT_HERSHEY_SIMPLEX, hudScale, cv::Scalar(0, 255, 0), hudThickness);

        std::string activeLabel = gui.typedLabel.empty() ? "<none>" : gui.typedLabel;
        cv::putText(display, "Label: " + activeLabel,
                    cv::Point(10, std::max(30, display.rows - 48)),
                    cv::FONT_HERSHEY_SIMPLEX, std::clamp(hudScale * 0.85, 0.6, 1.5),
                    cv::Scalar(255, 255, 255), std::max(1, hudThickness - 1));
        cv::putText(display, gui.labelInputMode ? "Input: ON" : "Input: OFF",
                    cv::Point(10, std::max(50, display.rows - 20)),
                    cv::FONT_HERSHEY_SIMPLEX, std::clamp(hudScale * 0.70, 0.55, 1.3),
                    gui.labelInputMode ? cv::Scalar(0, 200, 255) : cv::Scalar(200, 200, 200),
                    std::max(1, hudThickness - 1));

        cv::Mat controlPanel = renderControlPanel(gui, displayMode, sourceName, numRegions, trainingDB, embeddingDB);
        cv::imshow(windowTitle, display);
        cv::imshow(controlWindowTitle, controlPanel);

        int key = cv::waitKey(useCamera ? 1 : 30);

        bool shouldQuit = false;
        if (!gui.pendingAction.empty()) {
            std::string action = gui.pendingAction;
            gui.pendingAction.clear();
            shouldQuit = executeGuiAction(action);
        }

        if (key != -1 && !shouldQuit) {
            int key8 = key & 0xFF;
            char ch = static_cast<char>(key8);

            if (gui.labelInputMode) {
                if (key8 == 13 || key8 == 10) {
                    gui.labelInputMode = false;
                    gui.typedLabel = trimLabel(gui.typedLabel);
                    gui.statusMessage = "Label input saved: '" + (gui.typedLabel.empty() ? std::string("<empty>") : gui.typedLabel) + "'.";
                } else if (key8 == 27) {
                    gui.labelInputMode = false;
                    gui.statusMessage = "Label input cancelled.";
                } else if (key8 == 8 || key8 == 127) {
                    if (!gui.typedLabel.empty()) gui.typedLabel.pop_back();
                } else if (isAllowedLabelKey(key8) && gui.typedLabel.size() < 36) {
                    gui.typedLabel.push_back(ch);
                }
            } else {
                if (ch == 'q') {
                    shouldQuit = true;
                } else if (ch == 'o' || ch == 't' || ch == 'm' || ch == 'r' || ch == 'f' || ch == 'c' || ch == 'e') {
                    displayMode = ch;
                    gui.statusMessage = std::string("Mode switched to '") + ch + "'.";
                } else if (ch == 'n') {
                    std::string label = trimLabel(gui.typedLabel);
                    if (label.empty()) {
                        label = trimLabel(promptForLabel());
                    }
                    addToFeatureDB(label);
                } else if (ch == 'N') {
                    std::string label = trimLabel(gui.typedLabel);
                    if (label.empty()) {
                        label = trimLabel(promptForLabel());
                    }
                    addToEmbeddingDB(label);
                } else if (ch == 's') {
                    saveScreenshot();
                } else if (ch == 'i') {
                    gui.labelInputMode = !gui.labelInputMode;
                    gui.statusMessage = gui.labelInputMode
                        ? "Label input mode ON. Type a label and press Enter."
                        : "Label input mode OFF.";
                } else if (ch == 'x') {
                    gui.typedLabel.clear();
                    gui.statusMessage = "Label cleared.";
                } else if (ch == 'u') {
                    trainingDB = loadTrainingDB(DB_PATH);
                    embeddingDB = loadEmbeddingDB(EMB_DB_PATH);
                    gui.statusMessage = "Reloaded feature and embedding DB from CSV.";
                }
            }
        }

        if (shouldQuit) break;
    }

    if (useCamera) cap.release();
    cv::destroyAllWindows();
    return 0;
}
