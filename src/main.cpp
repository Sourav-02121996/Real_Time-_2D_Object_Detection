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

    if (argc > 1) {
        staticImage = cv::imread(argv[1]);
        if (staticImage.empty()) {
            std::cerr << "Error: could not read image " << argv[1] << std::endl;
            return -1;
        }
        useCamera = false;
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

    // Display mode: 'o'=original, 't'=threshold, 'm'=morphed, 'r'=regions,
    //               'f'=features, 'c'=classify, 'e'=embedding classify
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

        // Pipeline stage 1: Threshold
        cv::Mat binary = thresholdFrame(frame);

        // Pipeline stage 2: Morphological cleanup
        cv::Mat cleaned = cleanBinary(binary);

        // Pipeline stage 3: Connected components segmentation
        cv::Mat labels;
        std::vector<RegionStats> regions;
        int numRegions = twoPassConnectedComponents(cleaned, labels, regions);
        filterSmallRegions(labels, regions, MIN_REGION_AREA);
        numRegions = (int)regions.size();

        // Pipeline stage 4: Feature extraction for each region
        std::vector<FeatureVector> features;
        for (const auto &reg : regions) {
            features.push_back(computeFeatures(labels, cleaned, reg));
        }
        int primaryIdx = selectPrimaryRegion(regions, frame.rows, frame.cols);

        // Determine display
        cv::Mat display;
        std::string windowTitle = "Object Recognition";

        if (displayMode == 'o') {
            display = frame.clone();
        } else if (displayMode == 't') {
            cv::cvtColor(binary, display, cv::COLOR_GRAY2BGR);
        } else if (displayMode == 'm') {
            cv::cvtColor(cleaned, display, cv::COLOR_GRAY2BGR);
        } else if (displayMode == 'r') {
            display = colorizeRegions(labels, numRegions);
        } else if (displayMode == 'f') {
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
            display = frame.clone();
            if (primaryIdx >= 0 && primaryIdx < numRegions) {
                cv::Mat emb = computeEmbedding(frame, regions[primaryIdx], features[primaryIdx], net);
                if (emb.empty()) continue;
                double dist;
                std::string label = classifyByEmbedding(emb, embeddingDB, dist);
                drawOrientedBBox(display, regions[primaryIdx], features[primaryIdx], cv::Scalar(255, 0, 255));
                drawLabelWithDistance(display, regions[primaryIdx], label, dist, cv::Scalar(255, 0, 255));
            }
        }

        // Show region count
        double hudScale = std::clamp(std::min(frame.rows, frame.cols) / 820.0, 0.75, 2.1);
        int hudThickness = std::max(1, static_cast<int>(std::round(2.4 * hudScale)));
        cv::putText(display, "Regions: " + std::to_string(numRegions),
                    cv::Point(10, static_cast<int>(std::round(30 * hudScale))),
                    cv::FONT_HERSHEY_SIMPLEX, hudScale, cv::Scalar(0, 255, 0), hudThickness);
        cv::putText(display, std::string("Mode: ") + displayMode,
                    cv::Point(10, static_cast<int>(std::round(65 * hudScale))),
                    cv::FONT_HERSHEY_SIMPLEX, hudScale, cv::Scalar(0, 255, 0), hudThickness);

        cv::imshow(windowTitle, display);

        int key = cv::waitKey(useCamera ? 30 : 0);
        if (key == -1) continue;
        char ch = (char)key;

        if (ch == 'q') {
            break;
        } else if (ch == 'o' || ch == 't' || ch == 'm' || ch == 'r' || ch == 'f' || ch == 'c' || ch == 'e') {
            displayMode = ch;
            std::cout << "Display mode: " << ch << std::endl;
        } else if (ch == 'n') {
            // Train: add primary region to feature DB
            if (primaryIdx >= 0 && primaryIdx < numRegions) {
                std::string label = promptForLabel();
                if (!label.empty()) {
                    TrainingEntry entry;
                    entry.label = label;
                    entry.features = features[primaryIdx];
                    appendTrainingEntry(DB_PATH, entry);
                    trainingDB.push_back(entry);
                    std::cout << "Added '" << label << "' to feature DB (" << trainingDB.size() << " entries)" << std::endl;
                }
            } else {
                std::cout << "No regions detected to train on." << std::endl;
            }
        } else if (ch == 'N') {
            // Train: add primary region to embedding DB
            if (primaryIdx >= 0 && primaryIdx < numRegions && !net.empty()) {
                cv::Mat emb = computeEmbedding(frame, regions[primaryIdx], features[primaryIdx], net);
                if (!emb.empty()) {
                    std::string label = promptForLabel();
                    if (!label.empty()) {
                        appendEmbeddingEntry(EMB_DB_PATH, label, emb);
                        EmbeddingEntry entry;
                        entry.label = label;
                        for (int j = 0; j < emb.cols; j++) {
                            entry.embedding.push_back(emb.at<float>(0, j));
                        }
                        embeddingDB.push_back(entry);
                        std::cout << "Added '" << label << "' to embedding DB (" << embeddingDB.size() << " entries)" << std::endl;
                    }
                }
            }
        } else if (ch == 's') {
            // Save screenshot
            std::string fname = "assets/screenshot_" + getTimestamp() + ".png";
            cv::imwrite(fname, display);
            std::cout << "Saved: " << fname << std::endl;
        }
    }

    if (useCamera) cap.release();
    cv::destroyAllWindows();
    return 0;
}
