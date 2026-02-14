#include <iostream>
#include <string>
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
                cv::putText(display, info,
                            cv::Point((int)regions[i].cx - 40, (int)regions[i].cy - 20),
                            cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
            }
        } else if (displayMode == 'c') {
            display = frame.clone();
            for (int i = 0; i < numRegions; i++) {
                double dist;
                std::string label = classifyNearest(features[i], trainingDB, dist);
                drawOrientedBBox(display, regions[i], features[i], cv::Scalar(0, 255, 0));
                cv::putText(display, label,
                            cv::Point((int)regions[i].cx - 30, (int)regions[i].cy - 10),
                            cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
                std::string distStr = "d=" + std::to_string(dist).substr(0, 5);
                cv::putText(display, distStr,
                            cv::Point((int)regions[i].cx - 30, (int)regions[i].cy + 15),
                            cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
            }
        } else if (displayMode == 'e') {
            display = frame.clone();
            for (int i = 0; i < numRegions; i++) {
                cv::Mat emb = computeEmbedding(frame, regions[i], features[i], net);
                if (emb.empty()) continue;
                double dist;
                std::string label = classifyByEmbedding(emb, embeddingDB, dist);
                drawOrientedBBox(display, regions[i], features[i], cv::Scalar(255, 0, 255));
                cv::putText(display, label,
                            cv::Point((int)regions[i].cx - 30, (int)regions[i].cy - 10),
                            cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 0, 255), 2);
            }
        }

        // Show region count
        cv::putText(display, "Regions: " + std::to_string(numRegions),
                    cv::Point(10, 25), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
        cv::putText(display, std::string("Mode: ") + displayMode,
                    cv::Point(10, 50), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);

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
            // Train: add largest region to feature DB
            if (numRegions > 0) {
                // Find largest region
                int bestIdx = 0;
                for (int i = 1; i < numRegions; i++) {
                    if (regions[i].area > regions[bestIdx].area) bestIdx = i;
                }
                std::string label = promptForLabel();
                if (!label.empty()) {
                    TrainingEntry entry;
                    entry.label = label;
                    entry.features = features[bestIdx];
                    appendTrainingEntry(DB_PATH, entry);
                    trainingDB.push_back(entry);
                    std::cout << "Added '" << label << "' to feature DB (" << trainingDB.size() << " entries)" << std::endl;
                }
            } else {
                std::cout << "No regions detected to train on." << std::endl;
            }
        } else if (ch == 'N') {
            // Train: add largest region to embedding DB
            if (numRegions > 0 && !net.empty()) {
                int bestIdx = 0;
                for (int i = 1; i < numRegions; i++) {
                    if (regions[i].area > regions[bestIdx].area) bestIdx = i;
                }
                cv::Mat emb = computeEmbedding(frame, regions[bestIdx], features[bestIdx], net);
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
