#include "embedding.h"
#include "features.h"
#include <fstream>
#include <sstream>
#include <iostream>

// Initialize the DNN from ONNX model
cv::dnn::Net initNetwork(const std::string &modelPath) {
    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelPath);
    if (net.empty()) {
        std::cerr << "Error: could not load network from " << modelPath << std::endl;
    }
    return net;
}

// Compute embedding for a region using the CNN
cv::Mat computeEmbedding(cv::Mat &frame, const RegionStats &region, const FeatureVector &feat,
                         cv::dnn::Net &net, int debug) {
    cv::Mat embimage, embedding;

    // Prepare the image: extract and rotate region to align with axes
    prepEmbeddingImage(frame, embimage,
                       (int)region.cx, (int)region.cy,
                       (float)feat.theta,
                       feat.minE1, feat.maxE1,
                       feat.minE2, feat.maxE2, debug);

    if (embimage.empty() || embimage.cols < 2 || embimage.rows < 2) {
        return cv::Mat();
    }

    // Convert to 3-channel if needed
    cv::Mat colorImg;
    if (embimage.channels() == 1) {
        cv::cvtColor(embimage, colorImg, cv::COLOR_GRAY2BGR);
    } else {
        colorImg = embimage;
    }

    getEmbedding(colorImg, embedding, net, debug);
    return embedding;
}

// Load embedding database from CSV
std::vector<EmbeddingEntry> loadEmbeddingDB(const std::string &filename) {
    std::vector<EmbeddingEntry> db;
    std::ifstream file(filename);
    if (!file.is_open()) return db;

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        EmbeddingEntry entry;
        std::getline(ss, entry.label, ',');

        std::string val;
        while (std::getline(ss, val, ',')) {
            entry.embedding.push_back(std::stof(val));
        }
        db.push_back(entry);
    }
    return db;
}

// Append embedding entry to CSV
void appendEmbeddingEntry(const std::string &filename, const std::string &label, const cv::Mat &embedding) {
    std::ofstream file(filename, std::ios::app);
    file << label;
    for (int i = 0; i < embedding.cols; i++) {
        file << "," << embedding.at<float>(0, i);
    }
    file << "\n";
    file.close();
}

// Classify by embedding using sum-squared difference
std::string classifyByEmbedding(const cv::Mat &embedding, const std::vector<EmbeddingEntry> &db, double &minDist) {
    if (db.empty() || embedding.empty()) return "unknown";

    std::string bestLabel = "unknown";
    minDist = 1e30;

    for (const auto &entry : db) {
        double dist = 0;
        for (int i = 0; i < embedding.cols && i < (int)entry.embedding.size(); i++) {
            double diff = embedding.at<float>(0, i) - entry.embedding[i];
            dist += diff * diff;
        }
        if (dist < minDist) {
            minDist = dist;
            bestLabel = entry.label;
        }
    }
    return bestLabel;
}
