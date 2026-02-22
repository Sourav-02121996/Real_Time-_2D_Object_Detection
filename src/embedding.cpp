/**
 * @file embedding.cpp
 * @brief CNN embedding inference and embedding-database classification helpers.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#include "embedding.h"
#include "features.h"
#include <fstream>
#include <sstream>
#include <iostream>

/**
 * @brief Loads an ONNX model into an OpenCV DNN network object.
 * @param modelPath Path to the ONNX model file.
 * @return Initialized DNN network object (possibly empty on failure).
 */
cv::dnn::Net initNetwork(const std::string &modelPath) {
    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelPath);
    if (net.empty()) {
        std::cerr << "Error: could not load network from " << modelPath << std::endl;
    }
    return net;
}

/**
 * @brief Computes a CNN embedding vector for one segmented region.
 * @param frame Input frame containing the region.
 * @param region Region statistics used for crop positioning.
 * @param feat Feature descriptor with orientation and OBB extents.
 * @param net Initialized DNN used for inference.
 * @param debug Optional debug flag.
 * @return Embedding row vector, or empty matrix if extraction/inference fails.
 */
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

/**
 * @brief Loads labeled embedding vectors from a CSV file.
 * @param filename Path to the embedding database CSV.
 * @return Vector of embedding entries loaded from the file.
 */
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

/**
 * @brief Appends one labeled embedding row to the CSV database.
 * @param filename Path to the embedding database CSV.
 * @param label Label associated with the embedding.
 * @param embedding Embedding row vector (1xN float matrix).
 * @return None.
 */
void appendEmbeddingEntry(const std::string &filename, const std::string &label, const cv::Mat &embedding) {
    std::ofstream file(filename, std::ios::app);
    file << label;
    for (int i = 0; i < embedding.cols; i++) {
        file << "," << embedding.at<float>(0, i);
    }
    file << "\n";
    file.close();
}

/**
 * @brief Classifies a query embedding by nearest database entry using SSD.
 * @param embedding Query embedding row vector.
 * @param db Labeled embedding database.
 * @param minDist Output minimum SSD distance.
 * @return Predicted label, or "unknown" when no comparison can be made.
 */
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
