/**
 * @file embedding.h
 * @brief CNN embedding extraction, storage, and nearest-neighbor lookup APIs.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#pragma once
#include <string>
#include <vector>
#include "opencv2/opencv.hpp"
#include "opencv2/dnn.hpp"
#include "vision.h"

/**
 * @brief Loads a CNN model from ONNX into an OpenCV DNN network.
 * @param modelPath Filesystem path to the ONNX model.
 * @return Initialized network object (possibly empty on failure).
 */
cv::dnn::Net initNetwork(const std::string &modelPath);

/**
 * @brief Computes a CNN embedding for one segmented object region.
 * @param frame Input frame containing the object.
 * @param region Region geometry for crop/centroid access.
 * @param feat Orientation and oriented-bounding-box measurements for alignment.
 * @param net Initialized DNN used for embedding inference.
 * @param debug Optional debug flag (non-zero enables extra debug behavior).
 * @return 1xN float embedding row vector, or empty matrix on failure.
 */
cv::Mat computeEmbedding(cv::Mat &frame, const RegionStats &region, const FeatureVector &feat,
                         cv::dnn::Net &net, int debug = 0);

/**
 * @brief Loads labeled embedding vectors from a CSV file.
 * @param filename Path to the embedding database CSV.
 * @return Vector of embedding entries loaded from disk.
 */
std::vector<EmbeddingEntry> loadEmbeddingDB(const std::string &filename);

/**
 * @brief Appends one labeled embedding vector to the CSV database.
 * @param filename Path to the embedding database CSV.
 * @param label Object label associated with the embedding.
 * @param embedding Embedding row vector to serialize.
 * @return None.
 */
void appendEmbeddingEntry(const std::string &filename, const std::string &label, const cv::Mat &embedding);

/**
 * @brief Classifies an embedding by nearest database vector using SSD distance.
 * @param embedding Query embedding row vector.
 * @param db Labeled embedding database.
 * @param minDist Output minimum distance to the nearest entry.
 * @return Predicted label, or "unknown" when classification cannot be performed.
 */
std::string classifyByEmbedding(const cv::Mat &embedding, const std::vector<EmbeddingEntry> &db, double &minDist);
