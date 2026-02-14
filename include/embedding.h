#pragma once
#include <string>
#include <vector>
#include "opencv2/opencv.hpp"
#include "opencv2/dnn.hpp"
#include "vision.h"

cv::dnn::Net initNetwork(const std::string &modelPath);
cv::Mat computeEmbedding(cv::Mat &frame, const RegionStats &region, const FeatureVector &feat,
                         cv::dnn::Net &net, int debug = 0);
std::vector<EmbeddingEntry> loadEmbeddingDB(const std::string &filename);
void appendEmbeddingEntry(const std::string &filename, const std::string &label, const cv::Mat &embedding);
std::string classifyByEmbedding(const cv::Mat &embedding, const std::vector<EmbeddingEntry> &db, double &minDist);
