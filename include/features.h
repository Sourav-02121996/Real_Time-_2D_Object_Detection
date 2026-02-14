#pragma once
#include "opencv2/opencv.hpp"
#include "opencv2/dnn.hpp"
#include "vision.h"

FeatureVector computeFeatures(const cv::Mat &labeledImage, const cv::Mat &binaryImage, const RegionStats &region);
void drawAxis(cv::Mat &display, const RegionStats &region, const FeatureVector &feat, const cv::Scalar &color);
void drawOrientedBBox(cv::Mat &display, const RegionStats &region, const FeatureVector &feat, const cv::Scalar &color);
cv::Mat extractRegionMask(const cv::Mat &labeledImage, int label);

// Provided by utilities.cpp
int getEmbedding(cv::Mat &src, cv::Mat &embedding, cv::dnn::Net &net, int debug = 0);
void prepEmbeddingImage(cv::Mat &frame, cv::Mat &embimage, int cx, int cy, float theta,
                        float minE1, float maxE1, float minE2, float maxE2, int debug = 0);
