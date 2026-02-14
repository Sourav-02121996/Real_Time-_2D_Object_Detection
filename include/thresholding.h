#pragma once
#include "opencv2/opencv.hpp"

int computeISODATAThreshold(const cv::Mat &gray);
void customThreshold(const cv::Mat &src, cv::Mat &dst, int threshold);
cv::Mat thresholdFrame(const cv::Mat &frame);
