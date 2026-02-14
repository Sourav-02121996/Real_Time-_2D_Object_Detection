#pragma once
#include <vector>
#include "opencv2/opencv.hpp"
#include "vision.h"

int twoPassConnectedComponents(const cv::Mat &binary, cv::Mat &labels, std::vector<RegionStats> &stats);
cv::Mat colorizeRegions(const cv::Mat &labels, int numRegions);
void filterSmallRegions(cv::Mat &labels, std::vector<RegionStats> &stats, int minArea);
