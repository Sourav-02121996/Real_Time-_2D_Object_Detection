/**
 * @file segmentation.h
 * @brief Connected-components segmentation and region post-processing APIs.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#pragma once
#include <vector>
#include "opencv2/opencv.hpp"
#include "vision.h"

/**
 * @brief Labels connected foreground components in a binary image using a two-pass algorithm.
 * @param binary Input binary image where foreground pixels are non-zero.
 * @param labels Output label image of type CV_32SC1 with 0 as background.
 * @param stats Output per-region geometric statistics.
 * @return Number of connected regions detected.
 */
int twoPassConnectedComponents(const cv::Mat &binary, cv::Mat &labels, std::vector<RegionStats> &stats);

/**
 * @brief Produces a color visualization of integer region labels.
 * @param labels Input label image produced by connected-components.
 * @param numRegions Total number of valid region labels.
 * @return BGR image with one display color per region.
 */
cv::Mat colorizeRegions(const cv::Mat &labels, int numRegions);

/**
 * @brief Removes regions below a minimum area and compacts label IDs.
 * @param labels Input/output label image updated in-place.
 * @param stats Input/output region statistics vector, filtered and relabeled in-place.
 * @param minArea Minimum allowed region area in pixels.
 * @return None.
 */
void filterSmallRegions(cv::Mat &labels, std::vector<RegionStats> &stats, int minArea);
