/**
 * @file thresholding.h
 * @brief Threshold computation and binary mask generation utilities.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#pragma once
#include "opencv2/opencv.hpp"

/**
 * @brief Computes an ISODATA threshold value from a grayscale image.
 * @param gray Input single-channel 8-bit grayscale image.
 * @return Integer threshold value in the range [0, 255].
 */
int computeISODATAThreshold(const cv::Mat &gray);

/**
 * @brief Applies manual binary thresholding without using cv::threshold.
 * @param src Input single-channel image to threshold.
 * @param dst Output binary image where foreground pixels are 255 and background pixels are 0.
 * @param threshold Threshold value used for foreground/background split.
 * @return None.
 */
void customThreshold(const cv::Mat &src, cv::Mat &dst, int threshold);

/**
 * @brief Runs the full thresholding pipeline on a BGR frame.
 * @param frame Input 3-channel BGR frame.
 * @return Binary foreground mask as an 8-bit single-channel image.
 */
cv::Mat thresholdFrame(const cv::Mat &frame);
