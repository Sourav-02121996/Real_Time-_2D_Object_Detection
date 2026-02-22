/**
 * @file morphology.h
 * @brief Morphological cleanup function declarations for binary masks.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#pragma once
#include "opencv2/opencv.hpp"

/**
 * @brief Applies morphological opening and closing to reduce mask noise.
 * @param binary Input binary mask image.
 * @return Cleaned binary mask image.
 */
cv::Mat cleanBinary(const cv::Mat &binary);
