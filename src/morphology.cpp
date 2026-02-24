/**
 * @file morphology.cpp
 * @brief Morphological cleanup operations for binary segmentation masks.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#include "morphology.h"

/**
 * @brief Applies opening then closing to reduce speckle noise and fill small holes.
 * @param binary Input binary image.
 * @return Cleaned binary image.
 */
cv::Mat cleanBinary(const cv::Mat &binary) {
    cv::Mat cleaned;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));

    // Opening: removes small white noise spots
    cv::morphologyEx(binary, cleaned, cv::MORPH_OPEN, kernel);
    // Closing: fills small holes inside objects
    cv::morphologyEx(cleaned, cleaned, cv::MORPH_CLOSE, kernel);

    return cleaned;
}
