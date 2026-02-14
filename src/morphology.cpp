#include "morphology.h"

// Clean binary image using morphological operations (OpenCV allowed here)
// OPEN (erode then dilate) removes small noise
// CLOSE (dilate then erode) fills small holes
cv::Mat cleanBinary(const cv::Mat &binary) {
    cv::Mat cleaned;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));

    // Opening: removes small white noise spots
    cv::morphologyEx(binary, cleaned, cv::MORPH_OPEN, kernel);
    // Closing: fills small holes inside objects
    cv::morphologyEx(cleaned, cleaned, cv::MORPH_CLOSE, kernel);

    return cleaned;
}
