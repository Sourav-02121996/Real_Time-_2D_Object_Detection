/**
 * @file thresholding.cpp
 * @brief Threshold-source construction and adaptive binary mask generation logic.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#include "thresholding.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace {

/**
 * @brief Estimates how strongly saturation should influence threshold source intensity.
 * @param sat Input smoothed saturation channel (8-bit single channel).
 * @return Saturation weight scalar in [0.0, 0.45].
 */
double estimateSaturationWeight(const cv::Mat &sat) {
    int hist[256] = {0};
    int total = 0;

    // Sample every other pixel to keep this fast for real-time use.
    for (int r = 0; r < sat.rows; r += 2) {
        const uchar *row = sat.ptr<uchar>(r);
        for (int c = 0; c < sat.cols; c += 2) {
            hist[row[c]]++;
            total++;
        }
    }

    if (total == 0) return 0.0;

    int target = static_cast<int>(0.90 * total);
    int cumulative = 0;
    int p90 = 0;
    for (int i = 0; i < 256; i++) {
        cumulative += hist[i];
        if (cumulative >= target) {
            p90 = i;
            break;
        }
    }

    // Increase saturation influence only when the scene has enough color.
    double weight = (static_cast<double>(p90) - 40.0) / 400.0;
    return std::clamp(weight, 0.0, 0.45);
}

/**
 * @brief Builds a scalar threshold source where likely background is brighter.
 * @param frame Input BGR frame.
 * @return Single-channel 8-bit image used for thresholding.
 */
cv::Mat buildThresholdSource(const cv::Mat &frame) {
    cv::Mat gray, hsv;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);

    cv::Mat grayBlur;
    cv::GaussianBlur(gray, grayBlur, cv::Size(5, 5), 0);

    std::vector<cv::Mat> channels;
    cv::split(hsv, channels); // H, S, V
    cv::Mat sat;
    cv::GaussianBlur(channels[1], sat, cv::Size(5, 5), 0);
    double satWeight = estimateSaturationWeight(sat);

    cv::Mat source(frame.size(), CV_8UC1);
    for (int r = 0; r < frame.rows; r++) {
        const uchar *grow = grayBlur.ptr<uchar>(r);
        const uchar *srow = sat.ptr<uchar>(r);
        uchar *drow = source.ptr<uchar>(r);
        for (int c = 0; c < frame.cols; c++) {
            int score = static_cast<int>(std::round(grow[c] - satWeight * srow[c]));
            drow[c] = static_cast<uchar>(std::clamp(score, 0, 255));
        }
    }
    return source;
}

/**
 * @brief Scores binary mask quality for object isolation.
 * @param binary Input binary mask candidate.
 * @return Penalty score where lower values indicate a better segmentation mask.
 */
double maskPenalty(const cv::Mat &binary) {
    cv::Mat cleaned;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    cv::morphologyEx(binary, cleaned, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(cleaned, cleaned, cv::MORPH_CLOSE, kernel);

    cv::Mat labels, stats, centroids;
    int numLabels = cv::connectedComponentsWithStats(cleaned, labels, stats, centroids, 8, CV_32S);

    double foregroundRatio = static_cast<double>(cv::countNonZero(cleaned))
                           / static_cast<double>(cleaned.rows * cleaned.cols);

    int largestArea = 0;
    int borderArea = 0;
    for (int i = 1; i < numLabels; i++) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        largestArea = std::max(largestArea, area);

        int x = stats.at<int>(i, cv::CC_STAT_LEFT);
        int y = stats.at<int>(i, cv::CC_STAT_TOP);
        int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
        int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        if (x == 0 || y == 0 || x + w >= cleaned.cols || y + h >= cleaned.rows) {
            borderArea += area;
        }
    }
    double largestRatio = static_cast<double>(largestArea)
                        / static_cast<double>(cleaned.rows * cleaned.cols);
    double borderRatio = static_cast<double>(borderArea)
                       / std::max(1.0, static_cast<double>(cv::countNonZero(cleaned)));

    double penalty = 2.0 * largestRatio + std::abs(foregroundRatio - 0.25) + 0.8 * borderRatio;
    if (foregroundRatio < 0.01 || foregroundRatio > 0.85) {
        penalty += 1.0;
    }
    return penalty;
}

/**
 * @brief Applies thresholding with selectable foreground polarity.
 * @param src Input single-channel image.
 * @param dst Output binary mask image.
 * @param threshold Threshold value used for binarization.
 * @param darkForeground When true, darker pixels become foreground; otherwise brighter pixels do.
 * @return None.
 */
void customThresholdPolarity(const cv::Mat &src, cv::Mat &dst, int threshold, bool darkForeground) {
    dst = cv::Mat::zeros(src.size(), CV_8UC1);
    for (int r = 0; r < src.rows; r++) {
        const uchar *srcRow = src.ptr<uchar>(r);
        uchar *dstRow = dst.ptr<uchar>(r);
        for (int c = 0; c < src.cols; c++) {
            if (darkForeground) {
                dstRow[c] = (srcRow[c] < threshold) ? 255 : 0;
            } else {
                dstRow[c] = (srcRow[c] >= threshold) ? 255 : 0;
            }
        }
    }
}

} // namespace

/**
 * @brief Computes a threshold value using a 2-cluster ISODATA-style iteration.
 * @param gray Input grayscale image.
 * @return Threshold value computed from sampled image intensities.
 */
int computeISODATAThreshold(const cv::Mat &gray) {
    if (gray.empty()) return 128;

    // Sample 1/16 of pixels
    std::vector<uchar> samples;
    samples.reserve((gray.rows / 4 + 1) * (gray.cols / 4 + 1));
    for (int r = 0; r < gray.rows; r += 4) {
        const uchar *row = gray.ptr<uchar>(r);
        for (int c = 0; c < gray.cols; c += 4) {
            samples.push_back(row[c]);
        }
    }

    if (samples.empty()) return 128;

    double mu1 = 64.0, mu2 = 192.0;

    for (int iter = 0; iter < 100; iter++) {
        double sum1 = 0, sum2 = 0;
        int count1 = 0, count2 = 0;

        for (uchar val : samples) {
            if (std::abs((double)val - mu1) < std::abs((double)val - mu2)) {
                sum1 += val;
                count1++;
            } else {
                sum2 += val;
                count2++;
            }
        }

        double newMu1 = count1 > 0 ? sum1 / count1 : mu1;
        double newMu2 = count2 > 0 ? sum2 / count2 : mu2;

        if (std::abs(newMu1 - mu1) < 0.5 && std::abs(newMu2 - mu2) < 0.5) break;

        mu1 = newMu1;
        mu2 = newMu2;
    }

    return (int)((mu1 + mu2) / 2.0);
}

/**
 * @brief Applies fixed thresholding where dark pixels are treated as foreground.
 * @param src Input single-channel image.
 * @param dst Output binary image with foreground set to 255.
 * @param threshold Threshold value for foreground/background separation.
 * @return None.
 */
void customThreshold(const cv::Mat &src, cv::Mat &dst, int threshold) {
    dst = cv::Mat::zeros(src.size(), CV_8UC1);
    for (int r = 0; r < src.rows; r++) {
        const uchar *srcRow = src.ptr<uchar>(r);
        uchar *dstRow = dst.ptr<uchar>(r);
        for (int c = 0; c < src.cols; c++) {
            dstRow[c] = (srcRow[c] < threshold) ? 255 : 0;
        }
    }
}

/**
 * @brief Runs full thresholding with auto-selected polarity based on mask quality.
 * @param frame Input BGR frame.
 * @return Best-scoring binary mask candidate.
 */
cv::Mat thresholdFrame(const cv::Mat &frame) {
    cv::Mat thresholdSource = buildThresholdSource(frame);
    int thresh = computeISODATAThreshold(thresholdSource);

    cv::Mat darkForeground, brightForeground;
    customThresholdPolarity(thresholdSource, darkForeground, thresh, true);
    customThresholdPolarity(thresholdSource, brightForeground, thresh, false);

    double darkPenalty = maskPenalty(darkForeground);
    double brightPenalty = maskPenalty(brightForeground);
    return (darkPenalty <= brightPenalty) ? darkForeground : brightForeground;
}
