#include "thresholding.h"

// ISODATA thresholding algorithm (from scratch)
// 1. Sample every 16th pixel from grayscale image
// 2. Initialize mu1=64, mu2=192
// 3. Iterate K-means with K=2: classify each sample to nearest mean, recompute means
// 4. Converge when means change less than 0.5
// 5. Return threshold = (mu1+mu2)/2

int computeISODATAThreshold(const cv::Mat &gray) {
    // Sample 1/16 of pixels
    std::vector<uchar> samples;
    for (int r = 0; r < gray.rows; r += 4) {
        const uchar *row = gray.ptr<uchar>(r);
        for (int c = 0; c < gray.cols; c += 4) {
            samples.push_back(row[c]);
        }
    }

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

// Custom threshold - from scratch, no cv::threshold
// Dark objects become white foreground (255), bright background becomes 0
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

// Full thresholding pipeline: grayscale → blur → ISODATA → apply threshold
cv::Mat thresholdFrame(const cv::Mat &frame) {
    cv::Mat gray, blurred;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 0);

    int thresh = computeISODATAThreshold(blurred);

    cv::Mat binary;
    customThreshold(blurred, binary, thresh);
    return binary;
}
