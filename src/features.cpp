/**
 * @file features.cpp
 * @brief Hand-crafted feature extraction and region-geometry visualization routines.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#include "features.h"
#include <cmath>

/**
 * @brief Extracts a binary mask image containing only one labeled region.
 * @param labeledImage Input CV_32SC1 connected-components label image.
 * @param label Label value to isolate.
 * @return Single-channel mask with selected pixels set to 255 and others set to 0.
 */
cv::Mat extractRegionMask(const cv::Mat &labeledImage, int label) {
    cv::Mat mask = cv::Mat::zeros(labeledImage.size(), CV_8UC1);
    for (int r = 0; r < labeledImage.rows; r++) {
        const int *lrow = labeledImage.ptr<int>(r);
        uchar *mrow = mask.ptr<uchar>(r);
        for (int c = 0; c < labeledImage.cols; c++) {
            if (lrow[c] == label) mrow[c] = 255;
        }
    }
    return mask;
}

/**
 * @brief Computes geometric and moment-based descriptors for a region.
 * @param labeledImage Input CV_32SC1 label image.
 * @param binaryImage Input binary image associated with the labeled image.
 * @param region Region statistics describing the target region.
 * @return Populated feature descriptor containing orientation, OBB extents, and Hu moments.
 */
FeatureVector computeFeatures(const cv::Mat &labeledImage, const cv::Mat &binaryImage, const RegionStats &region) {
    FeatureVector feat;

    // Extract region mask
    cv::Mat mask = extractRegionMask(labeledImage, region.label);

    // Compute moments using OpenCV
    cv::Moments m = cv::moments(mask, true);

    // Orientation (angle of axis of least second central moment)
    double mu20 = m.mu20 / m.m00;
    double mu02 = m.mu02 / m.m00;
    double mu11 = m.mu11 / m.m00;
    feat.theta = 0.5 * std::atan2(2.0 * mu11, mu20 - mu02);

    // Eigenvector directions for oriented bounding box
    double cosT = std::cos(feat.theta);
    double sinT = std::sin(feat.theta);

    // Project all region pixels onto principal axes
    float minE1 = 1e9, maxE1 = -1e9;
    float minE2 = 1e9, maxE2 = -1e9;

    for (int r = 0; r < mask.rows; r++) {
        const uchar *mrow = mask.ptr<uchar>(r);
        for (int c = 0; c < mask.cols; c++) {
            if (mrow[c] == 0) continue;
            double dx = c - region.cx;
            double dy = r - region.cy;

            // Project onto primary axis (eigenvector 1)
            float e1 = (float)(dx * cosT + dy * sinT);
            // Project onto secondary axis (eigenvector 2)
            float e2 = (float)(-dx * sinT + dy * cosT);

            if (e1 < minE1) minE1 = e1;
            if (e1 > maxE1) maxE1 = e1;
            if (e2 < minE2) minE2 = e2;
            if (e2 > maxE2) maxE2 = e2;
        }
    }

    feat.minE1 = minE1;
    feat.maxE1 = maxE1;
    feat.minE2 = minE2;
    feat.maxE2 = maxE2;

    // Oriented bounding box dimensions
    float obbWidth = maxE1 - minE1;
    float obbHeight = maxE2 - minE2;

    // Percent filled: ratio of region area to oriented bounding box area
    double obbArea = (double)obbWidth * (double)obbHeight;
    feat.percentFilled = (obbArea > 0) ? region.area / obbArea : 0;

    // Aspect ratio: width / height of oriented bounding box (always >= 1)
    if (obbHeight > 0 && obbWidth > 0) {
        feat.aspectRatio = (obbWidth >= obbHeight) ? obbWidth / obbHeight : obbHeight / obbWidth;
    } else {
        feat.aspectRatio = 1.0;
    }

    // Hu moments (log-transformed for scale invariance)
    double huMoments[7];
    cv::HuMoments(m, huMoments);
    for (int i = 0; i < 7; i++) {
        feat.hu[i] = (huMoments[i] != 0) ? -std::copysign(1.0, huMoments[i]) * std::log10(std::abs(huMoments[i])) : 0;
    }

    return feat;
}

/**
 * @brief Draws the principal axis and centroid for a region.
 * @param display Input/output image where the overlay is drawn.
 * @param region Region statistics with centroid coordinates.
 * @param feat Feature descriptor containing orientation angle.
 * @param color Color used for line and centroid marker.
 * @return None.
 */
void drawAxis(cv::Mat &display, const RegionStats &region, const FeatureVector &feat, const cv::Scalar &color) {
    double len = 80.0;
    double cosT = std::cos(feat.theta);
    double sinT = std::sin(feat.theta);

    cv::Point2d center(region.cx, region.cy);
    cv::Point2d p1(region.cx + len * cosT, region.cy + len * sinT);
    cv::Point2d p2(region.cx - len * cosT, region.cy - len * sinT);

    cv::line(display, p1, p2, color, 2);
    cv::circle(display, center, 4, color, -1);
}

/**
 * @brief Draws the oriented bounding box for a region.
 * @param display Input/output image where the bounding box is drawn.
 * @param region Region statistics containing centroid coordinates.
 * @param feat Feature descriptor with oriented projection extents.
 * @param color Color used for bounding-box edges.
 * @return None.
 */
void drawOrientedBBox(cv::Mat &display, const RegionStats &region, const FeatureVector &feat, const cv::Scalar &color) {
    double cosT = std::cos(feat.theta);
    double sinT = std::sin(feat.theta);
    double cx = region.cx;
    double cy = region.cy;

    // Four corners of the oriented bounding box
    float e1vals[2] = {feat.minE1, feat.maxE1};
    float e2vals[2] = {feat.minE2, feat.maxE2};

    cv::Point2d corners[4];
    int idx = 0;
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            double x = cx + e1vals[i] * cosT - e2vals[j] * sinT;
            double y = cy + e1vals[i] * sinT + e2vals[j] * cosT;
            corners[idx++] = cv::Point2d(x, y);
        }
    }

    // Draw lines connecting corners: 0-1, 1-3, 3-2, 2-0
    cv::line(display, corners[0], corners[1], color, 2);
    cv::line(display, corners[1], corners[3], color, 2);
    cv::line(display, corners[3], corners[2], color, 2);
    cv::line(display, corners[2], corners[0], color, 2);
}
