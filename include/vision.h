/**
 * @file vision.h
 * @brief Shared data structures for region geometry, hand-crafted features, and embeddings.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#pragma once
#include <string>
#include <vector>

/**
 * @brief Geometry and pixel statistics for one connected region.
 */
struct RegionStats {
    /** Region label ID in the label image. */
    int label;
    /** Number of foreground pixels in the region. */
    int area;
    /** Region centroid x and y coordinates in image space. */
    double cx, cy;
    /** Axis-aligned bounding extents in row/column coordinates. */
    int minRow, maxRow, minCol, maxCol;
};

/**
 * @brief Hand-crafted descriptor values computed for one region.
 */
struct FeatureVector {
    /** Region area divided by oriented bounding-box area. */
    double percentFilled;
    /** Ratio of larger OBB side to smaller OBB side. */
    double aspectRatio;
    /** Log-transformed Hu moments. */
    double hu[7];
    /** Principal-axis orientation in radians. */
    double theta;
    /** OBB projections on principal and secondary axes. */
    float minE1, maxE1, minE2, maxE2;
};

/**
 * @brief Labeled training sample for hand-crafted feature classification.
 */
struct TrainingEntry {
    /** Class label. */
    std::string label;
    /** Feature values associated with the label. */
    FeatureVector features;
};

/**
 * @brief Labeled training sample for embedding-based classification.
 */
struct EmbeddingEntry {
    /** Class label. */
    std::string label;
    /** Raw embedding vector values. */
    std::vector<float> embedding;
};
