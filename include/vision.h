#pragma once
#include <string>
#include <vector>

struct RegionStats {
    int label;
    int area;
    double cx, cy;
    int minRow, maxRow, minCol, maxCol;
};

struct FeatureVector {
    double percentFilled;
    double aspectRatio;
    double hu[7];
    double theta;
    float minE1, maxE1, minE2, maxE2;
};

struct TrainingEntry {
    std::string label;
    FeatureVector features;
};

struct EmbeddingEntry {
    std::string label;
    std::vector<float> embedding;
};
