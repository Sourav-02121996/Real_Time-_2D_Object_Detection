#include "segmentation.h"
#include <unordered_map>
#include <algorithm>

// Union-Find with path compression and union by rank
class UnionFind {
public:
    std::unordered_map<int, int> parent;
    std::unordered_map<int, int> rank;

    int find(int x) {
        if (parent.find(x) == parent.end()) {
            parent[x] = x;
            rank[x] = 0;
        }
        if (parent[x] != x) {
            parent[x] = find(parent[x]);
        }
        return parent[x];
    }

    void unite(int x, int y) {
        int rx = find(x), ry = find(y);
        if (rx == ry) return;
        if (rank[rx] < rank[ry]) std::swap(rx, ry);
        parent[ry] = rx;
        if (rank[rx] == rank[ry]) rank[rx]++;
    }
};

// Two-pass connected components algorithm (from scratch)
// Returns the number of regions found
int twoPassConnectedComponents(const cv::Mat &binary, cv::Mat &labels, std::vector<RegionStats> &stats) {
    int rows = binary.rows;
    int cols = binary.cols;
    labels = cv::Mat::zeros(rows, cols, CV_32SC1);
    UnionFind uf;
    int nextLabel = 1;

    // Pass 1: assign provisional labels
    for (int r = 0; r < rows; r++) {
        const uchar *brow = binary.ptr<uchar>(r);
        int *lrow = labels.ptr<int>(r);
        for (int c = 0; c < cols; c++) {
            if (brow[c] == 0) continue; // background

            int left = (c > 0) ? lrow[c - 1] : 0;
            int top = (r > 0) ? labels.ptr<int>(r - 1)[c] : 0;

            if (left == 0 && top == 0) {
                lrow[c] = nextLabel;
                uf.find(nextLabel); // initialize in UF
                nextLabel++;
            } else if (left != 0 && top == 0) {
                lrow[c] = left;
            } else if (left == 0 && top != 0) {
                lrow[c] = top;
            } else {
                // Both neighbors have labels
                int minLabel = std::min(left, top);
                lrow[c] = minLabel;
                uf.unite(left, top);
            }
        }
    }

    // Pass 2: resolve equivalences and remap to contiguous labels
    std::unordered_map<int, int> remap;
    int finalLabel = 0;

    for (int r = 0; r < rows; r++) {
        int *lrow = labels.ptr<int>(r);
        for (int c = 0; c < cols; c++) {
            if (lrow[c] == 0) continue;
            int root = uf.find(lrow[c]);
            if (remap.find(root) == remap.end()) {
                finalLabel++;
                remap[root] = finalLabel;
            }
            lrow[c] = remap[root];
        }
    }

    // Compute region statistics
    stats.clear();
    stats.resize(finalLabel);
    for (int i = 0; i < finalLabel; i++) {
        stats[i].label = i + 1;
        stats[i].area = 0;
        stats[i].cx = 0;
        stats[i].cy = 0;
        stats[i].minRow = rows;
        stats[i].maxRow = 0;
        stats[i].minCol = cols;
        stats[i].maxCol = 0;
    }

    for (int r = 0; r < rows; r++) {
        const int *lrow = labels.ptr<int>(r);
        for (int c = 0; c < cols; c++) {
            int lab = lrow[c];
            if (lab == 0) continue;
            RegionStats &s = stats[lab - 1];
            s.area++;
            s.cx += c;
            s.cy += r;
            if (r < s.minRow) s.minRow = r;
            if (r > s.maxRow) s.maxRow = r;
            if (c < s.minCol) s.minCol = c;
            if (c > s.maxCol) s.maxCol = c;
        }
    }

    for (auto &s : stats) {
        if (s.area > 0) {
            s.cx /= s.area;
            s.cy /= s.area;
        }
    }

    return finalLabel;
}

// Colorize regions with evenly-spaced HSV hues
cv::Mat colorizeRegions(const cv::Mat &labels, int numRegions) {
    cv::Mat color(labels.size(), CV_8UC3, cv::Scalar(0, 0, 0));
    if (numRegions == 0) return color;

    for (int r = 0; r < labels.rows; r++) {
        const int *lrow = labels.ptr<int>(r);
        cv::Vec3b *crow = color.ptr<cv::Vec3b>(r);
        for (int c = 0; c < labels.cols; c++) {
            int lab = lrow[c];
            if (lab == 0) continue;
            int hue = (int)(180.0 * (lab - 1) / numRegions);
            crow[c] = cv::Vec3b(hue, 255, 200);
        }
    }

    cv::Mat bgr;
    cv::cvtColor(color, bgr, cv::COLOR_HSV2BGR);
    return bgr;
}

// Remove regions smaller than minArea
void filterSmallRegions(cv::Mat &labels, std::vector<RegionStats> &stats, int minArea) {
    std::vector<bool> keep(stats.size(), true);
    for (size_t i = 0; i < stats.size(); i++) {
        if (stats[i].area < minArea) {
            keep[i] = false;
        }
    }

    // Rebuild remap: old label → new label (0 if removed)
    std::unordered_map<int, int> remap;
    int newLabel = 0;
    std::vector<RegionStats> newStats;
    for (size_t i = 0; i < stats.size(); i++) {
        if (keep[i]) {
            newLabel++;
            remap[stats[i].label] = newLabel;
            RegionStats ns = stats[i];
            ns.label = newLabel;
            newStats.push_back(ns);
        } else {
            remap[stats[i].label] = 0;
        }
    }

    // Remap label image
    for (int r = 0; r < labels.rows; r++) {
        int *lrow = labels.ptr<int>(r);
        for (int c = 0; c < labels.cols; c++) {
            if (lrow[c] != 0) {
                lrow[c] = remap[lrow[c]];
            }
        }
    }

    stats = newStats;
}
