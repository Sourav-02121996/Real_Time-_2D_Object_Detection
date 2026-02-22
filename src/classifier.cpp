/**
 * @file classifier.cpp
 * @brief Training-database management and nearest-neighbor classification logic.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#include "classifier.h"
#include <fstream>
#include <sstream>
#include <cmath>
#include <iostream>
#include <set>
#include <map>
#include <iomanip>

/**
 * @brief Flattens a FeatureVector into a fixed-length numeric descriptor.
 * @param feat Input feature descriptor.
 * @return 9-element vector with fill ratio, aspect ratio, and seven Hu moments.
 */
std::vector<double> featureToVector(const FeatureVector &feat) {
    std::vector<double> v(9);
    v[0] = feat.percentFilled;
    v[1] = feat.aspectRatio;
    for (int i = 0; i < 7; i++) {
        v[2 + i] = feat.hu[i];
    }
    return v;
}

/**
 * @brief Loads labeled feature records from a CSV training database.
 * @param filename Path to the CSV file.
 * @return Vector of parsed training entries; empty if file open fails.
 */
std::vector<TrainingEntry> loadTrainingDB(const std::string &filename) {
    std::vector<TrainingEntry> db;
    std::ifstream file(filename);
    if (!file.is_open()) return db;

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        TrainingEntry entry;
        std::getline(ss, entry.label, ',');

        std::string val;
        std::getline(ss, val, ','); entry.features.percentFilled = std::stod(val);
        std::getline(ss, val, ','); entry.features.aspectRatio = std::stod(val);
        for (int i = 0; i < 7; i++) {
            std::getline(ss, val, ',');
            entry.features.hu[i] = std::stod(val);
        }
        db.push_back(entry);
    }
    return db;
}

/**
 * @brief Appends one labeled feature record to the CSV training database.
 * @param filename Path to the CSV file.
 * @param entry Training record to append.
 * @return None.
 */
void appendTrainingEntry(const std::string &filename, const TrainingEntry &entry) {
    std::ofstream file(filename, std::ios::app);
    file << entry.label
         << "," << entry.features.percentFilled
         << "," << entry.features.aspectRatio;
    for (int i = 0; i < 7; i++) {
        file << "," << entry.features.hu[i];
    }
    file << "\n";
    file.close();
}

/**
 * @brief Computes per-dimension standard deviations for feature scaling.
 * @param db Training database entries.
 * @return Vector of standard deviations matching the flattened descriptor layout.
 */
std::vector<double> computeStdDevs(const std::vector<TrainingEntry> &db) {
    int n = 9;
    std::vector<double> mean(n, 0.0), var(n, 0.0);

    for (const auto &entry : db) {
        std::vector<double> v = featureToVector(entry.features);
        for (int i = 0; i < n; i++) mean[i] += v[i];
    }
    for (int i = 0; i < n; i++) mean[i] /= db.size();

    for (const auto &entry : db) {
        std::vector<double> v = featureToVector(entry.features);
        for (int i = 0; i < n; i++) {
            double diff = v[i] - mean[i];
            var[i] += diff * diff;
        }
    }

    std::vector<double> stddevs(n);
    for (int i = 0; i < n; i++) {
        stddevs[i] = std::sqrt(var[i] / db.size());
        if (stddevs[i] < 1e-6) stddevs[i] = 1e-6; // clamp
    }
    return stddevs;
}

/**
 * @brief Computes Euclidean distance after per-dimension scaling.
 * @param a First feature vector.
 * @param b Second feature vector.
 * @param stddevs Per-dimension scale values.
 * @return Scaled Euclidean distance.
 */
double scaledEuclidean(const std::vector<double> &a, const std::vector<double> &b, const std::vector<double> &stddevs) {
    double sum = 0;
    for (size_t i = 0; i < a.size(); i++) {
        double diff = (a[i] - b[i]) / stddevs[i];
        sum += diff * diff;
    }
    return std::sqrt(sum);
}

/**
 * @brief Classifies a query region by nearest neighbor in normalized feature space.
 * @param feat Query feature descriptor.
 * @param db Labeled training database.
 * @param minDist Output minimum distance to the nearest neighbor.
 * @return Predicted class label, or "unknown" if DB is empty.
 */
std::string classifyNearest(const FeatureVector &feat, const std::vector<TrainingEntry> &db, double &minDist) {
    if (db.empty()) return "unknown";

    std::vector<double> stddevs = computeStdDevs(db);
    std::vector<double> query = featureToVector(feat);

    std::string bestLabel = "unknown";
    minDist = 1e30;

    for (const auto &entry : db) {
        std::vector<double> candidate = featureToVector(entry.features);
        double dist = scaledEuclidean(query, candidate, stddevs);
        if (dist < minDist) {
            minDist = dist;
            bestLabel = entry.label;
        }
    }
    return bestLabel;
}

/**
 * @brief Prints a confusion matrix to stdout for evaluation.
 * @param trueLabels Ground-truth labels.
 * @param predLabels Predicted labels aligned index-wise to trueLabels.
 * @return None.
 */
void printConfusionMatrix(const std::vector<std::string> &trueLabels, const std::vector<std::string> &predLabels) {
    std::set<std::string> labelSet(trueLabels.begin(), trueLabels.end());
    std::vector<std::string> labels(labelSet.begin(), labelSet.end());
    std::sort(labels.begin(), labels.end());

    int n = labels.size();
    std::map<std::string, int> labelIndex;
    for (int i = 0; i < n; i++) labelIndex[labels[i]] = i;

    std::vector<std::vector<int>> matrix(n, std::vector<int>(n, 0));
    for (size_t i = 0; i < trueLabels.size(); i++) {
        int ti = labelIndex[trueLabels[i]];
        int pi = labelIndex[predLabels[i]];
        matrix[ti][pi]++;
    }

    // Print header
    std::cout << std::setw(15) << "True\\Pred";
    for (const auto &l : labels) std::cout << std::setw(12) << l;
    std::cout << "\n";

    for (int i = 0; i < n; i++) {
        std::cout << std::setw(15) << labels[i];
        for (int j = 0; j < n; j++) {
            std::cout << std::setw(12) << matrix[i][j];
        }
        std::cout << "\n";
    }
}
