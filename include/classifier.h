/**
 * @file classifier.h
 * @brief Feature database I/O and nearest-neighbor classification helpers.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#pragma once
#include <string>
#include <vector>
#include "vision.h"

/**
 * @brief Converts a feature struct into a flattened numeric vector.
 * @param feat Input feature values for one object region.
 * @return 9-element vector: fill, aspect ratio, and 7 Hu moments.
 */
std::vector<double> featureToVector(const FeatureVector &feat);

/**
 * @brief Loads labeled hand-crafted feature vectors from a CSV file.
 * @param filename Path to the feature database CSV.
 * @return Vector of training entries loaded from disk (empty if file cannot be read).
 */
std::vector<TrainingEntry> loadTrainingDB(const std::string &filename);

/**
 * @brief Appends one labeled feature vector to the CSV database.
 * @param filename Path to the feature database CSV.
 * @param entry Training entry to write.
 * @return None.
 */
void appendTrainingEntry(const std::string &filename, const TrainingEntry &entry);

/**
 * @brief Computes per-dimension standard deviations across the training set.
 * @param db Training database entries.
 * @return Standard deviation vector aligned with the flattened feature layout.
 */
std::vector<double> computeStdDevs(const std::vector<TrainingEntry> &db);

/**
 * @brief Computes scaled Euclidean distance between two feature vectors.
 * @param a First feature vector.
 * @param b Second feature vector.
 * @param stddevs Per-dimension scaling values (standard deviations).
 * @return Distance score where lower values indicate higher similarity.
 */
double scaledEuclidean(const std::vector<double> &a, const std::vector<double> &b, const std::vector<double> &stddevs);

/**
 * @brief Classifies an object by nearest neighbor in hand-crafted feature space.
 * @param feat Query feature vector.
 * @param db Labeled training database.
 * @param minDist Output minimum distance to the selected nearest neighbor.
 * @return Predicted label, or "unknown" when classification cannot be performed.
 */
std::string classifyNearest(const FeatureVector &feat, const std::vector<TrainingEntry> &db, double &minDist);

/**
 * @brief Prints a confusion matrix to standard output.
 * @param trueLabels Ground-truth labels.
 * @param predLabels Predicted labels aligned by index with trueLabels.
 * @return None.
 */
void printConfusionMatrix(const std::vector<std::string> &trueLabels, const std::vector<std::string> &predLabels);
