#pragma once
#include <string>
#include <vector>
#include "vision.h"

std::vector<double> featureToVector(const FeatureVector &feat);
std::vector<TrainingEntry> loadTrainingDB(const std::string &filename);
void appendTrainingEntry(const std::string &filename, const TrainingEntry &entry);
std::vector<double> computeStdDevs(const std::vector<TrainingEntry> &db);
double scaledEuclidean(const std::vector<double> &a, const std::vector<double> &b, const std::vector<double> &stddevs);
std::string classifyNearest(const FeatureVector &feat, const std::vector<TrainingEntry> &db, double &minDist);
void printConfusionMatrix(const std::vector<std::string> &trueLabels, const std::vector<std::string> &predLabels);
