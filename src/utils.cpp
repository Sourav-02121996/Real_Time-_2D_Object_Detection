/**
 * @file utils.cpp
 * @brief Small helper functions for timestamps and console label entry.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#include "utils.h"
#include <chrono>
#include <iomanip>
#include <sstream>
#include <iostream>

/**
 * @brief Generates a local-time timestamp for naming output files.
 * @return Timestamp in `YYYYMMDD_HHMMSS` format.
 */
std::string getTimestamp() {
    auto now = std::chrono::system_clock::now();
    auto time = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss;
    ss << std::put_time(std::localtime(&time), "%Y%m%d_%H%M%S");
    return ss.str();
}

/**
 * @brief Prompts the user to type a label on stdin.
 * @return Label string entered by the user (possibly empty).
 */
std::string promptForLabel() {
    std::string label;
    std::cout << "Enter object label: ";
    std::getline(std::cin, label);
    return label;
}
