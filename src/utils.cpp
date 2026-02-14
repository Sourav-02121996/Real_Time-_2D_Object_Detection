#include "utils.h"
#include <chrono>
#include <iomanip>
#include <sstream>
#include <iostream>

// Get current timestamp string for filenames
std::string getTimestamp() {
    auto now = std::chrono::system_clock::now();
    auto time = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss;
    ss << std::put_time(std::localtime(&time), "%Y%m%d_%H%M%S");
    return ss.str();
}

// Prompt user for an object label via terminal
std::string promptForLabel() {
    std::string label;
    std::cout << "Enter object label: ";
    std::getline(std::cin, label);
    return label;
}
