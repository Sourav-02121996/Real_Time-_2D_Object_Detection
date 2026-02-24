/**
 * @file utils.h
 * @brief General utility helpers for timestamping and user label input.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#pragma once
#include <string>

/**
 * @brief Builds a timestamp string suitable for file naming.
 * @return Current local time encoded as YYYYMMDD_HHMMSS.
 */
std::string getTimestamp();

/**
 * @brief Prompts on stdin/stdout and reads an object label.
 * @return User-provided label string (possibly empty).
 */
std::string promptForLabel();
