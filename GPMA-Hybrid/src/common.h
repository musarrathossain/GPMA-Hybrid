#pragma once
#include <cstdint>
#include <iostream>

// Define key and value types
using KEY_TYPE = uint64_t;
using VALUE_TYPE = uint32_t;
using SIZE_TYPE = size_t;

// Device tags for template specialization
struct CPU {};
struct GPU {};

// Constants (tunable parameters)
constexpr double DENSITY_LOWER_THRES_LEAF = 0.08;
constexpr double DENSITY_LOWER_THRES_ROOT = 0.42;
constexpr double DENSITY_UPPER_THRES_LEAF = 0.92;
constexpr double DENSITY_UPPER_THRES_ROOT = 0.84;

// GPU Factor for load balancing (tunable)
constexpr size_t GPU_FACTOR = 7;
