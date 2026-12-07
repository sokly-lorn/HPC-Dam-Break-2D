#pragma once

#include "config.hpp"

#include <string>
#include <vector>

// Write raw binary fields (h, hu, hv, b) and matching JSON metadata to output_dir.
// Arrays are stored in row-major order with x (i) as the unit-stride inner index
// and optional ng ghost cells on every side: index(i, j) = j * (nx + 2*ng) + i.
// Returns the path to the written JSON metadata file.
std::string write_snapshot(
    const Config& cfg,
    int snapshot_index,
    int step,
    double time,
    const std::vector<double>& h,
    const std::vector<double>& hu,
    const std::vector<double>& hv,
    const std::vector<double>& b,
    int ng = 0
);
