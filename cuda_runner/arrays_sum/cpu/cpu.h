#pragma once

#include <vector>

namespace cpu
{
    void add_arrays(const std::vector<float> &a,
                    const std::vector<float> &b,
                    std::vector<float> &result);
}