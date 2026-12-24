#pragma once

#include <chrono>
#include <vector>

namespace utils
{
    struct ScopedTimer
    {
        std::chrono::steady_clock::time_point start{std::chrono::steady_clock::now()};

    public:
        ~ScopedTimer();
    };

    void print_array(const std::vector<float> &arr);

} // namespace utils
