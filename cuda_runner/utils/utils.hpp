#pragma once

#include <chrono>
#include <vector>

namespace utils
{
    struct ScopedTimer
    {
        std::chrono::steady_clock::time_point start_{std::chrono::steady_clock::now()};
        int64_t *elapsed_{nullptr};

    public:
        ScopedTimer(int64_t *elapsed = nullptr);
        ~ScopedTimer();
    };

    void print_array(const std::vector<float> &arr);

} // namespace utils
