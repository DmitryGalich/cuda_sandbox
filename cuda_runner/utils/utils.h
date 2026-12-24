#pragma once

#include <chrono>
#include <iostream>
#include <string_view>

namespace utils
{
    struct ScopedTimer
    {
        std::chrono::steady_clock::time_point start{std::chrono::steady_clock::now()};

        ~ScopedTimer()
        {
            auto elapsed = std::chrono::steady_clock::now() - start;
            auto us = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
            std::cout << "elapsed: " << us << " us\n";
        }
    };

} // namespace utils
