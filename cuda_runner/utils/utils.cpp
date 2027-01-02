#include "utils.hpp"

#include <iostream>

namespace utils
{
    ScopedTimer::ScopedTimer(int64_t *elapsed)
        : elapsed_(elapsed)
    {
    }

    ScopedTimer::~ScopedTimer()
    {
        auto elapsed = std::chrono::steady_clock::now() - start_;
        *elapsed_ = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
        std::cout << "elapsed: " << *elapsed_ << " us\n";
    }

    void print_array(const std::vector<float> &arr)
    {
        for (const auto &item : arr)
        {
            std::cout << item << std::endl;
        }
    }
}