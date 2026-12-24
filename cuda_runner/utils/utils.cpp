#include "utils.hpp"

#include <iostream>

namespace utils
{

    ScopedTimer::~ScopedTimer()
    {
        auto elapsed = std::chrono::steady_clock::now() - start;
        auto us = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
        std::cout << "elapsed: " << us << " us\n";
    }

    void print_array(const std::vector<float> &arr)
    {
        for (const auto &item : arr)
        {
            std::cout << item << std::endl;
        }
    }
}