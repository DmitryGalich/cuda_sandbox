#include "cpu.hpp"
#include "gpu.cuh"
#include "utils.hpp"

int main()
{
       const int count = 10'000'000'000'000;

       std::vector<float> a(count, 1.0f);
       std::vector<float> b(count, 2.0f);
       // std::vector<float> result;
       // {
       //        utils::ScopedTimer timer;
       //        auto status = cpu::sum_arrays<float>(a, b, result);
       // }

       // std::vector<int> a(count, 1);
       // std::vector<int> b(count, 2);
       // {
       //        utils::ScopedTimer timer;
       //        auto result = cpu::sum_arrays<int>(a, b);
       // }

       {
              utils::ScopedTimer timer;
              auto gpu_result = gpu::sum_arrays<float>(a, b);
       }

       return 0;
}