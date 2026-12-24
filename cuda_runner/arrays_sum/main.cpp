#include "cpu.hpp"
#include "gpu.cuh"
#include "utils.hpp"

int main()
{
       const int count = 10'000'000;
       const size_t bytes = count * sizeof(float);

       std::vector<float> a(count, 1.0f);
       std::vector<float> b(count, 2.0f);

       std::vector<float> result;
       {
              utils::ScopedTimer timer;
              cpu::add_arrays(a, b, result);
       }

       std::vector<float> gpu_result(count, 0.0f);

       return 0;
}