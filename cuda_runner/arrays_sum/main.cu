#include <cuda_runtime.h>
#include <cstdio>
#include <iostream>
#include <vector>

#include "cuda_utils.h"
#include "utils.h"

void print_array(const std::vector<float> &arr)
{
       for (const auto &item : arr)
       {
              std::cout << item << std::endl;
       }
}

void add_arrays_on_cpu(const std::vector<float> &a,
                       const std::vector<float> &b,
                       std::vector<float> &result)
{
       const std::vector<float> *first = (a.size() >= b.size()) ? &a : &b;
       const std::vector<float> *second = (first == &a) ? &b : &a;

       result.resize(first->size(), 0.0f);

       for (auto i = 0; i < first->size(); ++i)
       {
              result.at(i) = first->at(i);

              if (i < second->size())
                     result.at(i) += second->at(i);
       }
}

int main()
{
       const int count = 10'000'000;
       const size_t bytes = count * sizeof(float);

       std::vector<float> a(count, 1.0f);
       std::vector<float> b(count, 2.0f);

       std::vector<float> result;
       {
              utils::ScopedTimer timer;
              add_arrays_on_cpu(a, b, result);
       }

       std::vector<float> gpu_result(count, 0.0f);

       return 0;
}