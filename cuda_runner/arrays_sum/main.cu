#include "cpu.hpp"
#include "gpu.cuh"
#include "utils.hpp"

struct ElapsedRecords
{
       int64_t cpu_time_;
       int64_t gpu_time_;
};

ElapsedRecords run_measure(const int count)
{
       ElapsedRecords record;

       std::vector<float> a(count, 1.0f);
       std::vector<float> b(count, 2.0f);

       {
              utils::ScopedTimer timer(&record.cpu_time_);
              auto result = cpu::sum_arrays<float>(a, b);
       }

       {
              utils::ScopedTimer timer(&record.gpu_time_);
              auto gpu_result = gpu::sum_arrays<float>(a, b);
       }

       return record;
}

#include <iostream>

int main()
{
       std::vector<ElapsedRecords> records;

       for (auto i = 1; i < 10; ++i)
       {
              records.push_back(run_measure(std::pow(10, i)));
       }

       for (const auto &record : records)
       {
              std::cout << "cpu: " << record.cpu_time_ << " gpu: " << record.gpu_time_ << std::endl;
       }

       return 0;
}