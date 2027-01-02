#include "cpu.hpp"
#include "gpu.cuh"
#include "utils.hpp"

struct ElapsedRecords
{
       int count_;
       int64_t cpu_time_;
       gpu_utils::GpuMetrics gpu_metrics_;
};

ElapsedRecords run_measure(const int count)
{
       ElapsedRecords record;
       record.count_ = count;

       std::vector<float> a(count, 1.0f);
       std::vector<float> b(count, 2.0f);

       {
              utils::ScopedTimer timer(&record.cpu_time_);
              auto result = cpu::sum_arrays<float>(a, b);
       }

       {
              auto gpu_result = gpu::sum_arrays<float>(a, b, record.gpu_metrics_);
       }

       return record;
}

#include <iostream>

int main()
{
       // Context init
       cudaFree(0);
       // Warmup
       run_measure(1000);

       std::vector<ElapsedRecords> records;

       for (auto i = 1; i < 9; ++i)
       {
              records.push_back(run_measure(std::pow(10, i)));
       }

       for (const auto &record : records)
       {
              double cpu_ms = record.cpu_time_ / 1000.0;
              std::cout << "N: 10^" << static_cast<int>(std::log10(record.count_))
                        << " | CPU: " << cpu_ms << " ms"
                        << " | GPU Kernel: " << record.gpu_metrics_.kernel_ms << " ms"
                        << " | H2D: " << record.gpu_metrics_.h2d_ms << " ms"
                        << " | D2H: " << record.gpu_metrics_.d2h_ms << " ms\n";
       }

       return 0;
}