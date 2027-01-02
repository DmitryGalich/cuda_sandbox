#pragma once

#include <concepts>
#include <vector>
#include <span>

#include "cuda_utils.cuh"

namespace gpu
{
    template <typename T>
    concept Addable = requires(T a, T b) {
        { a + b } -> std::convertible_to<T>;
    };

    namespace detail
    {
        template <gpu::Addable T>
        __global__ void sum_arrays(const T *a, const T *b, T *result, int n)
        {
            size_t i = blockIdx.x * blockDim.x + threadIdx.x;

            if (i < n)
            {
                result[i] = a[i] + b[i];
            }
        }
    }

    template <Addable T>
    std::vector<T> sum_arrays(const std::span<const T> a,
                              const std::span<const T> b,
                              gpu_utils::GpuMetrics &metrics)
    {
        const auto get_size_in_bytes = [](const std::span<const T> arr)
        {
            return arr.size() * sizeof(T);
        };

        const auto [bigger, smaller] = (a.size() >= b.size()) ? std::pair{a, b} : std::pair{b, a};

        if (smaller.empty())
        {
            return std::vector<T>(bigger.begin(), bigger.end());
        }

        cudaEvent_t start, stop_h2d, stop_kernel, stop_d2h;
        cudaEventCreate(&start);
        cudaEventCreate(&stop_h2d);
        cudaEventCreate(&stop_kernel);
        cudaEventCreate(&stop_d2h);

        T *d_a, *d_b, *d_result;

        cudaMalloc(&d_a, get_size_in_bytes(a));
        cudaMalloc(&d_b, get_size_in_bytes(b));
        cudaMalloc(&d_result, get_size_in_bytes(bigger));

        cudaEventRecord(start);
        cudaMemcpy(d_a, a.data(), get_size_in_bytes(a), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, b.data(), get_size_in_bytes(b), cudaMemcpyHostToDevice);
        cudaEventRecord(stop_h2d);

        const auto kernel_config = gpu_utils::get_kernel_config(bigger.size());
        detail::sum_arrays<<<kernel_config.grid, kernel_config.block>>>(d_a, d_b, d_result, smaller.size());
        cudaEventRecord(stop_kernel);

        std::vector<T> result(bigger.begin(), bigger.end());
        cudaMemcpy(result.data(), d_result, get_size_in_bytes(smaller), cudaMemcpyDeviceToHost);
        cudaEventRecord(stop_d2h);

        cudaEventElapsedTime(&metrics.h2d_ms, start, stop_h2d);
        cudaEventElapsedTime(&metrics.kernel_ms, stop_h2d, stop_kernel);
        cudaEventElapsedTime(&metrics.d2h_ms, stop_kernel, stop_d2h);

        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_result);

        cudaEventDestroy(start);
        cudaEventDestroy(stop_h2d);
        cudaEventDestroy(stop_kernel);
        cudaEventDestroy(stop_d2h);

        return result;
    }

}
