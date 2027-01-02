#pragma once

#include <cuda_runtime.h>

namespace gpu_utils
{
       struct GpuMetrics
       {
              float h2d_ms = 0.0f;
              float kernel_ms = 0.0f;
              float d2h_ms = 0.0f;
       };

#define CUDA_CHECK(call)                                                   \
       do                                                                  \
       {                                                                   \
              cudaError_t err = (call);                                    \
              if (err != cudaSuccess)                                      \
              {                                                            \
                     fprintf(stderr, "CUDA Error at %s:%d — %s\n",         \
                             __FILE__, __LINE__, cudaGetErrorString(err)); \
                     exit(EXIT_FAILURE);                                   \
              }                                                            \
       } while (0)

       struct KernelConfig
       {
              dim3 grid;
              dim3 block;
       };

       KernelConfig get_kernel_config(const size_t arr_size, int device_id = 0)
       {
              if (arr_size == 0)
              {
                     return {dim3(0), dim3(0)};
              }

              constexpr uint threads_per_block = 256;

              int num_sms = 0;
              cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device_id);

              const uint max_blocks = static_cast<uint>(num_sms * 32);
              const uint needed_blocks = static_cast<uint>(
                  (arr_size - 1) / threads_per_block + 1);

              const uint blocks_per_grid = std::min(needed_blocks, max_blocks);
              return {dim3(blocks_per_grid), dim3(threads_per_block)};
       }
}