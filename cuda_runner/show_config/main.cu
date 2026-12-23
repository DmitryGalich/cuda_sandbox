#include <cuda_runtime.h>
#include <cstdio>

int main() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);

    printf("GPU: %s (CC %d.%d)\n", prop.name, prop.major, prop.minor);
    printf("SM count: %d\n", prop.multiProcessorCount);
    printf("Max threads per block: %d\n", prop.maxThreadsPerBlock);
    printf("Max threads per SM: %d\n", prop.maxThreadsPerMultiProcessor);
    printf("Max blocks per SM: %d\n", prop.maxBlocksPerMultiProcessor);
    printf("Warp size: %d\n", prop.warpSize);
    printf("Max grid size: (%d, %d, %d)\n",
           prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
    printf("Max block dim: (%d, %d, %d)\n",
           prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
    printf("Registers per block / SM: %d / %d\n",
           prop.regsPerBlock, prop.regsPerMultiprocessor);
    printf("Shared mem per block / SM: %zu / %zu bytes\n",
           prop.sharedMemPerBlock, prop.sharedMemPerMultiprocessor);
    return 0;
}
