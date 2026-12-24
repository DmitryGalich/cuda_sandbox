#include <cuda_runtime.h>
#include <cstdio>

__global__ void HelloWorld()
{
       printf("Hello world, %d, %d\n", blockIdx.x, threadIdx.x);
}
int main()
{
       const int threadsPerBlock = 256;
       const int blocksPerGrid = (threadsPerBlock - 1) / threadsPerBlock;

       HelloWorld<<<blocksPerGrid, threadsPerBlock>>>();
       cudaDeviceSynchronize();

       return 0;
}