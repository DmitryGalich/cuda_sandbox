#include <cuda_runtime.h>
#include <iostream>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__       \
                      << " -> " << cudaGetErrorString(err) << std::endl;       \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

__global__ void test_kernel(int* out) {
    *out = 42;
}

int main() {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        std::cerr << "No CUDA-capable GPU found!" << std::endl;
        return 1;
    }

    int device_id = 0;
    CUDA_CHECK(cudaSetDevice(device_id));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    std::cout << "Using GPU: " << prop.name
              << " (sm_" << prop.major << prop.minor << ")" << std::endl;

    int* d_out = nullptr;
    int h_out = 0;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(int)));

    test_kernel<<<1, 1>>>(d_out);
    CUDA_CHECK(cudaGetLastError());      // Проверка параметров запуска ядра
    CUDA_CHECK(cudaDeviceSynchronize()); // Ожидание завершения и проверка ошибок выполнения

    CUDA_CHECK(cudaMemcpy(&h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));

    std::cout << "Result from GPU: " << h_out << std::endl;
    return 0;
}
