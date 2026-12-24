cmake_minimum_required(VERSION 3.22)

project(cuda_runner LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# set(CMAKE_COMPILE_WARNING_AS_ERROR ON)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -G")
set(CMAKE_CUDA_ARCHITECTURES native)

add_subdirectory(utils)
add_subdirectory(show_config)
add_subdirectory(hello_world)
add_subdirectory(arrays_sum)
