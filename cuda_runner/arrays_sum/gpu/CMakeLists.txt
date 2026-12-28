cmake_path(GET CMAKE_CURRENT_SOURCE_DIR FILENAME TARGET_NAME)

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

cmake_path(GET CMAKE_CURRENT_SOURCE_DIR FILENAME TARGET_NAME)

add_library(${TARGET_NAME}
        gpu.cuh
        gpu.cu
)

target_include_directories(${TARGET_NAME}
    PUBLIC
        ${CMAKE_CURRENT_LIST_DIR}
)

target_link_libraries(${TARGET_NAME}
    PUBLIC
        CUDA::cudart
        Utils::Utils
)

add_library(Gpu::Gpu ALIAS ${TARGET_NAME})
