cmake_path(GET CMAKE_CURRENT_SOURCE_DIR FILENAME TARGET_NAME)

add_library(${TARGET_NAME}
        utils.hpp
        utils.cpp
        cuda_utils.cuh
        cuda_utils.cu
)

target_include_directories(${TARGET_NAME}
    PUBLIC
        ${CMAKE_CURRENT_LIST_DIR}
)

add_library(Utils::Utils ALIAS ${TARGET_NAME})
