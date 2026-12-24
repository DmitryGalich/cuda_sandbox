cmake_path(GET CMAKE_CURRENT_SOURCE_DIR FILENAME TARGET_NAME)

add_library(${TARGET_NAME}
        cpu.hpp
        cpu.cpp
)

target_include_directories(${TARGET_NAME}
    PUBLIC
        ${CMAKE_CURRENT_LIST_DIR}
)

add_library(Cpu::Cpu ALIAS ${TARGET_NAME})
