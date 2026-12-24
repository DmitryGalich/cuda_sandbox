cmake_path(GET CMAKE_CURRENT_SOURCE_DIR FILENAME TARGET_NAME)

add_subdirectory(cpu)
add_subdirectory(gpu)

add_executable(${TARGET_NAME} 
                main.cpp
            )
target_link_libraries(${TARGET_NAME} 
    Utils::Utils
    Cpu::Cpu
    Gpu::Gpu
)