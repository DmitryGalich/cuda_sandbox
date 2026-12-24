cmake_path(GET CMAKE_CURRENT_SOURCE_DIR FILENAME TARGET_NAME)

add_executable(${TARGET_NAME} 
                main.cu
            )
target_link_libraries(${TARGET_NAME} 
    Utils::Utils
)