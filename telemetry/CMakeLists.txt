set(TARGET llama-telemetry)

add_executable(${TARGET} telemetry_main.cpp)

target_include_directories(${TARGET} PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_SOURCE_DIR}/examples
)

# Changed "common" to "llama-common" here:
target_link_libraries(${TARGET} PRIVATE llama-common ggml llama)