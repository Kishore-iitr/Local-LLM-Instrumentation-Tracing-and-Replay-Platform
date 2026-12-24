# llama-telemetry: ggml eval-callback tracer for llama.cpp.
#
# Two ways to build:
#  1. Standalone (recommended), against a pinned llama.cpp source tree:
#       cmake -S telemetry -B build/telemetry -DLLAMA_CPP_DIR=third_party/llama.cpp-b13520
#       cmake --build build/telemetry --config Release --target llama-telemetry
#  2. As before, copied into llama.cpp/examples/telemetry with
#     `add_subdirectory(telemetry)` added to llama.cpp/examples/CMakeLists.txt.
cmake_minimum_required(VERSION 3.20)

if (NOT TARGET llama)
    project(llama_telemetry C CXX)
    set(LLAMA_CPP_DIR "" CACHE PATH "Path to the llama.cpp source tree (pinned: b13520)")
    if (NOT LLAMA_CPP_DIR OR NOT EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
        message(FATAL_ERROR "Set -DLLAMA_CPP_DIR=<llama.cpp source tree>")
    endif()
    set(BUILD_SHARED_LIBS   OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_COMMON   ON  CACHE BOOL "" FORCE)
    set(LLAMA_OPENSSL        OFF CACHE BOOL "" FORCE)
    add_subdirectory(${LLAMA_CPP_DIR} llama.cpp EXCLUDE_FROM_ALL)
endif()

set(TARGET llama-telemetry)
add_executable(${TARGET} telemetry_main.cpp)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# The common helper library was renamed across llama.cpp versions.
if (TARGET llama-common)
    set(LLAMA_COMMON_TARGET llama-common)
else()
    set(LLAMA_COMMON_TARGET common)
endif()
target_link_libraries(${TARGET} PRIVATE ${LLAMA_COMMON_TARGET} llama ggml)
