cmake_minimum_required(VERSION 3.18)
project(GPMA_Hybrid_Thesis LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(OpenMP REQUIRED)

include_directories(${CMAKE_SOURCE_DIR}/src)

add_executable(gpma_hybrid
    src/main.cu
    src/GPMA.cuh
    src/GPMA_multidev.cuh
    src/bfs.cuh
    src/common.h
)

# Enable CUDA separable compilation
set_target_properties(gpma_hybrid PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

target_link_libraries(gpma_hybrid PRIVATE OpenMP::OpenMP_CXX)
