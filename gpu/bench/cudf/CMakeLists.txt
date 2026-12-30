cmake_minimum_required(VERSION 3.30)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120)   # RTX 5070 Ti (Blackwell)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

project(groupby_cudf LANGUAGES CXX CUDA)

# Brings in RMM and the CCCL version libcudf was built with (not the toolkit's copy)
find_package(cudf REQUIRED CONFIG)

set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
include_directories(../../native)

add_executable(groupby_cudf groupby_cudf.cu)
target_link_libraries(groupby_cudf PRIVATE cudf::cudf)
target_compile_features(groupby_cudf PRIVATE cxx_std_20 cuda_std_20)
target_compile_definitions(groupby_cudf PRIVATE CUDF_VERSION_STRING="${cudf_VERSION}")
# libcudf uses the shared CUDA runtime; use the same one here
set_target_properties(groupby_cudf PROPERTIES CUDA_RUNTIME_LIBRARY Shared)

# Incremental benchmark with the libcudf algorithms (see ../native/groupby_incremental.cu)
find_library(CUPTI_LIBRARY cupti HINTS /usr/local/cuda/targets/x86_64-linux/lib REQUIRED)
find_library(CUDA_DRIVER_LIBRARY cuda HINTS /usr/lib/wsl/lib REQUIRED)
add_executable(groupby_incremental ../native/groupby_incremental.cu)
target_link_libraries(groupby_incremental PRIVATE cudf::cudf ${CUPTI_LIBRARY} ${CUDA_DRIVER_LIBRARY})
target_compile_features(groupby_incremental PRIVATE cxx_std_20 cuda_std_20)
target_compile_definitions(groupby_incremental PRIVATE WITH_CUDF)
set_target_properties(groupby_incremental PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
