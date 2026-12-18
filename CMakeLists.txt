cmake_minimum_required(VERSION 3.18)
project(TrafficMinds LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

file(GLOB TM_CORE CONFIGURE_DEPENDS src/core/*.cpp)
set(TM_APP src/apps/tm_sim.cpp)

# Serial baseline (OpenMP pragmas ignored)
add_executable(tm_serial ${TM_CORE} ${TM_APP})
target_include_directories(tm_serial PRIVATE include)
if(MSVC)
  target_compile_options(tm_serial PRIVATE /W3 /wd4068)
else()
  target_compile_options(tm_serial PRIVATE -Wall -Wextra -Wno-unknown-pragmas)
endif()

# OpenMP version
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  add_executable(tm_omp ${TM_CORE} ${TM_APP})
  target_include_directories(tm_omp PRIVATE include)
  if(MSVC)
    # MSVC's default OpenMP is 2.0 (no schedule(runtime) API); use the LLVM runtime.
    target_compile_options(tm_omp PRIVATE /openmp:llvm)
  else()
    target_link_libraries(tm_omp PRIVATE OpenMP::OpenMP_CXX)
    target_compile_options(tm_omp PRIVATE -Wall -Wextra)
  endif()
else()
  message(WARNING "OpenMP not found: only tm_serial will be built")
endif()

# CUDA (tm_cuda) and MPI (tm_mpi) targets are added in the next milestones.
