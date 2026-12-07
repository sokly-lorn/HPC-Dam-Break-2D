cmake_minimum_required(VERSION 3.16)

project(dam_break LANGUAGES CXX)

# Default to Release build if not specified (single-config generators)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# OpenMP is required for the parallel solver (Stage 5+).
option(ENABLE_OPENMP "Enable OpenMP parallelization" ON)

if(ENABLE_OPENMP)
    # Help CMake find Homebrew libomp on macOS (Intel or Apple Silicon)
    if(APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        foreach(_omp_prefix "/opt/homebrew/opt/libomp" "/usr/local/opt/libomp")
            if(EXISTS "${_omp_prefix}/include/omp.h")
                list(PREPEND CMAKE_PREFIX_PATH "${_omp_prefix}")
                set(OpenMP_ROOT "${_omp_prefix}")
                break()
            endif()
        endforeach()
    endif()
    find_package(OpenMP REQUIRED)
endif()

# Capture current Git commit hash for output metadata reproducibility
execute_process(
    COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE DAM_BREAK_GIT_HASH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(NOT DAM_BREAK_GIT_HASH)
    set(DAM_BREAK_GIT_HASH "unknown")
endif()

# Compiler flags: -O3 without -ffast-math to preserve IEEE-754 bitwise reproducibility
add_library(dam_break_flags INTERFACE)
target_compile_options(dam_break_flags INTERFACE
    -Wall
    -Wextra
    $<$<CONFIG:Release>:-O3>
)
target_compile_definitions(dam_break_flags INTERFACE
    DAM_BREAK_GIT_HASH="${DAM_BREAK_GIT_HASH}"
)

# Parallel-free core library (config, I/O, physics kernels) so unit tests run in isolation
add_library(dam_break_core STATIC
    src/config.cpp
    src/io.cpp
    src/physics.cpp
)
target_include_directories(dam_break_core PUBLIC src)
target_link_libraries(dam_break_core PUBLIC dam_break_flags)

# Time-stepping driver library (serial in Stages 1-4; OpenMP added in Stage 5)
add_library(dam_break_solver STATIC
    src/solver.cpp
)
target_link_libraries(dam_break_solver PUBLIC dam_break_core)
if(ENABLE_OPENMP)
    target_link_libraries(dam_break_solver PUBLIC OpenMP::OpenMP_CXX)
endif()

# Main solver executable
add_executable(dam_break
    src/main.cpp
)
target_link_libraries(dam_break PRIVATE dam_break_solver)

# STREAM-style memory bandwidth microbenchmark (Stage 7 roofline reference)
add_executable(bench_bandwidth
    src/bench_bandwidth.cpp
)
target_link_libraries(bench_bandwidth PRIVATE dam_break_flags)
if(ENABLE_OPENMP)
    target_link_libraries(bench_bandwidth PRIVATE OpenMP::OpenMP_CXX)
endif()

# Unit & integration tests (run with ctest)
include(CTest)
if(BUILD_TESTING)
    add_executable(test_stage0 tests/test_stage0.cpp)
    target_link_libraries(test_stage0 PRIVATE dam_break_core)
    add_test(NAME stage0_config_and_io COMMAND test_stage0)

    add_executable(test_physics tests/test_physics.cpp)
    target_link_libraries(test_physics PRIVATE dam_break_core)
    add_test(NAME unit_flux_consistency COMMAND test_physics flux_consistency)
    add_test(NAME unit_flux_symmetry    COMMAND test_physics flux_symmetry)
    add_test(NAME unit_wall_zero_flux   COMMAND test_physics wall_zero_flux)
    add_test(NAME unit_dry_states       COMMAND test_physics dry_states)

    add_executable(test_integration tests/test_integration.cpp)
    target_link_libraries(test_integration PRIVATE dam_break_solver)
    add_test(NAME int_cfl_formula       COMMAND test_integration cfl)
    add_test(NAME int_mass_conservation COMMAND test_integration mass_conservation)
    add_test(NAME int_well_balance      COMMAND test_integration well_balance)
    add_test(NAME int_openmp_equiv      COMMAND test_integration openmp_equivalence)
    add_test(NAME int_stoker_64x64      COMMAND test_integration stoker_regression_64x64)
    add_test(NAME int_cfl_instability   COMMAND test_integration cfl_instability)
endif()
