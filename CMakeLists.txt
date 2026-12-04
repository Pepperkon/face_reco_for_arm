cmake_minimum_required(VERSION 3.20)
project(real_version C)

find_package(OpenMP REQUIRED)

# must be set before targets are created, otherwise it has no effect on them
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    add_compile_options(-mcpu=cortex-a72 -O3)
endif()

add_executable(real_version main.c)
target_link_libraries(real_version PRIVATE OpenMP::OpenMP_C m)

# shared library used by the Python backend; built next to test_engine.py so ctypes finds it
add_library(facereco SHARED face_engine.c)
target_link_libraries(facereco PRIVATE OpenMP::OpenMP_C m)
set_target_properties(facereco PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}   # .dll on Windows
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR})  # .so on Linux

# ============> TESTS (run all: ctest --test-dir <build dir>, or CTest tab in CLion) <============
enable_testing()

# NEON mock test: runs the NEON 1x1 conv code path on any machine and compares with the x86 version
add_executable(test_conv1x1 tests/test_conv1x1.c)
target_compile_definitions(test_conv1x1 PRIVATE NEON_MOCK)
target_include_directories(test_conv1x1 PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_conv1x1 PRIVATE OpenMP::OpenMP_C m)
add_test(NAME conv1x1_neon_mock COMMAND test_conv1x1)

# memory arena planner + forward pass inside the arena compared with a plain malloc reference
add_executable(test_arena tests/test_arena.c)
target_include_directories(test_arena PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_arena PRIVATE OpenMP::OpenMP_C m)
add_test(NAME arena COMMAND test_arena)

# channel order and face alignment, once for main.c and once for face_engine.c
add_executable(test_preprocess tests/test_preprocess.c)
target_include_directories(test_preprocess PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_preprocess PRIVATE OpenMP::OpenMP_C m)
add_test(NAME preprocess_main COMMAND test_preprocess)

add_executable(test_preprocess_lib tests/test_preprocess.c)
target_compile_definitions(test_preprocess_lib PRIVATE TEST_FACE_ENGINE)
target_include_directories(test_preprocess_lib PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_preprocess_lib PRIVATE OpenMP::OpenMP_C m)
add_test(NAME preprocess_face_engine COMMAND test_preprocess_lib)
