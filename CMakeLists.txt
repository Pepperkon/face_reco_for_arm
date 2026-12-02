cmake_minimum_required(VERSION 3.20)
project(real_version)

set(CMAKE_CXX_STANDARD 20)

find_package(OpenMP REQUIRED)

add_executable(real_version main.c)
target_link_libraries(real_version PRIVATE OpenMP::OpenMP_C m)

add_library(facereco SHARED face_engine.c)
set_target_properties(facereco PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
target_link_libraries(facereco PRIVATE OpenMP::OpenMP_C m)

enable_testing()
add_executable(test_preprocess_main tests/test_preprocess.c)
add_executable(test_preprocess_engine tests/test_preprocess.c)
target_compile_definitions(test_preprocess_engine PRIVATE TEST_FACE_ENGINE)
foreach(test_target test_preprocess_main test_preprocess_engine)
    target_include_directories(${test_target} PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(${test_target} PRIVATE OpenMP::OpenMP_C m)
    add_test(NAME ${test_target} COMMAND ${test_target})
endforeach()

add_executable(test_main_parity tests/test_main_parity.c)
target_link_libraries(test_main_parity PRIVATE facereco OpenMP::OpenMP_C m)

# NEON mock test: runs the NEON 1x1 conv code path on any machine and compares with the x86 version
add_executable(test_conv1x1 tests/test_conv1x1.c)
target_compile_definitions(test_conv1x1 PRIVATE NEON_MOCK)
target_include_directories(test_conv1x1 PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_conv1x1 PRIVATE OpenMP::OpenMP_C m)
add_test(NAME test_conv1x1 COMMAND test_conv1x1)
add_executable(test_conv1x1_engine tests/test_conv1x1.c)
target_compile_definitions(test_conv1x1_engine PRIVATE NEON_MOCK TEST_FACE_ENGINE)
target_include_directories(test_conv1x1_engine PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_conv1x1_engine PRIVATE OpenMP::OpenMP_C m)
add_test(NAME test_conv1x1_engine COMMAND test_conv1x1_engine)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    add_compile_options(-mcpu=cortex-a72 -O3 -fopenmp)
    add_link_options(-fopenmp)
endif()