cmake_minimum_required(VERSION 3.20)
project(hnswlite CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(HNSWLITE_BUILD_TESTS "Build Catch2 tests" ON)
option(HNSWLITE_BUILD_PYTHON "Build pybind11 module" OFF)
option(HNSWLITE_AVX2 "Compile with AVX2" ON)

add_library(hnswlite INTERFACE)
target_include_directories(hnswlite INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(HNSWLITE_AVX2)
  if(MSVC)
    target_compile_options(hnswlite INTERFACE /arch:AVX2)
  else()
    target_compile_options(hnswlite INTERFACE -mavx2 -mfma)
  endif()
endif()

if(HNSWLITE_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.5.4
  )
  FetchContent_MakeAvailable(Catch2)

  add_executable(hnswlite_tests tests/test_hnsw.cpp)
  target_link_libraries(hnswlite_tests PRIVATE hnswlite Catch2::Catch2WithMain)
  if(NOT MSVC)
    target_compile_options(hnswlite_tests PRIVATE -Wall -Wextra -O2)
  endif()

  enable_testing()
  add_test(NAME hnswlite_tests COMMAND hnswlite_tests)
endif()

if(HNSWLITE_BUILD_PYTHON)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_hnswlite bindings/python_bindings.cpp)
  target_link_libraries(_hnswlite PRIVATE hnswlite)
  install(TARGETS _hnswlite DESTINATION hnswlite)
endif()
