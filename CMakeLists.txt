cmake_minimum_required(VERSION 3.24)
project(stowage VERSION 0.1.0 LANGUAGES CXX)

option(STOWAGE_BUILD_PYTHON "Build the Python extension" OFF)
option(STOWAGE_WERROR "Treat warnings as errors" OFF)
set(STOWAGE_SANITIZE "" CACHE STRING "Sanitizers to enable, such as 'address,undefined' or 'thread'")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(STOWAGE_SANITIZE)
  add_compile_options(-fsanitize=${STOWAGE_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer)
  add_link_options(-fsanitize=${STOWAGE_SANITIZE})
endif()

find_package(Threads REQUIRED)

add_library(stowage_solver STATIC src/greedy.cc src/plan.cc src/problem.cc src/search.cc)
target_link_libraries(stowage_solver PUBLIC Threads::Threads)
target_compile_options(stowage_solver PRIVATE -Wall -Wextra -Wpedantic -Wshadow
  $<$<BOOL:${STOWAGE_WERROR}>:-Werror>)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  # Vector min and max of 32-bit integers. AArch64 has them as a matter of course.
  target_compile_options(stowage_solver PRIVATE -msse4.1)
endif()

if(STOWAGE_BUILD_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 CONFIG REQUIRED)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import torch, os; print(os.path.dirname(torch.__file__))"
    OUTPUT_VARIABLE TORCH_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  # Only c10 is used. find_package(Torch) would also ask for the CUDA toolkit when the
  # installed PyTorch has CUDA support.
  find_library(C10_LIBRARY c10 PATHS "${TORCH_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
  pybind11_add_module(_native src/python.cc src/allocator.cc)
  target_include_directories(_native SYSTEM PRIVATE "${TORCH_DIR}/include")
  target_link_libraries(_native PRIVATE stowage_solver "${C10_LIBRARY}")
  set_target_properties(_native PROPERTIES INSTALL_RPATH "${TORCH_DIR}/lib")
  install(TARGETS _native DESTINATION stowage)
else()
  add_executable(stowage tools/stowage.cc)
  target_link_libraries(stowage PRIVATE stowage_solver)

  enable_testing()
  add_executable(solver_test tests/solver_test.cc)
  target_link_libraries(solver_test PRIVATE stowage_solver)
  add_test(NAME solver COMMAND solver_test)
endif()
