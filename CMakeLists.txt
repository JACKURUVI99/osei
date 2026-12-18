# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 JACKURUVI99 and the OSEI contributors
cmake_minimum_required(VERSION 3.18)
project(osei LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# libtorch. Set LIBTORCH to a libtorch folder, or leave it unset to use the
# copy that ships inside an installed PyTorch.
if(DEFINED ENV{LIBTORCH})
  set(TORCH_ROOT "$ENV{LIBTORCH}")
else()
  execute_process(
    COMMAND python3 -c "import os, torch; print(os.path.dirname(torch.__file__))"
    OUTPUT_VARIABLE TORCH_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE TORCH_NOT_FOUND)
  if(TORCH_NOT_FOUND)
    message(FATAL_ERROR "libtorch not found. Install PyTorch 2.6 with pip, or set LIBTORCH to a libtorch folder.")
  endif()
endif()
message(STATUS "libtorch: ${TORCH_ROOT}")

add_library(torch_lib INTERFACE)
target_include_directories(torch_lib SYSTEM INTERFACE "${TORCH_ROOT}/include" "${TORCH_ROOT}/include/torch/csrc/api/include")
target_link_directories(torch_lib INTERFACE "${TORCH_ROOT}/lib")
target_link_libraries(torch_lib INTERFACE torch torch_cpu c10)
if(EXISTS "${TORCH_ROOT}/lib/libtorch_cuda.so")
  # Nothing in the code names the GPU library, so the linker must be told to keep it.
  target_link_libraries(torch_lib INTERFACE -Wl,--no-as-needed torch_cuda c10_cuda -Wl,--as-needed)
endif()
set(CMAKE_BUILD_RPATH "${TORCH_ROOT}/lib")
set(CMAKE_INSTALL_RPATH "${TORCH_ROOT}/lib")

# The libtorch inside pip wheels is built with the old libstdc++ string layout.
# Everything linked with it must use the same one.
file(STRINGS "${TORCH_ROOT}/share/cmake/Torch/TorchConfig.cmake" TORCH_OLD_ABI REGEX "_GLIBCXX_USE_CXX11_ABI=0")
if(TORCH_OLD_ABI)
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
endif()

find_package(OpenSSL 3.5 REQUIRED)       # 3.5 is the first version with ML-DSA
find_package(nlohmann_json 3.9 REQUIRED)
find_package(Threads REQUIRED)

add_compile_options(-Wall -Wextra)

add_library(osei_base STATIC src/base.cpp src/tokenizer.cpp src/http.cpp src/eth.cpp)
target_include_directories(osei_base PUBLIC src)
target_link_libraries(osei_base PUBLIC OpenSSL::Crypto nlohmann_json::nlohmann_json Threads::Threads)

add_library(osei_engine STATIC src/model.cpp src/train.cpp src/node.cpp src/chat.cpp)
target_link_libraries(osei_engine PUBLIC osei_base torch_lib Threads::Threads)
target_precompile_headers(osei_engine PRIVATE <torch/torch.h>)

# The page is built into the program, so there is nothing to install next to it.
file(READ src/page.html PAGE_HTML)
configure_file(src/page.cpp.in page.cpp @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/page.html)

add_executable(osei src/main.cpp src/app.cpp src/agent.cpp "${CMAKE_CURRENT_BINARY_DIR}/page.cpp")
target_link_libraries(osei PRIVATE osei_engine)
target_precompile_headers(osei REUSE_FROM osei_engine)

add_executable(osei_tests tests/tests.cpp)
target_link_libraries(osei_tests PRIVATE osei_engine)
target_precompile_headers(osei_tests REUSE_FROM osei_engine)
target_compile_definitions(osei_tests PRIVATE OSEI_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures.json")
enable_testing()
add_test(NAME osei_tests COMMAND osei_tests)
