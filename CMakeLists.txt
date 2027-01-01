cmake_minimum_required(VERSION 3.18)
project(torchfx LANGUAGES NONE)

# ---------- Optional CUDA --------------------------------------------------
# CPU kernels are provided by the pre-built Rust `fluxion-dsp` wheel (abi3,
# zero libtorch ABI coupling). `torchfx_ext` is only compiled when CUDA is
# enabled, keeping CPU-only wheels pure Python with zero C++/libtorch build
# requirements.
option(TORCHFX_USE_CUDA "Build CUDA kernels" ON)

if(DEFINED ENV{TORCHFX_NO_CUDA} AND NOT "$ENV{TORCHFX_NO_CUDA}" STREQUAL "")
  set(TORCHFX_USE_CUDA OFF)
endif()

if(TORCHFX_USE_CUDA)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)

  enable_language(CXX)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    if(NOT CMAKE_CUDA20_STANDARD_COMPILE_OPTION)
      set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "-std=c++20")
      set(CMAKE_CUDA20_EXTENSION_COMPILE_OPTION "-std=c++20")
    endif()
    if(DEFINED ENV{TORCHFX_CUDA_ARCHITECTURES} AND NOT "$ENV{TORCHFX_CUDA_ARCHITECTURES}" STREQUAL "")
      set(TORCHFX_CUDA_ARCHS "$ENV{TORCHFX_CUDA_ARCHITECTURES}")
    else()
      set(TORCHFX_CUDA_ARCHS "75;80;86;89")
    endif()
    message(STATUS "CUDA architectures: ${TORCHFX_CUDA_ARCHS}")
    find_package(CUDAToolkit QUIET)
    if(NOT CUDAToolkit_FOUND)
      if(DEFINED ENV{TORCHFX_REQUIRE_CUDA} AND NOT "$ENV{TORCHFX_REQUIRE_CUDA}" STREQUAL "")
        message(FATAL_ERROR "TORCHFX_REQUIRE_CUDA is set, but CUDAToolkit was not found.")
      endif()
      message(STATUS "CUDA toolkit not found -- building pure-Python CPU wheel")
      set(TORCHFX_USE_CUDA OFF)
    endif()
  else()
    if(DEFINED ENV{TORCHFX_REQUIRE_CUDA} AND NOT "$ENV{TORCHFX_REQUIRE_CUDA}" STREQUAL "")
      message(FATAL_ERROR "TORCHFX_REQUIRE_CUDA is set, but no working CUDA compiler was found.")
    endif()
    message(STATUS "No CUDA compiler found -- building pure-Python CPU wheel")
    set(TORCHFX_USE_CUDA OFF)
  endif()
endif()

message(STATUS "TORCHFX_USE_CUDA = ${TORCHFX_USE_CUDA}")

# ---------- Extension target (CUDA-only) -----------------------------------
if(TORCHFX_USE_CUDA)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
      "import torch.utils.cpp_extension as e; print(';'.join(e.include_paths()))"
    OUTPUT_VARIABLE TORCH_INCLUDE_DIRS
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)

  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
      "import torch.utils.cpp_extension as e; print(';'.join(e.library_paths()))"
    OUTPUT_VARIABLE TORCH_LIBRARY_DIRS
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)

  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
      "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
    OUTPUT_VARIABLE TORCH_CXX11_ABI
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)

  message(STATUS "Torch include dirs: ${TORCH_INCLUDE_DIRS}")
  message(STATUS "Torch library dirs: ${TORCH_LIBRARY_DIRS}")
  message(STATUS "Torch CXX11 ABI: ${TORCH_CXX11_ABI}")

  set(CSRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/torchfx/_csrc")

  Python_add_library(torchfx_ext MODULE WITH_SOABI
    "${CSRC_DIR}/binding.cpp"
    "${CSRC_DIR}/cuda/parallel_scan.cu"
    "${CSRC_DIR}/cuda/biquad_forward.cu"
    "${CSRC_DIR}/cuda/delay_forward.cu"
    "${CSRC_DIR}/cuda/compressor_forward.cu"
    "${CSRC_DIR}/cuda/expander_forward.cu"
    "${CSRC_DIR}/cuda/limiter_forward.cu"
    "${CSRC_DIR}/cuda/reverb_forward.cu")

  target_compile_definitions(torchfx_ext PRIVATE
    WITH_CUDA
    TORCH_EXTENSION_NAME=torchfx_ext
    _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI})
  set_target_properties(torchfx_ext PROPERTIES CUDA_ARCHITECTURES "${TORCHFX_CUDA_ARCHS}")

  target_include_directories(torchfx_ext PRIVATE
    "${CSRC_DIR}/include"
    ${TORCH_INCLUDE_DIRS})

  target_link_directories(torchfx_ext PRIVATE ${TORCH_LIBRARY_DIRS})
  target_link_libraries(torchfx_ext PRIVATE
    torch torch_python torch_cpu c10 torch_cuda c10_cuda CUDA::cudart)

  target_compile_options(torchfx_ext PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-O3 -fno-math-errno -fno-trapping-math>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/O2 /std:c++20 /Zc:__cplusplus>
  )

  # Install into the torchfx package so `from torchfx import torchfx_ext` works.
  install(TARGETS torchfx_ext LIBRARY DESTINATION torchfx)
else()
  message(STATUS "CPU-only build: skipping torchfx_ext (CPU kernels served by fluxion-dsp)")
endif()
