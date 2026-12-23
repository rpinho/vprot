cmake_minimum_required(VERSION 3.24)
project(vprot_af2ig_core LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;89;90;120")
endif()

option(AF2IG_STATIC_CUDART "Statically link CUDA runtime into _core_af2ig" ON)

find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(CUDAToolkit REQUIRED)
set(CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR
  RESULT_VARIABLE NB_RES
)
if(NOT NB_RES EQUAL 0)
  message(FATAL_ERROR "Failed to locate nanobind cmake dir")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

get_filename_component(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
set(COLABFOLD_GRAD_DIR "${VPROT_ROOT}/third_party/colabfold-cuda/grad")

nanobind_add_module(_core_af2ig
  af2ig_core.cu
)
target_include_directories(_core_af2ig PRIVATE
  "${COLABFOLD_GRAD_DIR}"
)
target_compile_options(_core_af2ig PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O2 --threads 0 --expt-relaxed-constexpr --default-stream per-thread>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

if(AF2IG_STATIC_CUDART)
  set(AF2IG_CUDART_TARGET CUDA::cudart_static)
  set_target_properties(_core_af2ig PROPERTIES CUDA_RUNTIME_LIBRARY Static)
  target_link_options(_core_af2ig PRIVATE "LINKER:--exclude-libs,ALL")
else()
  set(AF2IG_CUDART_TARGET CUDA::cudart)
endif()

target_link_libraries(_core_af2ig PRIVATE
  ${AF2IG_CUDART_TARGET}
  CUDA::cublas
  CUDA::cublasLt
  ${CMAKE_DL_LIBS}
)

set_target_properties(_core_af2ig PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
)
