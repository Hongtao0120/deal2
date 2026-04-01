cmake_minimum_required(VERSION 3.18)
project(Dendrite LANGUAGES CXX CUDA)

# ---- deal.II ----
find_package(deal.II 9.4 REQUIRED
             HINTS ${DEAL_II_DIR} $ENV{DEAL_II_DIR})
deal_ii_initialize_cached_variables()

# ---- CUDA architecture (override with -DCUDA_ARCH=80 etc.) ----
set(CUDA_ARCH "80" CACHE STRING
    "CUDA SM architecture (70=V100, 80=A100, 90=H100)")

# ---- CUDA solver library ----
add_library(cuda_solver STATIC cuda_solver.cu)
set_target_properties(cuda_solver PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES ${CUDA_ARCH}
    CUDA_STANDARD 17)

# ---- Main executable ----
add_executable(dendrite dendrite.cc)
deal_ii_setup_target(dendrite)
target_link_libraries(dendrite cuda_solver)
