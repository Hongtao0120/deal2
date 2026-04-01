/* ================================================================
 *  CUDA BiCGSTAB solver with Jacobi preconditioning
 *  for the deal.II dendrite phase-field simulation (ME759 project).
 *
 *  Key CUDA/ME759 concepts used:
 *    - parallel for  (one thread per matrix row in SpMV)
 *    - reduction     (two-phase shared-memory dot product)
 *    - shared memory (block-level partial sums)
 * ================================================================ */
#include "cuda_solver.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <cfloat>

#define BLOCK_SIZE 256

#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t err = (call);                                           \
        if (err != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error at %s:%d : %s\n",                  \
                    __FILE__, __LINE__, cudaGetErrorString(err));            \
            exit(EXIT_FAILURE);                                             \
        }                                                                   \
    } while (0)

/* =========================  CUDA Kernels  ========================= */

// Sparse matrix–vector product  y = A * x   (CSR, one thread per row)
__global__ void spmv_kernel(int n,
                            const int *__restrict__ row_ptr,
                            const int *__restrict__ col_idx,
                            const double *__restrict__ val,
                            const double *__restrict__ x,
                            double *__restrict__ y)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        double sum = 0.0;
        for (int j = row_ptr[row]; j < row_ptr[row + 1]; ++j)
            sum += val[j] * x[col_idx[j]];
        y[row] = sum;
    }
}

// Phase 1 of dot product: block-level partial sums
__global__ void dot_partial_kernel(int n,
                                   const double *__restrict__ x,
                                   const double *__restrict__ y,
                                   double *__restrict__ partial)
{
    __shared__ double sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    int i   = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < n) ? x[i] * y[i] : 0.0;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = sdata[0];
}

// Phase 2 of dot product: reduce partial sums (launched with 1 block)
__global__ void reduce_kernel(int n,
                              const double *__restrict__ partial,
                              double *__restrict__ result)
{
    __shared__ double sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    double sum = 0.0;
    for (int i = tid; i < n; i += blockDim.x)
        sum += partial[i];
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) *result = sdata[0];
}

// y += a * x
__global__ void axpy_kernel(int n, double a,
                            const double *__restrict__ x,
                            double *__restrict__ y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

// dst = src
__global__ void copy_kernel(int n,
                            const double *__restrict__ src,
                            double *__restrict__ dst)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// x = 0
__global__ void zero_kernel(int n, double *__restrict__ x)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0.0;
}

// BiCGSTAB p-update:  p = r + beta * (p - omega * v)
__global__ void p_update_kernel(int n, double beta, double omega,
                                const double *__restrict__ r,
                                const double *__restrict__ v,
                                double *__restrict__ p)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        p[i] = r[i] + beta * (p[i] - omega * v[i]);
}

// Extract diagonal inverse for Jacobi preconditioner
__global__ void diag_inv_kernel(int n,
                                const int *__restrict__ row_ptr,
                                const int *__restrict__ col_idx,
                                const double *__restrict__ val,
                                double *__restrict__ diag_inv)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        double d = 1.0;
        for (int j = row_ptr[row]; j < row_ptr[row + 1]; ++j) {
            if (col_idx[j] == row) { d = val[j]; break; }
        }
        diag_inv[row] = (fabs(d) > 1e-30) ? 1.0 / d : 1.0;
    }
}

// Apply Jacobi preconditioner:  z = diag_inv .* r
__global__ void precond_kernel(int n,
                               const double *__restrict__ diag_inv,
                               const double *__restrict__ r,
                               double *__restrict__ z)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) z[i] = diag_inv[i] * r[i];
}

/* ==================  CudaBiCGSTAB methods  =================== */

CudaBiCGSTAB::CudaBiCGSTAB()
    : n_(0), nnz_(0), initialized_(false),
      d_row_ptr_(nullptr), d_col_idx_(nullptr), d_val_(nullptr),
      d_x_(nullptr), d_r_(nullptr), d_r_hat_(nullptr),
      d_p_(nullptr), d_v_(nullptr),
      d_s_(nullptr), d_t_(nullptr),
      d_p_hat_(nullptr), d_s_hat_(nullptr),
      d_diag_inv_(nullptr), d_partial_(nullptr), d_scalar_(nullptr),
      num_blocks_(0)
{
    memset(&timings_, 0, sizeof(timings_));
}

CudaBiCGSTAB::~CudaBiCGSTAB() { cleanup(); }

void CudaBiCGSTAB::init(int n, int nnz,
                         const int *row_ptr, const int *col_idx)
{
    cleanup();
    n_   = n;
    nnz_ = nnz;
    num_blocks_ = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Matrix structure
    CUDA_CHECK(cudaMalloc(&d_row_ptr_, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_idx_, nnz * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_val_,     nnz * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_row_ptr_, row_ptr, (n + 1) * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_idx_, col_idx, nnz * sizeof(int),
                           cudaMemcpyHostToDevice));

    // Work vectors (10 of size n)
    CUDA_CHECK(cudaMalloc(&d_x_,        n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_r_,        n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_r_hat_,    n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_p_,        n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_v_,        n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_s_,        n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_t_,        n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_p_hat_,    n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_s_hat_,    n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_diag_inv_, n * sizeof(double)));

    // Reduction workspace
    CUDA_CHECK(cudaMalloc(&d_partial_, num_blocks_ * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_scalar_,  sizeof(double)));

    initialized_ = true;
    printf("[CUDA] Allocated for n=%d, nnz=%d  (%d blocks)\n",
           n_, nnz_, num_blocks_);
}

void CudaBiCGSTAB::update_matrix(const double *values)
{
    CUDA_CHECK(cudaMemcpy(d_val_, values, nnz_ * sizeof(double),
                           cudaMemcpyHostToDevice));
}

/* --- device helpers ------------------------------------------------ */

double CudaBiCGSTAB::device_dot(const double *x, const double *y)
{
    dot_partial_kernel<<<num_blocks_, BLOCK_SIZE>>>(n_, x, y, d_partial_);
    reduce_kernel<<<1, BLOCK_SIZE>>>(num_blocks_, d_partial_, d_scalar_);
    double result;
    CUDA_CHECK(cudaMemcpy(&result, d_scalar_, sizeof(double),
                           cudaMemcpyDeviceToHost));
    return result;
}

void CudaBiCGSTAB::device_spmv(const double *x, double *y)
{
    spmv_kernel<<<num_blocks_, BLOCK_SIZE>>>(
        n_, d_row_ptr_, d_col_idx_, d_val_, x, y);
}

/* --- main solve ---------------------------------------------------- */

int CudaBiCGSTAB::solve(const double *rhs, double *solution,
                         double tol, int max_iter)
{
    memset(&timings_, 0, sizeof(timings_));

    cudaEvent_t t_start, t_end;
    CUDA_CHECK(cudaEventCreate(&t_start));
    CUDA_CHECK(cudaEventCreate(&t_end));
    CUDA_CHECK(cudaEventRecord(t_start));

    // x = 0
    zero_kernel<<<num_blocks_, BLOCK_SIZE>>>(n_, d_x_);

    // Build Jacobi preconditioner  M = diag(A)^{-1}
    diag_inv_kernel<<<num_blocks_, BLOCK_SIZE>>>(
        n_, d_row_ptr_, d_col_idx_, d_val_, d_diag_inv_);

    // r = b  (since x0 = 0)
    CUDA_CHECK(cudaMemcpy(d_r_, rhs, n_ * sizeof(double),
                           cudaMemcpyHostToDevice));
    // r_hat = r
    copy_kernel<<<num_blocks_, BLOCK_SIZE>>>(n_, d_r_, d_r_hat_);

    // v = p = 0
    zero_kernel<<<num_blocks_, BLOCK_SIZE>>>(n_, d_v_);
    zero_kernel<<<num_blocks_, BLOCK_SIZE>>>(n_, d_p_);

    double rho = 1.0, alpha = 1.0, omega = 1.0;
    double bnorm = std::sqrt(device_dot(d_r_, d_r_));
    if (bnorm < 1e-30) {
        memset(solution, 0, n_ * sizeof(double));
        CUDA_CHECK(cudaEventDestroy(t_start));
        CUDA_CHECK(cudaEventDestroy(t_end));
        return 0;
    }

    int    iter = 0;
    double rnorm = bnorm;

    for (iter = 1; iter <= max_iter; ++iter) {
        double rho_new = device_dot(d_r_hat_, d_r_);
        if (std::abs(rho_new) < 1e-40) { iter = -iter; break; }

        double beta = (rho_new / rho) * (alpha / omega);

        // p = r + beta*(p - omega*v)
        p_update_kernel<<<num_blocks_, BLOCK_SIZE>>>(
            n_, beta, omega, d_r_, d_v_, d_p_);

        // p_hat = M^{-1} p
        precond_kernel<<<num_blocks_, BLOCK_SIZE>>>(
            n_, d_diag_inv_, d_p_, d_p_hat_);

        // v = A * p_hat
        device_spmv(d_p_hat_, d_v_);
        timings_.spmv_count++;

        double rv = device_dot(d_r_hat_, d_v_);
        timings_.dot_count++;
        if (std::abs(rv) < 1e-40) { iter = -iter; break; }
        alpha = rho_new / rv;

        // s = r - alpha * v
        copy_kernel<<<num_blocks_, BLOCK_SIZE>>>(n_, d_r_, d_s_);
        axpy_kernel<<<num_blocks_, BLOCK_SIZE>>>(n_, -alpha, d_v_, d_s_);

        double snorm = std::sqrt(device_dot(d_s_, d_s_));
        timings_.dot_count++;
        if (snorm / bnorm < tol) {
            axpy_kernel<<<num_blocks_, BLOCK_SIZE>>>(
                n_, alpha, d_p_hat_, d_x_);
            break;
        }

        // s_hat = M^{-1} s
        precond_kernel<<<num_blocks_, BLOCK_SIZE>>>(
            n_, d_diag_inv_, d_s_, d_s_hat_);

        // t = A * s_hat
        device_spmv(d_s_hat_, d_t_);
        timings_.spmv_count++;

        double ts = device_dot(d_t_, d_s_);
        double tt = device_dot(d_t_, d_t_);
        timings_.dot_count += 2;
        if (std::abs(tt) < 1e-40) { iter = -iter; break; }
        omega = ts / tt;

        // x += alpha*p_hat + omega*s_hat
        axpy_kernel<<<num_blocks_, BLOCK_SIZE>>>(
            n_, alpha, d_p_hat_, d_x_);
        axpy_kernel<<<num_blocks_, BLOCK_SIZE>>>(
            n_, omega, d_s_hat_, d_x_);

        // r = s - omega * t
        copy_kernel<<<num_blocks_, BLOCK_SIZE>>>(n_, d_s_, d_r_);
        axpy_kernel<<<num_blocks_, BLOCK_SIZE>>>(n_, -omega, d_t_, d_r_);

        rnorm = std::sqrt(device_dot(d_r_, d_r_));
        timings_.dot_count++;
        if (rnorm / bnorm < tol) break;

        if (std::abs(omega) < 1e-40) { iter = -iter; break; }
        rho = rho_new;
    }

    // Copy solution back to host
    CUDA_CHECK(cudaMemcpy(solution, d_x_, n_ * sizeof(double),
                           cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventRecord(t_end));
    CUDA_CHECK(cudaEventSynchronize(t_end));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t_start, t_end));
    timings_.total_time = ms * 1e-3;

    CUDA_CHECK(cudaEventDestroy(t_start));
    CUDA_CHECK(cudaEventDestroy(t_end));

    return (iter > max_iter) ? -max_iter : iter;
}

CudaSolverTimings CudaBiCGSTAB::get_timings() const { return timings_; }

void CudaBiCGSTAB::cleanup()
{
    if (!initialized_) return;
    cudaFree(d_row_ptr_);  cudaFree(d_col_idx_);  cudaFree(d_val_);
    cudaFree(d_x_);        cudaFree(d_r_);        cudaFree(d_r_hat_);
    cudaFree(d_p_);        cudaFree(d_v_);
    cudaFree(d_s_);        cudaFree(d_t_);
    cudaFree(d_p_hat_);    cudaFree(d_s_hat_);
    cudaFree(d_diag_inv_); cudaFree(d_partial_);  cudaFree(d_scalar_);
    initialized_ = false;
}
