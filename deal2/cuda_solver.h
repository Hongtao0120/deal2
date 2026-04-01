#ifndef CUDA_SOLVER_H
#define CUDA_SOLVER_H

struct CudaSolverTimings {
    double spmv_time;
    double dot_time;
    double total_time;
    int    spmv_count;
    int    dot_count;
};

class CudaBiCGSTAB {
public:
    CudaBiCGSTAB();
    ~CudaBiCGSTAB();

    // Allocate device memory and copy sparsity structure (call once)
    void init(int n, int nnz, const int *row_ptr, const int *col_idx);

    // Copy new matrix values to device (call before each solve)
    void update_matrix(const double *values);

    // Solve Ax = b.  Returns iteration count (negative on failure).
    // `solution` is output only (initial guess is always zero).
    int solve(const double *rhs, double *solution,
              double tol = 1e-10, int max_iter = 2000);

    CudaSolverTimings get_timings() const;
    void cleanup();

private:
    int  n_, nnz_;
    bool initialized_;

    /* --- device pointers --- */
    // matrix (CSR)
    int    *d_row_ptr_, *d_col_idx_;
    double *d_val_;
    // work vectors
    double *d_x_, *d_r_, *d_r_hat_, *d_p_, *d_v_;
    double *d_s_, *d_t_, *d_p_hat_, *d_s_hat_;
    double *d_diag_inv_;           // Jacobi preconditioner
    // reduction workspace
    double *d_partial_;            // one partial sum per block
    double *d_scalar_;             // single scalar result

    int num_blocks_;               // grid size for n-element kernels
    CudaSolverTimings timings_;

    /* --- helpers (operate on device pointers) --- */
    double device_dot(const double *x, const double *y);
    void   device_spmv(const double *x, double *y);
};

#endif // CUDA_SOLVER_H
