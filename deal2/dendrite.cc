/* ================================================================
 *  Dendrite growth phase-field simulation using deal.II + CUDA
 *
 *  Physics: three coupled PDEs (ξ, μ̃, φ̃) from the normalized
 *  phase-field model in dendrite_rewrite.py.
 *
 *  deal.II handles: mesh, FE space, assembly of Jacobian/residual
 *  CUDA   handles: BiCGSTAB linear solve with Jacobi preconditioner
 * ================================================================ */
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/function.h>
#include <deal.II/base/timer.h>
#include <deal.II/base/logstream.h>
#include <deal.II/lac/vector.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/data_out.h>

#include <fstream>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <vector>
#include <map>
#include <string>
#include <sys/stat.h>

#include "cuda_solver.h"

using namespace dealii;

/* ================================================================
 *  Physical constants & normalized parameters
 *  (reproduces dendrite_rewrite.py exactly)
 * ================================================================ */
namespace Params {
    // Physical constants
    constexpr double R_gas   = 8.314;
    constexpr double T_K     = 300.0;
    constexpr double F_const = 96485.0;
    constexpr double n_e     = 1.0;

    // Normalization scales
    constexpr double L0        = 1.0e-6;
    constexpr double tau0      = 1.0;
    constexpr double c0        = 1000.0;
    constexpr double sigma_ref = 1.0;
    constexpr double nFRT      = n_e * F_const / (R_gas * T_K);  // ≈ 38.69

    // Domain & mesh
    constexpr double LOX = 200.0;
    constexpr double LOY = 100.0;

    // Applied potential
    constexpr double PHIA_V     = -0.25;
    constexpr double PHIA_TILDE = PHIA_V * nFRT;  // ≈ −9.67

    // Time stepping
    constexpr double TF         = 10.0;
    constexpr double DT_INIT    = 0.0001;
    constexpr double DT_MIN     = 1.0e-5;
    constexpr double DT_MAX     = 0.2;
    constexpr int    ITER_LOW   = 4;
    constexpr int    ITER_HIGH  = 8;
    constexpr double DT_UP      = 1.2;
    constexpr double DT_DOWN    = 0.8;
    constexpr double SAVE_INT   = 0.1;

    // Normalized material parameters (computed from Table 1)
    inline double gamma_tilde()  { return 0.5487 / (R_gas * T_K * c0 * L0); }
    inline double ell_tilde()    { return 1.0e-6 / L0; }
    inline double W_tilde()      { return 12.0 * gamma_tilde() / ell_tilde(); }
    inline double kappa_tilde()  { return 1.5 * gamma_tilde() * ell_tilde(); }
    inline double sigma_tilde()  { return 6.25e-12 * tau0 / (L0 * L0); }
    inline double eta_tilde()    { return 1.0e-3 * tau0; }
    constexpr double alpha_bv    = 0.5;
    inline double D_l_tilde()    { return 3.179e-10 * tau0 / (L0 * L0); }
    inline double sigma_s_tilde(){ return 1.0e6 / sigma_ref; }
    inline double sigma_l_tilde(){ return 1.19  / sigma_ref; }
    inline double Csm_tilde()    { return 76.4e3 / c0; }
    inline double Clm_tilde()    { return 14.4e3 / c0; }
    inline double eps_s() {
        double cs0 = 76.4e3 * (1.0 - 1.0e-6);
        return -std::log(cs0 / (76.4e3 - cs0));
    }
    inline double eps_l() {
        return -std::log(c0 / (14.4e3 - c0));
    }
    inline double Lambda() {
        return n_e * F_const * F_const * 76.4e3 * L0 * L0
               / (sigma_ref * tau0 * R_gas * T_K);
    }
}

/* ================================================================
 *  Helper math (phase-field & lattice-gas functions)
 * ================================================================ */
inline double sigmoid(double x) {
    if (x >= 0.0) { double e = std::exp(-x); return 1.0 / (1.0 + e); }
    else           { double e = std::exp( x); return e   / (1.0 + e); }
}
inline double h_func (double x) { return x*x*x * (6*x*x - 15*x + 10); }
inline double dh_func(double x) { return 30.0 * x*x * (x - 1.0) * (x - 1.0); }
inline double ddh_func(double x){ return 60.0 * x * (x - 1.0) * (2*x - 1.0); }
inline double dg_func(double x, double W)
    { return W * 2.0 * x * (1.0 - x) * (1.0 - 2.0*x); }
inline double ddg_func(double x, double W)
    { return W * 2.0 * (1.0 - 6.0*x + 6.0*x*x); }
inline double safe_exp(double x)
    { return std::exp(std::clamp(x, -50.0, 50.0)); }

/* ================================================================
 *  Initial condition  (3-component vector function)
 * ================================================================ */
template <int dim>
class InitialCondition : public Function<dim> {
public:
    InitialCondition(double phi_a) : Function<dim>(3), phi_a_(phi_a) {}
    virtual void vector_value(const Point<dim> &p,
                              Vector<double> &values) const override {
        double x = p[0], y = (dim > 1) ? p[1] : 0.0;
        double ruido    = 0.5 * std::sin(y);
        double tanh_val = std::tanh((x - 5.0 + ruido) * 2.0);
        values[0] = 0.5 * (1.0 - tanh_val);                   // ξ
        values[1] = (x < 5.0) ? -10.0 : 0.0;                  // μ̃
        values[2] = phi_a_ * 0.5 * (1.0 - tanh_val);           // φ̃
    }
private:
    double phi_a_;
};

/* ================================================================
 *  Main problem class
 * ================================================================ */
template <int dim>
class DendriteProblem {
public:
    DendriteProblem(unsigned int nx, unsigned int ny);
    void run();

private:
    void make_mesh();
    void setup_system();
    void set_initial_conditions();
    void collect_newton_bc();
    void assemble_system();
    void extract_csr_structure();
    void extract_csr_values();
    int  solve_linear_system();
    bool newton_solve(int &total_lin_iters);
    void output_results(double time, unsigned int step);
    void write_pvd();

    // Mesh & FE
    Triangulation<dim> triangulation;
    FESystem<dim>      fe;
    DoFHandler<dim>    dof_handler;

    // Linear algebra
    SparsityPattern        sparsity_pattern;
    SparseMatrix<double>   system_matrix;
    Vector<double>         system_rhs;
    Vector<double>         present_solution;
    Vector<double>         old_solution;
    Vector<double>         newton_update;

    // Boundary values for Newton update (all zero)
    std::map<types::global_dof_index, double> bc_newton_;

    // Normalized parameters (cached)
    double W_, kappa_, sigma_, eta_, alpha_bv_;
    double D_l_, sigma_s_, sigma_l_;
    double Csm_, Clm_, eps_s_, eps_l_, Lambda_;
    double phi_a_tilde_;
    double LOX_, LOY_;
    unsigned int NX_, NY_;

    // Time
    double current_dt_;

    // CUDA solver
    CudaBiCGSTAB cuda_solver_;
    bool cuda_initialized_;
    std::vector<int>    csr_row_ptr_, csr_col_idx_;
    std::vector<double> csr_values_;

    // VTK output tracking
    std::string output_dir_;
    std::vector<std::pair<double, std::string>> pvd_entries_;
};

/* ---------------------------------------------------------------- */
template <int dim>
DendriteProblem<dim>::DendriteProblem(unsigned int nx, unsigned int ny)
    : fe(FE_Q<dim>(1), 3)   // 3 scalar components, P1
    , dof_handler(triangulation)
    , W_(Params::W_tilde())
    , kappa_(Params::kappa_tilde())
    , sigma_(Params::sigma_tilde())
    , eta_(Params::eta_tilde())
    , alpha_bv_(Params::alpha_bv)
    , D_l_(Params::D_l_tilde())
    , sigma_s_(Params::sigma_s_tilde())
    , sigma_l_(Params::sigma_l_tilde())
    , Csm_(Params::Csm_tilde())
    , Clm_(Params::Clm_tilde())
    , eps_s_(Params::eps_s())
    , eps_l_(Params::eps_l())
    , Lambda_(Params::Lambda())
    , phi_a_tilde_(Params::PHIA_TILDE)
    , LOX_(Params::LOX), LOY_(Params::LOY)
    , NX_(nx), NY_(ny)
    , current_dt_(Params::DT_INIT)
    , cuda_initialized_(false)
    , output_dir_("output")
{
    std::cout << "Normalized parameters:\n"
              << "  W=" << W_ << "  kappa=" << kappa_ << "  sigma=" << sigma_
              << "  eta=" << eta_ << "\n"
              << "  D_l=" << D_l_ << "  sigma_s=" << sigma_s_
              << "  sigma_l=" << sigma_l_ << "\n"
              << "  Csm=" << Csm_ << "  Clm=" << Clm_
              << "  eps_s=" << eps_s_ << "  eps_l=" << eps_l_ << "\n"
              << "  Lambda=" << Lambda_
              << "  phi_a_tilde=" << phi_a_tilde_ << "\n";
}

/* ==================  Mesh  ======================================= */
template <int dim>
void DendriteProblem<dim>::make_mesh()
{
    std::vector<unsigned int> reps = {NX_, NY_};
    GridGenerator::subdivided_hyper_rectangle(
        triangulation, reps,
        Point<dim>(0, 0), Point<dim>(LOX_, LOY_));
    std::cout << "Mesh: " << NX_ << "x" << NY_
              << "  cells=" << triangulation.n_active_cells() << "\n";
}

/* ==================  DOFs & sparsity  ============================ */
template <int dim>
void DendriteProblem<dim>::setup_system()
{
    dof_handler.distribute_dofs(fe);
    DoFRenumbering::Cuthill_McKee(dof_handler);

    std::cout << "DOFs: " << dof_handler.n_dofs() << "\n";

    DynamicSparsityPattern dsp(dof_handler.n_dofs());
    DoFTools::make_sparsity_pattern(dof_handler, dsp);
    sparsity_pattern.copy_from(dsp);

    system_matrix.reinit(sparsity_pattern);
    system_rhs.reinit(dof_handler.n_dofs());
    present_solution.reinit(dof_handler.n_dofs());
    old_solution.reinit(dof_handler.n_dofs());
    newton_update.reinit(dof_handler.n_dofs());
}

/* ==================  Initial conditions  ========================= */
template <int dim>
void DendriteProblem<dim>::set_initial_conditions()
{
    VectorTools::interpolate(dof_handler,
                             InitialCondition<dim>(phi_a_tilde_),
                             present_solution);

    // Enforce exact BC values at boundary DOFs
    std::map<types::global_dof_index, double> exact_bcs;

    // Left (x=0): xi=1, phi=phi_a_tilde
    VectorTools::interpolate_boundary_values(
        dof_handler, 0,
        Functions::ConstantFunction<dim>(1.0, 3),
        exact_bcs, ComponentMask({true, false, false}));
    VectorTools::interpolate_boundary_values(
        dof_handler, 0,
        Functions::ConstantFunction<dim>(phi_a_tilde_, 3),
        exact_bcs, ComponentMask({false, false, true}));

    // Right (x=LOX): xi=0, mu=0, phi=0
    VectorTools::interpolate_boundary_values(
        dof_handler, 1,
        Functions::ZeroFunction<dim>(3),
        exact_bcs);

    for (const auto &[dof, val] : exact_bcs)
        present_solution[dof] = val;

    old_solution = present_solution;
}

/* ==================  Newton BC (zero update at BC DOFs)  ========= */
template <int dim>
void DendriteProblem<dim>::collect_newton_bc()
{
    bc_newton_.clear();
    // Left: xi and phi
    VectorTools::interpolate_boundary_values(
        dof_handler, 0, Functions::ZeroFunction<dim>(3),
        bc_newton_, ComponentMask({true, false, true}));
    // Right: xi, mu, phi
    VectorTools::interpolate_boundary_values(
        dof_handler, 1, Functions::ZeroFunction<dim>(3),
        bc_newton_);
}

/* ==================  Assembly  =================================== */
template <int dim>
void DendriteProblem<dim>::assemble_system()
{
    system_matrix = 0;
    system_rhs    = 0;

    const QGauss<dim> quadrature(fe.degree + 2);   // 3-pt Gauss
    FEValues<dim> fe_values(fe, quadrature,
                            update_values | update_gradients |
                            update_quadrature_points | update_JxW_values);

    const unsigned int dpc = fe.n_dofs_per_cell();
    const unsigned int nq  = quadrature.size();

    FullMatrix<double> cell_matrix(dpc, dpc);
    Vector<double>     cell_rhs(dpc);
    std::vector<types::global_dof_index> local_dof_indices(dpc);

    // Extractors for the 3 scalar fields
    const FEValuesExtractors::Scalar xi_ext(0);
    const FEValuesExtractors::Scalar mu_ext(1);
    const FEValuesExtractors::Scalar phi_ext(2);

    // Storage for solution values at quadrature points
    std::vector<double> xi_vals(nq), mu_vals(nq), phi_vals(nq);
    std::vector<double> xi_n_vals(nq), mu_n_vals(nq), phi_n_vals(nq);
    std::vector<Tensor<1, dim>> xi_grads(nq), mu_grads(nq), phi_grads(nq);

    const double dt    = current_dt_;
    const double inv_dt = 1.0 / dt;
    const double CsmClm = Csm_ / Clm_;

    for (const auto &cell : dof_handler.active_cell_iterators()) {
        fe_values.reinit(cell);
        cell_matrix = 0;
        cell_rhs    = 0;
        cell->get_dof_indices(local_dof_indices);

        // Evaluate current and old solutions at quadrature points
        fe_values[xi_ext].get_function_values(present_solution, xi_vals);
        fe_values[mu_ext].get_function_values(present_solution, mu_vals);
        fe_values[phi_ext].get_function_values(present_solution, phi_vals);
        fe_values[xi_ext].get_function_values(old_solution, xi_n_vals);
        fe_values[mu_ext].get_function_values(old_solution, mu_n_vals);
        fe_values[phi_ext].get_function_values(old_solution, phi_n_vals);
        fe_values[xi_ext].get_function_gradients(present_solution, xi_grads);
        fe_values[mu_ext].get_function_gradients(present_solution, mu_grads);
        fe_values[phi_ext].get_function_gradients(present_solution, phi_grads);

        for (unsigned int q = 0; q < nq; ++q) {
            const double JxW = fe_values.JxW(q);
            const double xi  = xi_vals[q],  mu  = mu_vals[q],  phi  = phi_vals[q];
            const double xi_n= xi_n_vals[q],mu_n= mu_n_vals[q];
            const Tensor<1,dim> &gxi  = xi_grads[q];
            const Tensor<1,dim> &gmu  = mu_grads[q];
            const Tensor<1,dim> &gphi = phi_grads[q];

            // --- intermediate quantities ---
            const double hv   = h_func(xi);
            const double dhv  = dh_func(xi);
            const double ddhv = ddh_func(xi);
            const double hv_n = h_func(xi_n);
            const double dgv  = dg_func(xi, W_);
            const double ddgv = ddg_func(xi, W_);

            const double th_s  = sigmoid(mu - eps_s_);
            const double th_l  = sigmoid(mu - eps_l_);
            const double dth_s = th_s * (1.0 - th_s);
            const double dth_l = th_l * (1.0 - th_l);
            const double d2th_s = dth_s * (1.0 - 2.0*th_s);
            const double d2th_l = dth_l * (1.0 - 2.0*th_l);

            const double chi_val = dth_s * CsmClm * hv + dth_l * (1.0 - hv);
            const double D_eff   = D_l_ * th_l * std::pow(1.0 - hv, 3);
            const double ft_val  = CsmClm * th_s - th_l;
            const double sig_eff = sigma_s_ * hv + sigma_l_ * (1.0 - hv);

            const double exp_a = safe_exp((1.0 - alpha_bv_) * phi);
            const double exp_c = safe_exp(-alpha_bv_ * phi);
            const double c_plus= Clm_ * th_l * (1.0 - hv);
            const double BV    = exp_a - c_plus * exp_c;

            // --- Jacobian helper derivatives ---
            const double dBV_dxi  =  Clm_ * th_l * dhv * exp_c;
            const double dBV_dmu  = -Clm_ * dth_l * (1.0 - hv) * exp_c;
            const double dBV_dphi = (1.0 - alpha_bv_)*exp_a + alpha_bv_*c_plus*exp_c;

            const double dchi_dxi = dhv * (dth_s * CsmClm - dth_l);
            const double dchi_dmu = d2th_s * CsmClm * hv + d2th_l * (1.0 - hv);

            const double dDeff_dxi = -3.0 * D_l_ * th_l
                                     * std::pow(1.0 - hv, 2) * dhv;
            const double dDeff_dmu = D_l_ * dth_l * std::pow(1.0 - hv, 3);

            const double dft_dmu  = CsmClm * dth_s - dth_l;
            const double dsig_dxi = (sigma_s_ - sigma_l_) * dhv;

            // time-derivative helper
            const double xi_dot = (xi - xi_n) * inv_dt;
            const double mu_dot = (mu - mu_n) * inv_dt;
            const double h_dot  = (hv - hv_n) * inv_dt;

            for (unsigned int i = 0; i < dpc; ++i) {
                const double v_xi  = fe_values[xi_ext].value(i, q);
                const double v_mu  = fe_values[mu_ext].value(i, q);
                const double v_phi = fe_values[phi_ext].value(i, q);
                const Tensor<1,dim> gv_xi  = fe_values[xi_ext].gradient(i, q);
                const Tensor<1,dim> gv_mu  = fe_values[mu_ext].gradient(i, q);
                const Tensor<1,dim> gv_phi = fe_values[phi_ext].gradient(i, q);

                // --- Residual  (RHS = -F) ---
                double res_i = 0.0;
                // F1: phase field
                res_i += xi_dot * v_xi;
                res_i += sigma_ * kappa_ * (gxi * gv_xi);
                res_i += sigma_ * dgv * v_xi;
                res_i += eta_ * dhv * BV * v_xi;
                // F2: chemical potential
                res_i += chi_val * mu_dot * v_mu;
                res_i += D_eff * (gmu * gv_mu);
                res_i += D_eff * (gphi * gv_mu);
                res_i += h_dot * ft_val * v_mu;
                // F3: electric potential
                res_i += sig_eff * (gphi * gv_phi);
                res_i += Lambda_ * xi_dot * v_phi;

                cell_rhs(i) -= res_i * JxW;

                for (unsigned int j = 0; j < dpc; ++j) {
                    const double N_xi  = fe_values[xi_ext].value(j, q);
                    const double N_mu  = fe_values[mu_ext].value(j, q);
                    const double N_phi = fe_values[phi_ext].value(j, q);
                    const Tensor<1,dim> gN_xi  = fe_values[xi_ext].gradient(j, q);
                    const Tensor<1,dim> gN_mu  = fe_values[mu_ext].gradient(j, q);
                    const Tensor<1,dim> gN_phi = fe_values[phi_ext].gradient(j, q);

                    double jac = 0.0;

                    // ∂F1/∂ξ
                    jac += N_xi * inv_dt * v_xi;
                    jac += sigma_ * kappa_ * (gN_xi * gv_xi);
                    jac += sigma_ * ddgv * N_xi * v_xi;
                    jac += eta_ * ddhv * N_xi * BV * v_xi;
                    jac += eta_ * dhv * dBV_dxi * N_xi * v_xi;
                    // ∂F1/∂μ
                    jac += eta_ * dhv * dBV_dmu * N_mu * v_xi;
                    // ∂F1/∂φ
                    jac += eta_ * dhv * dBV_dphi * N_phi * v_xi;

                    // ∂F2/∂ξ
                    jac += dchi_dxi * N_xi * mu_dot * v_mu;
                    jac += dDeff_dxi * N_xi * (gmu * gv_mu);
                    jac += dDeff_dxi * N_xi * (gphi * gv_mu);
                    jac += dhv * N_xi * inv_dt * ft_val * v_mu;
                    // ∂F2/∂μ
                    jac += dchi_dmu * N_mu * mu_dot * v_mu;
                    jac += chi_val * N_mu * inv_dt * v_mu;
                    jac += dDeff_dmu * N_mu * (gmu * gv_mu);
                    jac += D_eff * (gN_mu * gv_mu);
                    jac += dDeff_dmu * N_mu * (gphi * gv_mu);
                    jac += h_dot * dft_dmu * N_mu * v_mu;
                    // ∂F2/∂φ
                    jac += D_eff * (gN_phi * gv_mu);

                    // ∂F3/∂ξ
                    jac += dsig_dxi * N_xi * (gphi * gv_phi);
                    jac += Lambda_ * N_xi * inv_dt * v_phi;
                    // ∂F3/∂φ
                    jac += sig_eff * (gN_phi * gv_phi);

                    cell_matrix(i, j) += jac * JxW;
                }
            }
        }

        // Distribute to global
        for (unsigned int i = 0; i < dpc; ++i) {
            system_rhs(local_dof_indices[i]) += cell_rhs(i);
            for (unsigned int j = 0; j < dpc; ++j)
                system_matrix.add(local_dof_indices[i],
                                  local_dof_indices[j],
                                  cell_matrix(i, j));
        }
    }

    // Apply boundary conditions to the Newton system
    MatrixTools::apply_boundary_values(bc_newton_,
                                       system_matrix,
                                       newton_update,
                                       system_rhs);
}

/* ==================  CSR extraction  ============================= */
template <int dim>
void DendriteProblem<dim>::extract_csr_structure()
{
    const unsigned int n   = system_matrix.n();
    const unsigned int nnz = sparsity_pattern.n_nonzero_elements();
    csr_row_ptr_.resize(n + 1);
    csr_col_idx_.resize(nnz);
    csr_values_.resize(nnz);

    unsigned int idx = 0;
    for (unsigned int row = 0; row < n; ++row) {
        csr_row_ptr_[row] = static_cast<int>(idx);
        for (auto it = system_matrix.begin(row);
             it != system_matrix.end(row); ++it) {
            csr_col_idx_[idx] = static_cast<int>(it->column());
            csr_values_[idx]  = it->value();
            ++idx;
        }
    }
    csr_row_ptr_[n] = static_cast<int>(nnz);
}

template <int dim>
void DendriteProblem<dim>::extract_csr_values()
{
    unsigned int idx = 0;
    for (unsigned int row = 0; row < system_matrix.n(); ++row)
        for (auto it = system_matrix.begin(row);
             it != system_matrix.end(row); ++it)
            csr_values_[idx++] = it->value();
}

/* ==================  Linear solve (CUDA BiCGSTAB)  =============== */
template <int dim>
int DendriteProblem<dim>::solve_linear_system()
{
    if (!cuda_initialized_) {
        extract_csr_structure();
        cuda_solver_.init(static_cast<int>(system_matrix.n()),
                          static_cast<int>(sparsity_pattern.n_nonzero_elements()),
                          csr_row_ptr_.data(), csr_col_idx_.data());
        cuda_initialized_ = true;
    } else {
        extract_csr_values();
    }

    cuda_solver_.update_matrix(csr_values_.data());

    // Prepare RHS and solution buffers
    std::vector<double> rhs_buf(system_rhs.size());
    std::vector<double> sol_buf(newton_update.size(), 0.0);
    for (unsigned int i = 0; i < system_rhs.size(); ++i)
        rhs_buf[i] = system_rhs[i];

    int iters = cuda_solver_.solve(rhs_buf.data(), sol_buf.data(),
                                    1e-10, 2000);

    for (unsigned int i = 0; i < newton_update.size(); ++i)
        newton_update[i] = sol_buf[i];

    return iters;
}

/* ==================  Newton iteration  =========================== */
template <int dim>
bool DendriteProblem<dim>::newton_solve(int &total_lin_iters)
{
    const int    max_newton = 50;
    const double atol = 1e-6;
    const double rtol = 1e-5;
    total_lin_iters = 0;

    double initial_residual = -1.0;
    int newton_iters = 0;

    for (int k = 0; k < max_newton; ++k) {
        assemble_system();

        double res_norm = system_rhs.l2_norm();
        if (k == 0) initial_residual = res_norm;

        if (res_norm < atol ||
            (initial_residual > 0 && res_norm < rtol * initial_residual)) {
            newton_iters = k;
            return true;
        }

        int lin_iters = solve_linear_system();
        if (lin_iters < 0) {
            std::cout << "  BiCGSTAB breakdown at Newton iter " << k << "\n";
            return false;
        }
        total_lin_iters += lin_iters;

        present_solution += newton_update;
        newton_iters = k + 1;
    }

    // Check final residual
    assemble_system();
    double final_res = system_rhs.l2_norm();
    if (final_res < atol ||
        (initial_residual > 0 && final_res < rtol * initial_residual))
        return true;

    std::cout << "  Newton did not converge: residual = " << final_res << "\n";
    return false;
}

/* ==================  VTK output  ================================= */
template <int dim>
void DendriteProblem<dim>::output_results(double time, unsigned int step)
{
    std::vector<std::string> names = {"xi", "mu_tilde", "phi_tilde"};
    DataOut<dim> data_out;
    data_out.attach_dof_handler(dof_handler);
    data_out.add_data_vector(present_solution, names);
    data_out.build_patches();

    std::string fname = "solution_" + Utilities::int_to_string(step, 5) + ".vtu";
    std::ofstream out(output_dir_ + "/" + fname);
    data_out.write_vtu(out);

    pvd_entries_.emplace_back(time, fname);
}

template <int dim>
void DendriteProblem<dim>::write_pvd()
{
    std::ofstream pvd(output_dir_ + "/solution.pvd");
    pvd << "<?xml version=\"1.0\"?>\n"
        << "<VTKFile type=\"Collection\" version=\"0.1\">\n"
        << "  <Collection>\n";
    for (const auto &[t, f] : pvd_entries_)
        pvd << "    <DataSet timestep=\"" << t
            << "\" file=\"" << f << "\"/>\n";
    pvd << "  </Collection>\n</VTKFile>\n";
}

/* ==================  Time loop  ================================== */
template <int dim>
void DendriteProblem<dim>::run()
{
    Timer timer;
    timer.start();

    make_mesh();
    setup_system();
    set_initial_conditions();
    collect_newton_bc();

    mkdir(output_dir_.c_str(), 0755);

    // Save IC
    unsigned int save_step = 0;
    output_results(0.0, save_step++);
    std::cout << "Initial condition saved.\n";

    double t  = 0.0;
    double dt = Params::DT_INIT;
    int    n  = 0;
    double next_save = Params::SAVE_INT;

    double total_assembly_time = 0.0;
    double total_cuda_time     = 0.0;

    std::cout << "--- Solving, Tf = " << Params::TF << " ---\n";

    while (t < Params::TF) {
        double dt_cur = std::min(dt, Params::TF - t);
        if (dt_cur < Params::DT_MIN / 2.0) {
            std::cout << "dt too small. Ending.\n";
            break;
        }
        current_dt_ = dt_cur;

        Timer step_timer;
        step_timer.start();

        int total_lin_iters = 0;
        bool converged = newton_solve(total_lin_iters);

        step_timer.stop();
        auto timings = cuda_solver_.get_timings();
        total_cuda_time += timings.total_time;

        if (!converged) {
            std::cout << "  Step " << n+1 << " failed (t=" << t
                      << ", dt=" << dt_cur << ")\n";
            present_solution = old_solution;
            double dt_new = std::max(dt_cur * 0.5, Params::DT_MIN);
            if (std::abs(dt_new - Params::DT_MIN) < 1e-15 &&
                std::abs(dt_cur - Params::DT_MIN) < 1e-15) {
                std::cout << "Failed at dt_min. Aborting.\n";
                break;
            }
            dt = dt_new;
            continue;
        }

        t += dt_cur;
        ++n;
        old_solution = present_solution;

        // Adaptive dt (based on Newton iterations = total_lin_iters proxy)
        // Use Newton convergence speed as indicator
        int newton_iters_approx = total_lin_iters;  // rough proxy
        if (total_lin_iters < Params::ITER_LOW * 100)
            dt = std::min(dt * Params::DT_UP, Params::DT_MAX);
        else if (total_lin_iters > Params::ITER_HIGH * 100)
            dt = std::max(dt * Params::DT_DOWN, Params::DT_MIN);

        if (n % 1 == 0)
            std::cout << "step=" << n << "  t=" << t
                      << "  dt=" << dt_cur
                      << "  lin_iters=" << total_lin_iters
                      << "  cuda_time=" << timings.total_time << "s\n";

        // Periodic save
        if (t >= next_save - dt_cur / 2.0) {
            output_results(t, save_step++);
            std::cout << "  Saved at t=" << t << "\n";
            next_save = (std::floor(t / Params::SAVE_INT) + 1) * Params::SAVE_INT;
            if (std::abs(next_save - t) < 1e-10) next_save += Params::SAVE_INT;
        }
    }

    write_pvd();
    timer.stop();

    std::cout << "\n=== Performance Summary ===\n"
              << "Total wall time:  " << timer.wall_time() << " s\n"
              << "Total CUDA solve: " << total_cuda_time << " s\n"
              << "Time steps:       " << n << "\n"
              << "Final time:       " << t << "\n";

    cuda_solver_.cleanup();
}

/* ==================  main  ======================================= */
int main(int argc, char *argv[])
{
    unsigned int NX = 400, NY = 200;
    if (argc >= 3) {
        NX = static_cast<unsigned int>(std::atoi(argv[1]));
        NY = static_cast<unsigned int>(std::atoi(argv[2]));
    }
    std::cout << "Dendrite simulation: " << NX << " x " << NY << " mesh\n";
    DendriteProblem<2> problem(NX, NY);
    problem.run();
    return 0;
}
