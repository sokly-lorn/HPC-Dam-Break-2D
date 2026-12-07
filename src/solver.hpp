#pragma once

#include "config.hpp"
#include "physics.hpp"

#include <string>
#include <vector>

struct RunStats {
    int steps = 0;
    double final_time = 0.0;
    double wall_time_s = 0.0; // compute-only wall-clock time (excludes I/O)
    double cpu_time_s = 0.0;  // process CPU time (user + system, excludes I/O)
    double initial_mass = 0.0;
    double final_mass = 0.0;
    double max_rel_mass_err = 0.0;
    double min_h = 0.0;
    double max_abs_hu = 0.0;
    double max_abs_hv = 0.0;
    int snapshots_written = 0;
    bool unstable = false;
    std::string error_message;
};

// Reusable workspace buffers to avoid per-step heap allocations.
struct SolverWorkspace {
    std::vector<HydrostaticFlux> fx;
    std::vector<HydrostaticFlux> fy;
    std::vector<double> rhs_h;
    std::vector<double> rhs_hu;
    std::vector<double> rhs_hv;
    std::vector<double> u_buf;
    std::vector<double> v_buf;
    std::vector<double> eta_buf;
    std::vector<double> h1;
    std::vector<double> hu1;
    std::vector<double> hv1;

    void resize(const Grid& grid);
};

// Compute adaptive CFL time step over all interior cells:
//   dt = C_CFL * min_{i,j} min(dx / (|u| + c), dy / (|v| + c)).
double stable_dt(const Config& cfg, const Grid& grid);

// First-order RHS (-div F + S) with hydrostatic or centered bed treatment.
void compute_rhs_first_order(const Config& cfg, Grid& grid, SolverWorkspace& work);

// Second-order MUSCL (minmod on h, eta, u, v) + hydrostatic reconstruction + well-balanced cell source.
void compute_rhs_muscl(const Config& cfg, Grid& grid, SolverWorkspace& work);

// Advance one explicit Euler step (1st-order).
void step_euler(const Config& cfg, Grid& grid, double dt, SolverWorkspace& work);

// Advance one SSP-RK2 (Heun) step with MUSCL reconstruction (2nd-order).
void step_ssp_rk2(const Config& cfg, Grid& grid, double dt, SolverWorkspace& work);

// Run a complete simulation from t = 0 to t_end (or max_steps) and return diagnostics.
RunStats run_simulation(const Config& cfg, Grid& grid);
