#include "solver.hpp"
#include "io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <sys/resource.h>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

double get_process_cpu_time_s() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    const double user = ru.ru_utime.tv_sec + ru.ru_utime.tv_usec * 1e-6;
    const double sys  = ru.ru_stime.tv_sec + ru.ru_stime.tv_usec * 1e-6;
    return user + sys;
}

double get_wall_time_s() {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
#endif
}

inline HydrostaticFlux eval_face_flux(
    bool use_hydrostatic,
    double hL, double unL, double utL, double bL,
    double hR, double unR, double utR, double bR,
    double g
) {
    if (use_hydrostatic) {
        return hydrostatic_face_flux(hL, unL, utL, bL, hR, unR, utR, bR, g);
    }
    const Flux F = rusanov_flux(hL, unL, utL, hR, unR, utR, g);
    return HydrostaticFlux{F, F};
}

} // namespace

void SolverWorkspace::resize(const Grid& grid) {
    const size_t n_int = static_cast<size_t>(grid.nx) * static_cast<size_t>(grid.ny);
    const size_t n_all = static_cast<size_t>(grid.stride_x) * static_cast<size_t>(grid.stride_y);
    fx.resize(static_cast<size_t>(grid.ny) * static_cast<size_t>(grid.nx + 1));
    fy.resize(static_cast<size_t>(grid.ny + 1) * static_cast<size_t>(grid.nx));
    rhs_h.resize(n_int);
    rhs_hu.resize(n_int);
    rhs_hv.resize(n_int);
    u_buf.resize(n_all);
    v_buf.resize(n_all);
    eta_buf.resize(n_all);
    h1.resize(n_int);
    hu1.resize(n_int);
    hv1.resize(n_int);
}

double stable_dt(const Config& cfg, const Grid& grid) {
    double min_ratio = std::numeric_limits<double>::infinity();
    const int nx = grid.nx;
    const int ny = grid.ny;
    const double dx = grid.dx;
    const double dy = grid.dy;
    const double g = cfg.g;
    const double h_dry = cfg.h_dry;

    #pragma omp parallel for collapse(2) reduction(min : min_ratio) schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const size_t k = grid.idx(i, j);
            const double h = grid.h[k];
            const double u = velocity(h, grid.hu[k], h_dry);
            const double v = velocity(h, grid.hv[k], h_dry);
            const double c = wave_speed(h, g);

            const double sx = std::fabs(u) + c;
            const double sy = std::fabs(v) + c;

            if (sx > 0.0) {
                min_ratio = std::min(min_ratio, dx / sx);
            }
            if (sy > 0.0) {
                min_ratio = std::min(min_ratio, dy / sy);
            }
        }
    }

    if (!std::isfinite(min_ratio)) {
        return cfg.t_end;
    }
    return cfg.cfl * min_ratio;
}

void compute_rhs_first_order(
    const Config& cfg,
    Grid& grid,
    SolverWorkspace& work
) {
    fill_ghosts(cfg, grid);

    const int nx = grid.nx;
    const int ny = grid.ny;
    const int ng = grid.ng;
    const double g = cfg.g;
    const double h_dry = cfg.h_dry;
    const double inv_dx = 1.0 / grid.dx;
    const double inv_dy = 1.0 / grid.dy;

    const bool use_hydrostatic = (cfg.bed_scheme == "hydrostatic");
    if (!use_hydrostatic && cfg.bed_scheme != "centered") {
        throw std::invalid_argument("Unknown bed_scheme: '" + cfg.bed_scheme + "'");
    }

    if (cfg.kernel == "two_pass") {
        // Option A (race-free two-pass): compute face-flux arrays in parallel, then assemble RHS.
        const int nfx = nx + 1;
        #pragma omp parallel
        {
            #pragma omp for schedule(static)
            for (int j = 0; j < ny; ++j) {
                const int jj = j + ng;
                for (int i = 0; i <= nx; ++i) {
                    const size_t kL = grid.raw(i + ng - 1, jj);
                    const size_t kR = grid.raw(i + ng,     jj);

                    const double hL = grid.h[kL];
                    const double uL = velocity(hL, grid.hu[kL], h_dry);
                    const double vL = velocity(hL, grid.hv[kL], h_dry);

                    const double hR = grid.h[kR];
                    const double uR = velocity(hR, grid.hu[kR], h_dry);
                    const double vR = velocity(hR, grid.hv[kR], h_dry);

                    work.fx[static_cast<size_t>(j) * nfx + i] = eval_face_flux(
                        use_hydrostatic, hL, uL, vL, grid.b[kL], hR, uR, vR, grid.b[kR], g
                    );
                }
            }

            #pragma omp for schedule(static)
            for (int j = 0; j <= ny; ++j) {
                const int jj_bot = j + ng - 1;
                const int jj_top = j + ng;
                for (int i = 0; i < nx; ++i) {
                    const size_t kB = grid.raw(i + ng, jj_bot);
                    const size_t kT = grid.raw(i + ng, jj_top);

                    const double hB = grid.h[kB];
                    const double uB = velocity(hB, grid.hu[kB], h_dry);
                    const double vB = velocity(hB, grid.hv[kB], h_dry);

                    const double hT = grid.h[kT];
                    const double uT = velocity(hT, grid.hu[kT], h_dry);
                    const double vT = velocity(hT, grid.hv[kT], h_dry);

                    work.fy[static_cast<size_t>(j) * nx + i] = eval_face_flux(
                        use_hydrostatic, hB, vB, uB, grid.b[kB], hT, vT, uT, grid.b[kT], g
                    );
                }
            }

            #pragma omp for schedule(static)
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const Flux& fL = work.fx[static_cast<size_t>(j) * nfx + i].right;
                    const Flux& fR = work.fx[static_cast<size_t>(j) * nfx + (i + 1)].left;
                    const Flux& gB = work.fy[static_cast<size_t>(j) * nx + i].right;
                    const Flux& gT = work.fy[static_cast<size_t>(j + 1) * nx + i].left;

                    const size_t out_k = static_cast<size_t>(j) * nx + i;
                    double rh = -(fR.mass       - fL.mass)       * inv_dx
                                -(gT.mass       - gB.mass)       * inv_dy;
                    double ru = -(fR.normal     - fL.normal)     * inv_dx
                                -(gT.tangential - gB.tangential) * inv_dy;
                    double rv = -(fR.tangential - fL.tangential) * inv_dx
                                -(gT.normal     - gB.normal)     * inv_dy;

                    if (!use_hydrostatic) {
                        const size_t k = grid.idx(i, j);
                        const double hij = grid.h[k];
                        const double dbdx = 0.5 * inv_dx *
                            (grid.b[grid.idx(i + 1, j)] - grid.b[grid.idx(i - 1, j)]);
                        const double dbdy = 0.5 * inv_dy *
                            (grid.b[grid.idx(i, j + 1)] - grid.b[grid.idx(i, j - 1)]);
                        ru -= g * hij * dbdx;
                        rv -= g * hij * dbdy;
                    }

                    work.rhs_h[out_k]  = rh;
                    work.rhs_hu[out_k] = ru;
                    work.rhs_hv[out_k] = rv;
                }
            }
        }
    } else if (cfg.kernel == "gather") {
        // Option B (race-free gather form): each cell computes its own 4 face fluxes.
        #pragma omp parallel for collapse(2) schedule(static)
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const size_t kC = grid.idx(i, j);
                const size_t kL = grid.idx(i - 1, j);
                const size_t kR = grid.idx(i + 1, j);
                const size_t kB = grid.idx(i, j - 1);
                const size_t kT = grid.idx(i, j + 1);

                const double hC = grid.h[kC], bC = grid.b[kC];
                const double uC = velocity(hC, grid.hu[kC], h_dry);
                const double vC = velocity(hC, grid.hv[kC], h_dry);

                const double hL = grid.h[kL], bL = grid.b[kL];
                const double uL = velocity(hL, grid.hu[kL], h_dry);
                const double vL = velocity(hL, grid.hv[kL], h_dry);

                const double hR = grid.h[kR], bR = grid.b[kR];
                const double uR = velocity(hR, grid.hu[kR], h_dry);
                const double vR = velocity(hR, grid.hv[kR], h_dry);

                const double hB = grid.h[kB], bB = grid.b[kB];
                const double uB = velocity(hB, grid.hu[kB], h_dry);
                const double vB = velocity(hB, grid.hv[kB], h_dry);

                const double hT = grid.h[kT], bT = grid.b[kT];
                const double uT = velocity(hT, grid.hu[kT], h_dry);
                const double vT = velocity(hT, grid.hv[kT], h_dry);

                const Flux fL = eval_face_flux(use_hydrostatic, hL, uL, vL, bL, hC, uC, vC, bC, g).right;
                const Flux fR = eval_face_flux(use_hydrostatic, hC, uC, vC, bC, hR, uR, vR, bR, g).left;
                const Flux gB = eval_face_flux(use_hydrostatic, hB, vB, uB, bB, hC, vC, uC, bC, g).right;
                const Flux gT = eval_face_flux(use_hydrostatic, hC, vC, uC, bC, hT, vT, uT, bT, g).left;

                const size_t out_k = static_cast<size_t>(j) * nx + i;
                double rh = -(fR.mass       - fL.mass)       * inv_dx
                            -(gT.mass       - gB.mass)       * inv_dy;
                double ru = -(fR.normal     - fL.normal)     * inv_dx
                            -(gT.tangential - gB.tangential) * inv_dy;
                double rv = -(fR.tangential - fL.tangential) * inv_dx
                            -(gT.normal     - gB.normal)     * inv_dy;

                if (!use_hydrostatic) {
                    ru -= g * hC * 0.5 * inv_dx * (bR - bL);
                    rv -= g * hC * 0.5 * inv_dy * (bT - bB);
                }

                work.rhs_h[out_k]  = rh;
                work.rhs_hu[out_k] = ru;
                work.rhs_hv[out_k] = rv;
            }
        }
    } else if (cfg.kernel == "gather_precomp") {
        // Gather with precomputed velocities (avoids repeated hu/h divisions).
        #pragma omp parallel
        {
            #pragma omp for schedule(static)
            for (int jj = ng - 1; jj < ng + ny + 1; ++jj) {
                for (int ii = ng - 1; ii < ng + nx + 1; ++ii) {
                    const size_t k = grid.raw(ii, jj);
                    const double hk = grid.h[k];
                    work.u_buf[k] = velocity(hk, grid.hu[k], h_dry);
                    work.v_buf[k] = velocity(hk, grid.hv[k], h_dry);
                }
            }

            #pragma omp for schedule(static)
            for (int j = 0; j < ny; ++j) {
                const int jj = j + ng;
                for (int i = 0; i < nx; ++i) {
                    const int ii = i + ng;
                    const size_t kC = grid.raw(ii, jj);
                    const size_t kL = kC - 1;
                    const size_t kR = kC + 1;
                    const size_t kB = kC - grid.stride_x;
                    const size_t kT = kC + grid.stride_x;

                    const double hC = grid.h[kC], bC = grid.b[kC], uC = work.u_buf[kC], vC = work.v_buf[kC];
                    const double hL = grid.h[kL], bL = grid.b[kL], uL = work.u_buf[kL], vL = work.v_buf[kL];
                    const double hR = grid.h[kR], bR = grid.b[kR], uR = work.u_buf[kR], vR = work.v_buf[kR];
                    const double hB = grid.h[kB], bB = grid.b[kB], uB = work.u_buf[kB], vB = work.v_buf[kB];
                    const double hT = grid.h[kT], bT = grid.b[kT], uT = work.u_buf[kT], vT = work.v_buf[kT];

                    const Flux fL = eval_face_flux(use_hydrostatic, hL, uL, vL, bL, hC, uC, vC, bC, g).right;
                    const Flux fR = eval_face_flux(use_hydrostatic, hC, uC, vC, bC, hR, uR, vR, bR, g).left;
                    const Flux gB = eval_face_flux(use_hydrostatic, hB, vB, uB, bB, hC, vC, uC, bC, g).right;
                    const Flux gT = eval_face_flux(use_hydrostatic, hC, vC, uC, bC, hT, vT, uT, bT, g).left;

                    const size_t out_k = static_cast<size_t>(j) * nx + i;
                    double rh = -(fR.mass       - fL.mass)       * inv_dx
                                -(gT.mass       - gB.mass)       * inv_dy;
                    double ru = -(fR.normal     - fL.normal)     * inv_dx
                                -(gT.tangential - gB.tangential) * inv_dy;
                    double rv = -(fR.tangential - fL.tangential) * inv_dx
                                -(gT.normal     - gB.normal)     * inv_dy;

                    if (!use_hydrostatic) {
                        ru -= g * hC * 0.5 * inv_dx * (bR - bL);
                        rv -= g * hC * 0.5 * inv_dy * (bT - bB);
                    }

                    work.rhs_h[out_k]  = rh;
                    work.rhs_hu[out_k] = ru;
                    work.rhs_hv[out_k] = rv;
                }
            }
        }
    } else {
        throw std::invalid_argument("Unknown kernel: '" + cfg.kernel + "'");
    }
}

void compute_rhs_muscl(const Config& cfg, Grid& grid, SolverWorkspace& work) {
    fill_ghosts(cfg, grid);

    const int nx = grid.nx;
    const int ny = grid.ny;
    const int ng = grid.ng;
    const int sx = grid.stride_x;
    const int sy = grid.stride_y;
    const double g = cfg.g;
    const double h_dry = cfg.h_dry;
    const double inv_dx = 1.0 / grid.dx;
    const double inv_dy = 1.0 / grid.dy;
    const int nfx = nx + 1;

    // Single parallel region:
    //   0) Precompute u, v, and surface elevation eta = h + b across all cells (incl. 2 ghost rings)
    //   1) Reconstruct x-face edge states via minmod and evaluate hydrostatic fluxes
    //   2) Reconstruct y-face edge states via minmod and evaluate hydrostatic fluxes
    //   3) Assemble conservative flux divergence + well-balanced cell-centered bed source
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int jj = 0; jj < sy; ++jj) {
            for (int ii = 0; ii < sx; ++ii) {
                const size_t k = grid.raw(ii, jj);
                const double hk = grid.h[k];
                work.u_buf[k]   = velocity(hk, grid.hu[k], h_dry);
                work.v_buf[k]   = velocity(hk, grid.hv[k], h_dry);
                work.eta_buf[k] = hk + grid.b[k];
            }
        }

        // x-faces: between cell L = (i + ng - 1, jj) and cell R = (i + ng, jj)
        #pragma omp for schedule(static)
        for (int j = 0; j < ny; ++j) {
            const int jj = j + ng;
            for (int i = 0; i <= nx; ++i) {
                const size_t kL = grid.raw(i + ng - 1, jj);
                const size_t kR = kL + 1;

                // Right edge of left cell L
                const double hL_p   = grid.h[kL]       + 0.5 * minmod(grid.h[kL]       - grid.h[kL - 1],       grid.h[kR]       - grid.h[kL]);
                const double etaL_p = work.eta_buf[kL] + 0.5 * minmod(work.eta_buf[kL] - work.eta_buf[kL - 1], work.eta_buf[kR] - work.eta_buf[kL]);
                const double uL_p   = work.u_buf[kL]   + 0.5 * minmod(work.u_buf[kL]   - work.u_buf[kL - 1],   work.u_buf[kR]   - work.u_buf[kL]);
                const double vL_p   = work.v_buf[kL]   + 0.5 * minmod(work.v_buf[kL]   - work.v_buf[kL - 1],   work.v_buf[kR]   - work.v_buf[kL]);
                const double bL_p   = etaL_p - hL_p;

                // Left edge of right cell R
                const double hR_m   = grid.h[kR]       - 0.5 * minmod(grid.h[kR]       - grid.h[kL],       grid.h[kR + 1]       - grid.h[kR]);
                const double etaR_m = work.eta_buf[kR] - 0.5 * minmod(work.eta_buf[kR] - work.eta_buf[kL], work.eta_buf[kR + 1] - work.eta_buf[kR]);
                const double uR_m   = work.u_buf[kR]   - 0.5 * minmod(work.u_buf[kR]   - work.u_buf[kL],   work.u_buf[kR + 1]   - work.u_buf[kR]);
                const double vR_m   = work.v_buf[kR]   - 0.5 * minmod(work.v_buf[kR]   - work.v_buf[kL],   work.v_buf[kR + 1]   - work.v_buf[kR]);
                const double bR_m   = etaR_m - hR_m;

                work.fx[static_cast<size_t>(j) * nfx + i] = hydrostatic_face_flux(
                    hL_p, uL_p, vL_p, bL_p, hR_m, uR_m, vR_m, bR_m, g
                );
            }
        }

        // y-faces: between cell B = (ii, j + ng - 1) and cell T = (ii, j + ng)
        #pragma omp for schedule(static)
        for (int j = 0; j <= ny; ++j) {
            const int jj_bot = j + ng - 1;
            for (int i = 0; i < nx; ++i) {
                const size_t kB = grid.raw(i + ng, jj_bot);
                const size_t kT = kB + sx;

                // Top edge of bottom cell B
                const double hB_p   = grid.h[kB]       + 0.5 * minmod(grid.h[kB]       - grid.h[kB - sx],       grid.h[kT]       - grid.h[kB]);
                const double etaB_p = work.eta_buf[kB] + 0.5 * minmod(work.eta_buf[kB] - work.eta_buf[kB - sx], work.eta_buf[kT] - work.eta_buf[kB]);
                const double uB_p   = work.u_buf[kB]   + 0.5 * minmod(work.u_buf[kB]   - work.u_buf[kB - sx],   work.u_buf[kT]   - work.u_buf[kB]);
                const double vB_p   = work.v_buf[kB]   + 0.5 * minmod(work.v_buf[kB]   - work.v_buf[kB - sx],   work.v_buf[kT]   - work.v_buf[kB]);
                const double bB_p   = etaB_p - hB_p;

                // Bottom edge of top cell T
                const double hT_m   = grid.h[kT]       - 0.5 * minmod(grid.h[kT]       - grid.h[kB],       grid.h[kT + sx]       - grid.h[kT]);
                const double etaT_m = work.eta_buf[kT] - 0.5 * minmod(work.eta_buf[kT] - work.eta_buf[kB], work.eta_buf[kT + sx] - work.eta_buf[kT]);
                const double uT_m   = work.u_buf[kT]   - 0.5 * minmod(work.u_buf[kT]   - work.u_buf[kB],   work.u_buf[kT + sx]   - work.u_buf[kT]);
                const double vT_m   = work.v_buf[kT]   - 0.5 * minmod(work.v_buf[kT]   - work.v_buf[kB],   work.v_buf[kT + sx]   - work.v_buf[kT]);
                const double bT_m   = etaT_m - hT_m;

                work.fy[static_cast<size_t>(j) * nx + i] = hydrostatic_face_flux(
                    hB_p, vB_p, uB_p, bB_p, hT_m, vT_m, uT_m, bT_m, g
                );
            }
        }

        // Cell assembly + well-balanced cell-centered bed source term
        #pragma omp for schedule(static)
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const Flux& fL = work.fx[static_cast<size_t>(j) * nfx + i].right;
                const Flux& fR = work.fx[static_cast<size_t>(j) * nfx + (i + 1)].left;
                const Flux& gB = work.fy[static_cast<size_t>(j) * nx + i].right;
                const Flux& gT = work.fy[static_cast<size_t>(j + 1) * nx + i].left;

                const size_t k = grid.idx(i, j);

                // Reconstructed left/right and bottom/top edges inside cell (i,j)
                const double sh_x   = 0.5 * minmod(grid.h[k]       - grid.h[k - 1],       grid.h[k + 1]       - grid.h[k]);
                const double seta_x = 0.5 * minmod(work.eta_buf[k] - work.eta_buf[k - 1], work.eta_buf[k + 1] - work.eta_buf[k]);
                const double hx_m = grid.h[k] - sh_x;
                const double hx_p = grid.h[k] + sh_x;
                const double bx_m = (work.eta_buf[k] - seta_x) - hx_m;
                const double bx_p = (work.eta_buf[k] + seta_x) - hx_p;

                const double sh_y   = 0.5 * minmod(grid.h[k]       - grid.h[k - sx],       grid.h[k + sx]       - grid.h[k]);
                const double seta_y = 0.5 * minmod(work.eta_buf[k] - work.eta_buf[k - sx], work.eta_buf[k + sx] - work.eta_buf[k]);
                const double hy_m = grid.h[k] - sh_y;
                const double hy_p = grid.h[k] + sh_y;
                const double by_m = (work.eta_buf[k] - seta_y) - hy_m;
                const double by_p = (work.eta_buf[k] + seta_y) - hy_p;

                const double s_hu = -g * 0.5 * (hx_m + hx_p) * (bx_p - bx_m) * inv_dx;
                const double s_hv = -g * 0.5 * (hy_m + hy_p) * (by_p - by_m) * inv_dy;

                const size_t out_k = static_cast<size_t>(j) * nx + i;
                work.rhs_h[out_k]  = -(fR.mass       - fL.mass)       * inv_dx
                                     -(gT.mass       - gB.mass)       * inv_dy;
                work.rhs_hu[out_k] = -(fR.normal     - fL.normal)     * inv_dx
                                     -(gT.tangential - gB.tangential) * inv_dy + s_hu;
                work.rhs_hv[out_k] = -(fR.tangential - fL.tangential) * inv_dx
                                     -(gT.normal     - gB.normal)     * inv_dy + s_hv;
            }
        }
    }
}

void step_euler(const Config& cfg, Grid& grid, double dt, SolverWorkspace& work) {
    const int nx = grid.nx;
    const int ny = grid.ny;
    const int ng = grid.ng;
    const double g = cfg.g;
    const double h_dry = cfg.h_dry;

    // Roofline-guided optimized path (Stage 8.5): precompute u, v once per step (4x fewer
    // divisions) + evaluate each face once + fuse cell update (no intermediate rhs arrays).
    if (cfg.kernel == "two_pass_opt") {
        fill_ghosts(cfg, grid);

        const double dtdx = dt / grid.dx;
        const double dtdy = dt / grid.dy;
        const bool use_hydrostatic = (cfg.bed_scheme == "hydrostatic");
        const int nfx = nx + 1;

        #pragma omp parallel
        {
            #pragma omp for schedule(static)
            for (int jj = ng - 1; jj < ng + ny + 1; ++jj) {
                for (int ii = ng - 1; ii < ng + nx + 1; ++ii) {
                    const size_t k = grid.raw(ii, jj);
                    const double hk = grid.h[k];
                    work.u_buf[k] = velocity(hk, grid.hu[k], h_dry);
                    work.v_buf[k] = velocity(hk, grid.hv[k], h_dry);
                }
            }

            #pragma omp for schedule(static)
            for (int j = 0; j < ny; ++j) {
                const int jj = j + ng;
                for (int i = 0; i <= nx; ++i) {
                    const size_t kL = grid.raw(i + ng - 1, jj);
                    const size_t kR = kL + 1;
                    work.fx[static_cast<size_t>(j) * nfx + i] = eval_face_flux(
                        use_hydrostatic,
                        grid.h[kL], work.u_buf[kL], work.v_buf[kL], grid.b[kL],
                        grid.h[kR], work.u_buf[kR], work.v_buf[kR], grid.b[kR], g
                    );
                }
            }

            #pragma omp for schedule(static)
            for (int j = 0; j <= ny; ++j) {
                const int jj_bot = j + ng - 1;
                for (int i = 0; i < nx; ++i) {
                    const size_t kB = grid.raw(i + ng, jj_bot);
                    const size_t kT = kB + grid.stride_x;
                    work.fy[static_cast<size_t>(j) * nx + i] = eval_face_flux(
                        use_hydrostatic,
                        grid.h[kB], work.v_buf[kB], work.u_buf[kB], grid.b[kB],
                        grid.h[kT], work.v_buf[kT], work.u_buf[kT], grid.b[kT], g
                    );
                }
            }

            #pragma omp for schedule(static)
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const Flux& fL = work.fx[static_cast<size_t>(j) * nfx + i].right;
                    const Flux& fR = work.fx[static_cast<size_t>(j) * nfx + (i + 1)].left;
                    const Flux& gB = work.fy[static_cast<size_t>(j) * nx + i].right;
                    const Flux& gT = work.fy[static_cast<size_t>(j + 1) * nx + i].left;

                    const size_t k = grid.idx(i, j);
                    const double h_new = grid.h[k]
                        - dtdx * (fR.mass - fL.mass)
                        - dtdy * (gT.mass - gB.mass);
                    double hu_new = grid.hu[k]
                        - dtdx * (fR.normal - fL.normal)
                        - dtdy * (gT.tangential - gB.tangential);
                    double hv_new = grid.hv[k]
                        - dtdx * (fR.tangential - fL.tangential)
                        - dtdy * (gT.normal - gB.normal);

                    if (!use_hydrostatic) {
                        const double hij = grid.h[k];
                        hu_new -= g * hij * 0.5 * dtdx * (grid.b[k + 1] - grid.b[k - 1]);
                        hv_new -= g * hij * 0.5 * dtdy * (grid.b[k + grid.stride_x] - grid.b[k - grid.stride_x]);
                    }

                    grid.h[k] = h_new;
                    if (h_new < h_dry) {
                        grid.hu[k] = 0.0;
                        grid.hv[k] = 0.0;
                    } else {
                        grid.hu[k] = hu_new;
                        grid.hv[k] = hv_new;
                    }
                }
            }
        }
        return;
    }

    compute_rhs_first_order(cfg, grid, work);

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const size_t k = grid.idx(i, j);
            const size_t rk = static_cast<size_t>(j) * nx + i;

            const double h_new  = grid.h[k]  + dt * work.rhs_h[rk];
            const double hu_new = grid.hu[k] + dt * work.rhs_hu[rk];
            const double hv_new = grid.hv[k] + dt * work.rhs_hv[rk];

            grid.h[k] = h_new;
            if (h_new < h_dry) {
                grid.hu[k] = 0.0;
                grid.hv[k] = 0.0;
            } else {
                grid.hu[k] = hu_new;
                grid.hv[k] = hv_new;
            }
        }
    }
}

void step_ssp_rk2(const Config& cfg, Grid& grid, double dt, SolverWorkspace& work) {
    const int nx = grid.nx;
    const int ny = grid.ny;
    const double h_dry = cfg.h_dry;

    // Save q^n
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const size_t k = grid.idx(i, j);
            const size_t rk = static_cast<size_t>(j) * nx + i;
            work.h1[rk]  = grid.h[k];
            work.hu1[rk] = grid.hu[k];
            work.hv1[rk] = grid.hv[k];
        }
    }

    // Stage 1: q* = q^n + dt * L(q^n)
    compute_rhs_muscl(cfg, grid, work);
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const size_t k = grid.idx(i, j);
            const size_t rk = static_cast<size_t>(j) * nx + i;
            const double h_star  = work.h1[rk]  + dt * work.rhs_h[rk];
            const double hu_star = work.hu1[rk] + dt * work.rhs_hu[rk];
            const double hv_star = work.hv1[rk] + dt * work.rhs_hv[rk];

            grid.h[k] = h_star;
            if (h_star < h_dry) {
                grid.hu[k] = 0.0;
                grid.hv[k] = 0.0;
            } else {
                grid.hu[k] = hu_star;
                grid.hv[k] = hv_star;
            }
        }
    }

    // Stage 2: q^{n+1} = 0.5 * q^n + 0.5 * (q* + dt * L(q*))
    compute_rhs_muscl(cfg, grid, work);
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const size_t k = grid.idx(i, j);
            const size_t rk = static_cast<size_t>(j) * nx + i;
            const double h_new  = 0.5 * work.h1[rk]  + 0.5 * (grid.h[k]  + dt * work.rhs_h[rk]);
            const double hu_new = 0.5 * work.hu1[rk] + 0.5 * (grid.hu[k] + dt * work.rhs_hu[rk]);
            const double hv_new = 0.5 * work.hv1[rk] + 0.5 * (grid.hv[k] + dt * work.rhs_hv[rk]);

            grid.h[k] = h_new;
            if (h_new < h_dry) {
                grid.hu[k] = 0.0;
                grid.hv[k] = 0.0;
            } else {
                grid.hu[k] = hu_new;
                grid.hv[k] = hv_new;
            }
        }
    }
}

RunStats run_simulation(const Config& cfg, Grid& grid) {
    if (cfg.scheme != "euler" && cfg.scheme != "muscl_rk2") {
        throw std::invalid_argument("Unknown scheme: '" + cfg.scheme + "' (expected 'euler' or 'muscl_rk2')");
    }

    RunStats stats;
    stats.initial_mass = total_mass(grid);

    int snap_idx = 0;
    if (cfg.write_output) {
        write_snapshot(cfg, snap_idx++, 0, 0.0, grid.h, grid.hu, grid.hv, grid.b, grid.ng);
    }

    SolverWorkspace work;
    work.resize(grid);

    double t = 0.0;
    int step = 0;
    const bool use_interval = (cfg.write_output && cfg.output_interval > 0.0);
    double t_next_out = use_interval ? cfg.output_interval : std::numeric_limits<double>::infinity();

    const bool fixed_step_mode = (cfg.max_steps > 0);
    const double eps_t = 1e-12 * std::fmax(1.0, cfg.t_end);
    const bool use_rk2 = (cfg.scheme == "muscl_rk2");

    while (true) {
        if (fixed_step_mode && step >= cfg.max_steps) {
            break;
        }
        if (!fixed_step_mode && t >= cfg.t_end - eps_t) {
            break;
        }

        const double t0_wall = get_wall_time_s();
        const double t0_cpu  = get_process_cpu_time_s();

        double dt = stable_dt(cfg, grid);
        if (!fixed_step_mode) {
            if (t + dt > cfg.t_end) {
                dt = cfg.t_end - t;
            }
            if (use_interval && t + dt > t_next_out) {
                dt = t_next_out - t;
            }
        }

        if (use_rk2) {
            step_ssp_rk2(cfg, grid, dt, work);
        } else {
            step_euler(cfg, grid, dt, work);
        }

        const double t1_wall = get_wall_time_s();
        const double t1_cpu  = get_process_cpu_time_s();
        stats.wall_time_s += (t1_wall - t0_wall);
        stats.cpu_time_s  += (t1_cpu  - t0_cpu);

        ++step;
        t += dt;

        std::string err_msg;
        if (!check_state(grid, step, dt, err_msg)) {
            stats.unstable = true;
            stats.error_message = err_msg;
            if (cfg.write_output) {
                write_snapshot(cfg, snap_idx++, step, t, grid.h, grid.hu, grid.hv, grid.b, grid.ng);
            }
            break;
        }

        if (cfg.write_output && stats.initial_mass > 0.0 && cfg.bc == "wall") {
            const double m = total_mass(grid);
            const double rel_err = std::fabs(m - stats.initial_mass) / stats.initial_mass;
            stats.max_rel_mass_err = std::max(stats.max_rel_mass_err, rel_err);
        }

        if (use_interval && t >= t_next_out - eps_t) {
            write_snapshot(cfg, snap_idx++, step, t, grid.h, grid.hu, grid.hv, grid.b, grid.ng);
            t_next_out += cfg.output_interval;
        }
    }

    if (cfg.write_output && !stats.unstable) {
        const bool already_wrote =
            (use_interval && std::fabs(t - (t_next_out - cfg.output_interval)) <= 10.0 * eps_t);
        if (!already_wrote && step > 0) {
            write_snapshot(cfg, snap_idx++, step, t, grid.h, grid.hu, grid.hv, grid.b, grid.ng);
        }
    }

    stats.steps = step;
    stats.final_time = t;
    stats.final_mass = total_mass(grid);
    if (stats.initial_mass > 0.0 && cfg.bc == "wall") {
        const double rel_err = std::fabs(stats.final_mass - stats.initial_mass) / stats.initial_mass;
        stats.max_rel_mass_err = std::max(stats.max_rel_mass_err, rel_err);
    }
    stats.min_h = min_depth(grid);
    stats.snapshots_written = snap_idx;

    double max_hu = 0.0;
    double max_hv = 0.0;
    for (int j = 0; j < grid.ny; ++j) {
        for (int i = 0; i < grid.nx; ++i) {
            const size_t k = grid.idx(i, j);
            max_hu = std::max(max_hu, std::fabs(grid.hu[k]));
            max_hv = std::max(max_hv, std::fabs(grid.hv[k]));
        }
    }
    stats.max_abs_hu = max_hu;
    stats.max_abs_hv = max_hv;

    return stats;
}
