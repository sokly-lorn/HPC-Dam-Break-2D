#include "config.hpp"
#include "physics.hpp"
#include "solver.hpp"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__               \
                      << ": " << #cond << "\n";                                          \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

namespace {

// Bisection solver for exact Stoker middle depth h_m (used for 64x64 regression test).
double stoker_exact_h(double x, double t, double x_dam, double hL, double hR, double g) {
    const double cL = std::sqrt(g * hL);
    auto residual = [&](double hm) {
        const double u_rar = 2.0 * (cL - std::sqrt(g * hm));
        const double u_shk = (hm - hR) * std::sqrt(0.5 * g * (hm + hR) / (hm * hR));
        return u_rar - u_shk;
    };
    double lo = hR * (1.0 + 1e-12);
    double hi = hL * (1.0 - 1e-12);
    for (int it = 0; it < 100; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (residual(mid) > 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const double hm = 0.5 * (lo + hi);
    const double um = 2.0 * (cL - std::sqrt(g * hm));
    const double S  = (hm * um) / (hm - hR);
    const double xi = (x - x_dam) / t;

    if (xi < -cL) {
        return hL;
    }
    if (xi < um - std::sqrt(g * hm)) {
        const double v = 2.0 * cL - xi;
        return (v * v) / (9.0 * g);
    }
    if (xi < S) {
        return hm;
    }
    return hR;
}

} // namespace

int main(int argc, char* argv[]) {
    const std::string test_name = (argc > 1) ? argv[1] : "all";

    if (test_name == "all" || test_name == "cfl") {
        Config cfg;
        cfg.nx = 20;
        cfg.ny = 20;
        cfg.lx = 2.0;
        cfg.ly = 2.0;
        cfg.cfl = 0.45;
        cfg.init_case = "lake_at_rest";
        cfg.eta_0 = 1.0;
        cfg.bed_profile = "flat";

        Grid grid(cfg.nx, cfg.ny, cfg.lx, cfg.ly, 2);
        initialize_grid(cfg, grid);

        const double dt = stable_dt(cfg, grid);
        const double expected = cfg.cfl * grid.dx / std::sqrt(cfg.g * 1.0);
        CHECK(std::fabs(dt - expected) < 1e-15);
    }

    if (test_name == "all" || test_name == "mass_conservation") {
        Config cfg;
        cfg.nx = 64;
        cfg.ny = 32;
        cfg.lx = 10.0;
        cfg.ly = 4.0;
        cfg.bc = "wall";
        cfg.bed_profile = "bump";
        cfg.bump_amp = 0.25;
        cfg.t_end = 0.6;
        cfg.write_output = 0;

        Grid grid(cfg.nx, cfg.ny, cfg.lx, cfg.ly, 2);
        initialize_grid(cfg, grid);
        const RunStats stats = run_simulation(cfg, grid);
        CHECK(!stats.unstable);
        CHECK(stats.max_rel_mass_err < 1e-12);
    }

    if (test_name == "all" || test_name == "well_balance") {
        for (const std::string& scheme : {"euler", "muscl_rk2"}) {
            Config cfg;
            cfg.nx = 64;
            cfg.ny = 32;
            cfg.lx = 10.0;
            cfg.ly = 4.0;
            cfg.init_case = "lake_at_rest";
            cfg.eta_0 = 0.5;
            cfg.bed_profile = "bump";
            cfg.bump_amp = 0.6; // pierces the water surface!
            cfg.bump_xc = 5.0;
            cfg.bump_yc = 2.0;
            cfg.bump_sigma = 0.8;
            cfg.bc = "wall";
            cfg.scheme = scheme;
            cfg.cfl = 0.40;
            cfg.t_end = 2.0;
            cfg.write_output = 0;

            Grid grid(cfg.nx, cfg.ny, cfg.lx, cfg.ly, 2);
            initialize_grid(cfg, grid);
            const RunStats stats = run_simulation(cfg, grid);
            CHECK(!stats.unstable);
            CHECK(stats.max_abs_hu <= 1e-14);
            CHECK(stats.max_abs_hv <= 1e-14);
            CHECK(stats.max_rel_mass_err <= 1e-14);
        }
    }

    if (test_name == "all" || test_name == "openmp_equivalence") {
        Config cfg;
        cfg.nx = 64;
        cfg.ny = 32;
        cfg.lx = 10.0;
        cfg.ly = 4.0;
        cfg.bed_profile = "bump";
        cfg.bump_amp = 0.25;
        cfg.bc = "wall";
        cfg.t_end = 0.3;
        cfg.write_output = 0;

        auto run_with = [&](int n_threads, const std::string& kernel, bool& ok) {
#ifdef _OPENMP
            omp_set_num_threads(n_threads);
#else
            (void)n_threads;
#endif
            Config c = cfg;
            c.kernel = kernel;
            Grid g(c.nx, c.ny, c.lx, c.ly, 2);
            initialize_grid(c, g);
            const RunStats s = run_simulation(c, g);
            ok = !s.unstable;
            return g;
        };

        bool ok = false;
        const Grid ref = run_with(1, "two_pass", ok);
        CHECK(ok);
        for (const std::string& kernel : {"two_pass", "two_pass_opt", "gather", "gather_precomp"}) {
            for (int t : {1, 2, 4}) {
                const Grid cur = run_with(t, kernel, ok);
                CHECK(ok);
                if (kernel == "two_pass_opt") {
                    // Fused update multiplies dt/dx directly instead of (1/dx)*dt: agrees to ~1e-15
                    for (size_t k = 0; k < ref.h.size(); ++k) {
                        CHECK(std::fabs(cur.h[k] - ref.h[k]) < 1e-14);
                        CHECK(std::fabs(cur.hu[k] - ref.hu[k]) < 1e-14);
                        CHECK(std::fabs(cur.hv[k] - ref.hv[k]) < 1e-14);
                    }
                } else {
                    CHECK(cur.h == ref.h);
                    CHECK(cur.hu == ref.hu);
                    CHECK(cur.hv == ref.hv);
                }
            }
        }
        // Also verify two_pass_opt is bitwise identical across thread counts (1 vs 2 vs 4)
        const Grid opt_ref = run_with(1, "two_pass_opt", ok);
        CHECK(ok);
        for (int t : {2, 4}) {
            const Grid opt_t = run_with(t, "two_pass_opt", ok);
            CHECK(ok);
            CHECK(opt_t.h == opt_ref.h);
            CHECK(opt_t.hu == opt_ref.hu);
            CHECK(opt_t.hv == opt_ref.hv);
        }
    }

    if (test_name == "all" || test_name == "stoker_regression_64x64") {
        Config cfg;
        cfg.nx = 64;
        cfg.ny = 64;
        cfg.lx = 10.0;
        cfg.ly = 4.0;
        cfg.x_dam = 5.0;
        cfg.h_left = 1.0;
        cfg.h_right = 0.1;
        cfg.bc = "wall";
        cfg.bed_profile = "flat";
        cfg.cfl = 0.45;
        cfg.t_end = 0.5;
        cfg.write_output = 0;

        Grid grid(cfg.nx, cfg.ny, cfg.lx, cfg.ly, 2);
        initialize_grid(cfg, grid);
        const RunStats stats = run_simulation(cfg, grid);
        CHECK(!stats.unstable);
        CHECK(stats.max_abs_hv == 0.0);

        double l1_x = 0.0;
        for (int i = 0; i < cfg.nx; ++i) {
            const double x = (i + 0.5) * grid.dx;
            const double h_ex = stoker_exact_h(x, stats.final_time, cfg.x_dam, cfg.h_left, cfg.h_right, cfg.g);
            l1_x += std::fabs(grid.h[grid.idx(i, 0)] - h_ex) * grid.dx;
        }
        std::cout << "  64x64 Stoker L1(x) = " << l1_x << "\n";
        CHECK(l1_x < 0.25);
        CHECK(stats.max_rel_mass_err < 1e-13);
    }

    if (test_name == "all" || test_name == "cfl_instability") {
        Config cfg;
        cfg.init_case = "radial_column";
        cfg.nx = 40;
        cfg.ny = 40;
        cfg.lx = 4.0;
        cfg.ly = 4.0;
        cfg.col_radius = 0.8;
        cfg.h_left = 1.0;
        cfg.h_right = 0.1;
        cfg.bc = "wall";
        cfg.bed_profile = "flat";
        cfg.cfl = 1.5; // well above 2-D stability limit (~0.5)
        cfg.t_end = 1.0;
        cfg.write_output = 0;

        Grid grid(cfg.nx, cfg.ny, cfg.lx, cfg.ly, 2);
        initialize_grid(cfg, grid);
        const RunStats stats = run_simulation(cfg, grid);
        CHECK(stats.unstable);
        std::cout << "  Detected expected instability: " << stats.error_message << "\n";
    }

    std::cout << "test_integration (" << test_name << "): PASS\n";
    return 0;
}
