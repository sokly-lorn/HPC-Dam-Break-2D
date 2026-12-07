#include "config.hpp"
#include "physics.hpp"
#include "solver.hpp"

#include <iomanip>
#include <iostream>

#ifdef _OPENMP
#include <omp.h>
#endif

int main(int argc, char* argv[]) {
    try {
        const Config cfg = parse_args(argc, argv);
        Grid grid(cfg.nx, cfg.ny, cfg.lx, cfg.ly, /*ng=*/2);
        initialize_grid(cfg, grid);

        const RunStats stats = run_simulation(cfg, grid);

        const int n_threads =
#ifdef _OPENMP
            omp_get_max_threads();
#else
            1;
#endif

        if (cfg.verbose == 1) {
            const double total_cells = static_cast<double>(cfg.nx) * cfg.ny;
            const double t_cells = (stats.wall_time_s > 0.0)
                ? (total_cells * stats.steps / stats.wall_time_s)
                : 0.0;

            std::cout << std::setprecision(6)
                      << "dam_break run summary\n"
                      << "  grid       : " << cfg.nx << " x " << cfg.ny
                      << " (dx=" << grid.dx << " m, dy=" << grid.dy << " m)\n"
                      << "  case / bed : " << cfg.init_case << " / " << cfg.bed_profile
                      << " (" << cfg.bed_scheme << ")\n"
                      << "  bc / scheme: " << cfg.bc << " / " << cfg.scheme
                      << " (kernel=" << cfg.kernel << ", cfl=" << cfg.cfl << ")\n"
                      << "  threads    : " << n_threads << "\n"
                      << "  steps / t  : " << stats.steps << " / " << stats.final_time << " s\n"
                      << "  wall / cpu : " << stats.wall_time_s << " s / " << stats.cpu_time_s << " s\n"
                      << "  throughput : " << (t_cells * 1e-6) << " Mcells/s\n"
                      << std::setprecision(15)
                      << "  mass (0/T) : " << stats.initial_mass << " / " << stats.final_mass
                      << " (max_rel_err=" << std::scientific << stats.max_rel_mass_err << ")\n"
                      << "  min_h      : " << stats.min_h
                      << ", max|hu|=" << stats.max_abs_hu
                      << ", max|hv|=" << stats.max_abs_hv << "\n";
        } else if (cfg.verbose == 2) {
            std::cout << std::setprecision(15)
                      << "{"
                      << "\"nx\":" << cfg.nx
                      << ",\"ny\":" << cfg.ny
                      << ",\"steps\":" << stats.steps
                      << ",\"threads\":" << n_threads
                      << ",\"scheme\":\"" << cfg.scheme << "\""
                      << ",\"kernel\":\"" << cfg.kernel << "\""
                      << ",\"final_time\":" << stats.final_time
                      << ",\"wall_time_s\":" << stats.wall_time_s
                      << ",\"cpu_time_s\":" << stats.cpu_time_s
                      << ",\"max_rel_mass_err\":" << stats.max_rel_mass_err
                      << ",\"min_h\":" << stats.min_h
                      << ",\"unstable\":" << (stats.unstable ? "true" : "false")
                      << "}\n";
        }

        if (stats.unstable) {
            std::cerr << "ERROR: " << stats.error_message << "\n";
            return 2;
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
