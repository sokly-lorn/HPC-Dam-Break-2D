#include "physics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

Grid::Grid(int nx_in, int ny_in, double lx, double ly, int ng_in)
    : nx(nx_in),
      ny(ny_in),
      ng(ng_in),
      stride_x(nx_in + 2 * ng_in),
      stride_y(ny_in + 2 * ng_in),
      dx(lx / nx_in),
      dy(ly / ny_in),
      h(static_cast<size_t>(stride_x) * stride_y, 0.0),
      hu(static_cast<size_t>(stride_x) * stride_y, 0.0),
      hv(static_cast<size_t>(stride_x) * stride_y, 0.0),
      b(static_cast<size_t>(stride_x) * stride_y, 0.0) {}

double bed_elevation(const Config& cfg, double x, double y) {
    if (cfg.bed_profile == "flat") {
        return 0.0;
    }
    if (cfg.bed_profile == "bump") {
        const double rx = x - cfg.bump_xc;
        const double ry = y - cfg.bump_yc;
        const double r2 = rx * rx + ry * ry;
        return cfg.bump_amp * std::exp(-r2 / (2.0 * cfg.bump_sigma * cfg.bump_sigma));
    }
    if (cfg.bed_profile == "obstacle") {
        // C^1 smooth compactly-supported cosine-squared island:
        // b(r) = B0 * cos^2(pi * r / (2 R)) for r < R, 0 otherwise.
        // Derivative db/dr = -B0 * (pi/(2R)) * sin(pi*r/R) vanishes at r = 0 and r = R.
        const double rx = x - cfg.bump_xc;
        const double ry = y - cfg.bump_yc;
        const double r = std::sqrt(rx * rx + ry * ry);
        const double R = cfg.bump_sigma;
        if (r >= R) {
            return 0.0;
        }
        constexpr double pi = 3.14159265358979323846;
        const double c = std::cos(0.5 * pi * r / R);
        return cfg.bump_amp * c * c;
    }
    throw std::invalid_argument("Unknown bed_profile: '" + cfg.bed_profile + "'");
}

void initialize_grid(const Config& cfg, Grid& grid) {
    const double cx = 0.5 * cfg.lx;
    const double cy = 0.5 * cfg.ly;

    for (int j = 0; j < grid.ny; ++j) {
        const double y = (j + 0.5) * grid.dy;
        for (int i = 0; i < grid.nx; ++i) {
            const double x = (i + 0.5) * grid.dx;
            const size_t k = grid.idx(i, j);

            const double bij = bed_elevation(cfg, x, y);
            grid.b[k] = bij;

            double eta = 0.0;
            if (cfg.init_case == "dam_break") {
                // Defined via surface elevation eta so non-flat beds initialize cleanly.
                // On a flat bed (b = 0), this is identical to h = h_left / h_right.
                eta = (x < cfg.x_dam) ? cfg.h_left : cfg.h_right;
            } else if (cfg.init_case == "radial_column") {
                const double rx = x - cx;
                const double ry = y - cy;
                const double r2 = rx * rx + ry * ry;
                eta = (r2 < cfg.col_radius * cfg.col_radius) ? cfg.h_left : cfg.h_right;
            } else if (cfg.init_case == "lake_at_rest") {
                eta = cfg.eta_0;
            } else if (cfg.init_case == "gaussian_hump") {
                const double rx = x - cx;
                const double ry = y - cy;
                const double r2 = rx * rx + ry * ry;
                eta = 1.0 + cfg.hump_amp * std::exp(-r2 / (2.0 * cfg.hump_sigma * cfg.hump_sigma));
            } else {
                throw std::invalid_argument("Unknown init_case: '" + cfg.init_case + "'");
            }

            grid.h[k] = std::fmax(0.0, eta - bij);
            grid.hu[k] = 0.0;
            grid.hv[k] = 0.0;
        }
    }

    fill_ghosts(cfg, grid);
}

void fill_ghosts(const Config& cfg, Grid& grid) {
    const int nx = grid.nx;
    const int ny = grid.ny;
    const int ng = grid.ng;

    const bool is_wall = (cfg.bc == "wall");
    if (!is_wall && cfg.bc != "outflow") {
        throw std::invalid_argument("Unknown bc: '" + cfg.bc + "' (expected 'wall' or 'outflow')");
    }

    // 1. Left and right boundaries (fill for all interior rows j = ng .. ng + ny - 1)
    for (int jj = ng; jj < ng + ny; ++jj) {
        for (int g = 0; g < ng; ++g) {
            // Left boundary: mirror cell is (ng + g) for wall, or edge cell (ng) for outflow
            const int src_left = is_wall ? (ng + g) : ng;
            const size_t dstL = grid.raw(ng - 1 - g, jj);
            const size_t srcL = grid.raw(src_left, jj);
            grid.h[dstL]  = grid.h[srcL];
            grid.b[dstL]  = grid.b[srcL];
            grid.hu[dstL] = is_wall ? -grid.hu[srcL] : grid.hu[srcL];
            grid.hv[dstL] = grid.hv[srcL];

            // Right boundary
            const int src_right = is_wall ? (ng + nx - 1 - g) : (ng + nx - 1);
            const size_t dstR = grid.raw(ng + nx + g, jj);
            const size_t srcR = grid.raw(src_right, jj);
            grid.h[dstR]  = grid.h[srcR];
            grid.b[dstR]  = grid.b[srcR];
            grid.hu[dstR] = is_wall ? -grid.hu[srcR] : grid.hu[srcR];
            grid.hv[dstR] = grid.hv[srcR];
        }
    }

    // 2. Bottom and top boundaries (fill across full row width including x-ghosts)
    for (int g = 0; g < ng; ++g) {
        const int src_bot = is_wall ? (ng + g) : ng;
        const int dst_bot = ng - 1 - g;
        const int src_top = is_wall ? (ng + ny - 1 - g) : (ng + ny - 1);
        const int dst_top = ng + ny + g;

        for (int ii = 0; ii < grid.stride_x; ++ii) {
            const size_t dstB = grid.raw(ii, dst_bot);
            const size_t srcB = grid.raw(ii, src_bot);
            grid.h[dstB]  = grid.h[srcB];
            grid.b[dstB]  = grid.b[srcB];
            grid.hu[dstB] = grid.hu[srcB];
            grid.hv[dstB] = is_wall ? -grid.hv[srcB] : grid.hv[srcB];

            const size_t dstT = grid.raw(ii, dst_top);
            const size_t srcT = grid.raw(ii, src_top);
            grid.h[dstT]  = grid.h[srcT];
            grid.b[dstT]  = grid.b[srcT];
            grid.hu[dstT] = grid.hu[srcT];
            grid.hv[dstT] = is_wall ? -grid.hv[srcT] : grid.hv[srcT];
        }
    }
}

double total_mass(const Grid& grid) {
    double sum_h = 0.0;
    for (int j = 0; j < grid.ny; ++j) {
        for (int i = 0; i < grid.nx; ++i) {
            sum_h += grid.h[grid.idx(i, j)];
        }
    }
    return sum_h * grid.dx * grid.dy;
}

double min_depth(const Grid& grid) {
    double h_min = std::numeric_limits<double>::infinity();
    for (int j = 0; j < grid.ny; ++j) {
        for (int i = 0; i < grid.nx; ++i) {
            h_min = std::min(h_min, grid.h[grid.idx(i, j)]);
        }
    }
    return h_min;
}

bool check_state(const Grid& grid, int step, double dt, std::string& err_msg) {
    if (!std::isfinite(dt) || dt <= 0.0) {
        std::ostringstream oss;
        oss << "Unstable at step " << step << ": non-finite or non-positive dt=" << dt;
        err_msg = oss.str();
        return false;
    }
    double h_min = std::numeric_limits<double>::infinity();
    int bad_i = -1;
    int bad_j = -1;
    for (int j = 0; j < grid.ny; ++j) {
        for (int i = 0; i < grid.nx; ++i) {
            const size_t k = grid.idx(i, j);
            const double hij = grid.h[k];
            if (!std::isfinite(hij) || !std::isfinite(grid.hu[k]) || !std::isfinite(grid.hv[k])) {
                std::ostringstream oss;
                oss << "Unstable at step " << step << ": NaN/Inf at cell (" << i << ", " << j << ")";
                err_msg = oss.str();
                return false;
            }
            if (hij < h_min) {
                h_min = hij;
                bad_i = i;
                bad_j = j;
            }
        }
    }
    if (h_min < -1e-8) {
        std::ostringstream oss;
        oss << "Unstable at step " << step << ": min(h)=" << h_min
            << " at cell (" << bad_i << ", " << bad_j << ")";
        err_msg = oss.str();
        return false;
    }
    return true;
}
