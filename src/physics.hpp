#pragma once

#include "config.hpp"

#include <cmath>
#include <vector>

// Parallel-free physics kernels, grid container, and boundary condition helpers.

// Dry-cell protected velocity helper used everywhere u or v is needed.
inline double velocity(double h, double mom, double h_dry) {
    return (h > h_dry) ? (mom / h) : 0.0;
}

// Shallow-water gravity wave speed c = sqrt(g * max(h, 0)) safe against -1e-17 round-off.
inline double wave_speed(double h, double g) {
    return std::sqrt(g * std::fmax(h, 0.0));
}

// Minmod slope limiter for MUSCL reconstruction (returns 0 at extrema).
inline double minmod(double a, double b) {
    if (a * b <= 0.0) {
        return 0.0;
    }
    return (std::fabs(a) < std::fabs(b)) ? a : b;
}

// Numerical flux across a face in local (normal, tangential) coordinates.
struct Flux {
    double mass;
    double normal;
    double tangential;
};

// Local Lax-Friedrichs (Rusanov) numerical flux in face-normal coordinates.
inline Flux rusanov_flux(
    double hL, double unL, double utL,
    double hR, double unR, double utR,
    double g
) {
    const double cL = wave_speed(hL, g);
    const double cR = wave_speed(hR, g);
    const double a = std::fmax(std::fabs(unL) + cL, std::fabs(unR) + cR);

    const double fL_mass = hL * unL;
    const double fL_norm = hL * unL * unL + 0.5 * g * hL * hL;
    const double fL_tang = hL * unL * utL;

    const double fR_mass = hR * unR;
    const double fR_norm = hR * unR * unR + 0.5 * g * hR * hR;
    const double fR_tang = hR * unR * utR;

    Flux F;
    F.mass       = 0.5 * (fL_mass + fR_mass) - 0.5 * a * (hR - hL);
    F.normal     = 0.5 * (fL_norm + fR_norm) - 0.5 * a * (hR * unR - hL * unL);
    F.tangential = 0.5 * (fL_tang + fR_tang) - 0.5 * a * (hR * utR - hL * utL);
    return F;
}

// Left- and right-cell face fluxes from Audusse et al. (2004) hydrostatic reconstruction.
// Mass flux is identical on both sides (exact mass conservation); normal momentum
// includes the well-balanced hydrostatic bed-step correction.
struct HydrostaticFlux {
    Flux left;
    Flux right;
};

inline HydrostaticFlux hydrostatic_face_flux(
    double hL, double unL, double utL, double bL,
    double hR, double unR, double utR, double bR,
    double g
) {
    const double b_star  = std::fmax(bL, bR);
    const double hL_star = std::fmax(0.0, hL + bL - b_star);
    const double hR_star = std::fmax(0.0, hR + bR - b_star);

    const Flux F = rusanov_flux(hL_star, unL, utL, hR_star, unR, utR, g);

    HydrostaticFlux out;
    out.left = F;
    out.left.normal += 0.5 * g * (hL * hL - hL_star * hL_star);

    out.right = F;
    out.right.normal += 0.5 * g * (hR * hR - hR_star * hR_star);
    return out;
}

// Structure-of-Arrays (SoA) 2-D Cartesian grid with ng ghost cells on every side.
// Memory layout is row-major with x (i) as the unit-stride inner index:
//   raw(ii, jj) = jj * stride_x + ii
//   idx(i, j)   = (j + ng) * stride_x + (i + ng)  for interior i in [0,nx), j in [0,ny).
struct Grid {
    int nx = 0;
    int ny = 0;
    int ng = 2;
    int stride_x = 0;
    int stride_y = 0;
    double dx = 0.0;
    double dy = 0.0;

    std::vector<double> h;
    std::vector<double> hu;
    std::vector<double> hv;
    std::vector<double> b;

    Grid() = default;
    Grid(int nx_in, int ny_in, double lx, double ly, int ng_in = 2);

    inline size_t raw(int ii, int jj) const {
        return static_cast<size_t>(jj) * static_cast<size_t>(stride_x) + static_cast<size_t>(ii);
    }

    inline size_t idx(int i, int j) const {
        return raw(i + ng, j + ng);
    }
};

// Bed elevation b(x, y) for flat, Gaussian bump, or C^1 cosine-squared obstacle.
double bed_elevation(const Config& cfg, double x, double y);

// Initialize h, hu, hv, b on the grid according to cfg.init_case and cfg.bed_profile.
void initialize_grid(const Config& cfg, Grid& grid);

// Fill all ng ghost layers on all four sides (wall = mirror + flipped normal momentum;
// outflow = zero-gradient extrapolation).
void fill_ghosts(const Config& cfg, Grid& grid);

// Compute total water volume (mass / rho) over all interior cells: sum(h) * dx * dy.
double total_mass(const Grid& grid);

// Compute minimum water depth over all interior cells.
double min_depth(const Grid& grid);

// Verify all interior cells are finite and min(h) >= -1e-8 (and dt is finite positive).
// Returns true if valid; sets err_msg and returns false if unstable.
bool check_state(const Grid& grid, int step, double dt, std::string& err_msg);
