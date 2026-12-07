#pragma once

#include <string>

// Runtime simulation parameters loaded from a key=value config file
// and optionally overridden via command-line key=value arguments.
struct Config {
    // Grid and physical domain
    int nx = 100;
    int ny = 40;
    double lx = 10.0;        // domain length in x [m]
    double ly = 4.0;         // domain length in y [m]

    // Initial condition selection and parameters
    std::string init_case = "dam_break"; // "dam_break", "radial_column", "lake_at_rest", "gaussian_hump"
    double x_dam = 5.0;      // dam position [m]
    double h_left = 1.0;     // upstream depth / surface elevation [m]
    double h_right = 0.1;    // downstream depth / surface elevation [m]
    double eta_0 = 0.5;      // constant surface elevation for lake_at_rest [m]
    double col_radius = 1.0; // radius for radial_column [m]
    double hump_amp = 0.1;   // amplitude for smooth gaussian_hump [m]
    double hump_sigma = 0.5; // width for smooth gaussian_hump [m]

    // Bed topography selection and parameters
    std::string bed_profile = "flat"; // "flat", "bump", "obstacle"
    double bump_amp = 0.2;   // B_0 [m]
    double bump_xc = 6.0;    // center x_c [m]
    double bump_yc = 2.0;    // center y_c [m]
    double bump_sigma = 0.6; // Gaussian width sigma [m] (or obstacle radius R)

    // Physics and numerical controls
    double g = 9.81;         // gravitational acceleration [m/s^2]
    double h_dry = 1e-6;     // dry-cell depth threshold [m]
    double cfl = 0.45;       // CFL number (0 < cfl <= 0.45 for stable 2-D)
    double t_end = 0.5;      // final simulation time [s]
    double output_interval = 0.1; // snapshot interval [s] (0 = initial & final only)
    int max_steps = 0;       // 0 = unlimited (run until t_end)

    // Runtime-selectable schemes and BCs
    std::string bc = "wall";               // "wall" or "outflow"
    std::string scheme = "euler";          // "euler" (1st-order) or "muscl_rk2" (2nd-order)
    std::string bed_scheme = "hydrostatic";// "hydrostatic" (Audusse) or "centered" (naive)
    std::string kernel = "two_pass";       // "two_pass", "gather", "gather_precomp"

    // Output controls
    std::string output_dir = "output/run";
    int write_output = 1;    // 0 disables snapshot I/O (used in benchmarks)
    int verbose = 1;         // 0 suppresses per-run banner
};

// Apply a single key=value pair to cfg. Throws std::invalid_argument on unknown key.
void apply_kv(Config& cfg, const std::string& key, const std::string& value);

// Parse a key=value config file (lines starting with '#' are comments).
void load_config_file(Config& cfg, const std::string& filepath);

// Parse CLI arguments: optional config file (--config <path> or bare arg without '=')
// followed by any number of key=value overrides.
Config parse_args(int argc, char* argv[]);
