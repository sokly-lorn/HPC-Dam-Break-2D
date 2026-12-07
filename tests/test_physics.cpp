#include "physics.hpp"

#include <cmath>
#include <iostream>
#include <string>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__               \
                      << ": " << #cond << "\n";                                          \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

int main(int argc, char* argv[]) {
    const std::string test_name = (argc > 1) ? argv[1] : "all";
    const double g = 9.81;
    const double h_dry = 1e-6;

    if (test_name == "all" || test_name == "flux_consistency") {
        const double h = 1.35, un = 0.72, ut = -0.41, b = 0.25;
        const Flux F = rusanov_flux(h, un, ut, h, un, ut, g);
        CHECK(std::fabs(F.mass - (h * un)) < 1e-14);
        CHECK(std::fabs(F.normal - (h * un * un + 0.5 * g * h * h)) < 1e-14);
        CHECK(std::fabs(F.tangential - (h * un * ut)) < 1e-14);

        const HydrostaticFlux HF = hydrostatic_face_flux(h, un, ut, b, h, un, ut, b, g);
        CHECK(std::fabs(HF.left.mass - F.mass) < 1e-14);
        CHECK(std::fabs(HF.right.mass - F.mass) < 1e-14);
        CHECK(std::fabs(HF.left.normal - F.normal) < 1e-14);
        CHECK(std::fabs(HF.right.normal - F.normal) < 1e-14);
    }

    if (test_name == "all" || test_name == "flux_symmetry") {
        const double hL = 1.1, unL = 0.6, utL = 0.3;
        const double hR = 0.4, unR = -0.2, utR = -0.5;
        const Flux F1 = rusanov_flux(hL, unL, utL, hR, unR, utR, g);
        const Flux F2 = rusanov_flux(hR, -unR, utR, hL, -unL, utL, g);
        CHECK(std::fabs(F1.mass + F2.mass) < 1e-14);
        CHECK(std::fabs(F1.normal - F2.normal) < 1e-14);
        CHECK(std::fabs(F1.tangential + F2.tangential) < 1e-14);
    }

    if (test_name == "all" || test_name == "wall_zero_flux") {
        const double h = 0.85, un = 1.23, ut = -0.44, b = 0.12;
        const Flux F = rusanov_flux(h, un, ut, h, -un, ut, g);
        CHECK(F.mass == 0.0);
        const HydrostaticFlux HF = hydrostatic_face_flux(h, un, ut, b, h, -un, ut, b, g);
        CHECK(HF.left.mass == 0.0);
        CHECK(HF.right.mass == 0.0);
    }

    if (test_name == "all" || test_name == "dry_states") {
        CHECK(velocity(0.0, 5.0, h_dry) == 0.0);
        CHECK(velocity(0.5 * h_dry, 5.0, h_dry) == 0.0);
        CHECK(velocity(-1e-16, 1.0, h_dry) == 0.0);
        CHECK(wave_speed(-1e-17, g) == 0.0);

        const Flux f_dd = rusanov_flux(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, g);
        CHECK(std::isfinite(f_dd.mass) && f_dd.mass == 0.0);
        CHECK(std::isfinite(f_dd.normal) && f_dd.normal == 0.0);
        CHECK(std::isfinite(f_dd.tangential) && f_dd.tangential == 0.0);

        const Flux f_wd = rusanov_flux(1.0, 0.5, -0.2, 0.0, 0.0, 0.0, g);
        CHECK(std::isfinite(f_wd.mass) && std::isfinite(f_wd.normal) && std::isfinite(f_wd.tangential));

        const HydrostaticFlux hf_wd = hydrostatic_face_flux(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.2, g);
        CHECK(std::isfinite(hf_wd.left.mass) && std::isfinite(hf_wd.right.normal));
    }

    std::cout << "test_physics (" << test_name << "): PASS\n";
    return 0;
}
