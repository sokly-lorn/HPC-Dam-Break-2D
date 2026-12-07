#include "config.hpp"
#include "io.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

// Always-active check macro (unlike assert, this is never stripped in Release builds).
#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__               \
                      << ": " << #cond << "\n";                                          \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

int main() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "dam_break_test_stage0";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    // 1. Test config file parsing + CLI key=value override
    const std::filesystem::path cfg_path = tmp_dir / "test.cfg";
    {
        std::ofstream out(cfg_path);
        out << "# comment line\n"
            << "nx = 16\n"
            << "ny = 8   # inline comment\n"
            << "bc = outflow\n"
            << "cfl = 0.4\n";
    }

    std::string arg0 = "test_stage0";
    std::string arg1 = cfg_path.string();
    std::string arg2 = "nx=20";
    std::string arg3 = "bed_profile=bump";
    std::string arg4 = "output_dir=" + (tmp_dir / "out").string();
    char* argv[] = {arg0.data(), arg1.data(), arg2.data(), arg3.data(), arg4.data()};

    const Config cfg = parse_args(5, argv);
    CHECK(cfg.nx == 20);
    CHECK(cfg.ny == 8);
    CHECK(cfg.bc == "outflow");
    CHECK(cfg.bed_profile == "bump");
    CHECK(std::abs(cfg.cfl - 0.4) < 1e-15);

    // 2. Test write_snapshot with ng = 2 ghost cells
    const int ng = 2;
    const int stride = cfg.nx + 2 * ng;
    const size_t total = static_cast<size_t>(stride) * static_cast<size_t>(cfg.ny + 2 * ng);
    std::vector<double> h(total, -999.0);
    std::vector<double> hu(total, 0.0);
    std::vector<double> hv(total, 0.0);
    std::vector<double> b(total, 0.0);

    for (int j = 0; j < cfg.ny; ++j) {
        for (int i = 0; i < cfg.nx; ++i) {
            const size_t idx = static_cast<size_t>(j + ng) * stride + (i + ng);
            h[idx] = 1.0 + 0.01 * i + 0.1 * j;
            b[idx] = 0.2;
        }
    }

    const std::string meta_path = write_snapshot(cfg, 0, 3, 0.25, h, hu, hv, b, ng);
    CHECK(std::filesystem::exists(meta_path));

    const std::filesystem::path bin_path = tmp_dir / "out" / "snapshot_0000.bin";
    CHECK(std::filesystem::exists(bin_path));
    const uintmax_t expected_bytes =
        4ULL * static_cast<uintmax_t>(cfg.nx) * static_cast<uintmax_t>(cfg.ny) * sizeof(double);
    CHECK(std::filesystem::file_size(bin_path) == expected_bytes);

    // Verify first and last interior h values read back identically (no ghost leakage)
    std::ifstream bin_in(bin_path, std::ios::binary);
    std::vector<double> h_read(static_cast<size_t>(cfg.nx * cfg.ny));
    bin_in.read(
        reinterpret_cast<char*>(h_read.data()),
        static_cast<std::streamsize>(h_read.size() * sizeof(double))
    );
    CHECK(h_read.front() == 1.0);
    CHECK(std::abs(h_read.back() - (1.0 + 0.01 * (cfg.nx - 1) + 0.1 * (cfg.ny - 1))) < 1e-15);

    std::filesystem::remove_all(tmp_dir);
    std::cout << "test_stage0: PASS\n";
    return 0;
}
