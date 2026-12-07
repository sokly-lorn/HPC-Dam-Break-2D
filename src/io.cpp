#include "io.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#ifndef DAM_BREAK_GIT_HASH
#define DAM_BREAK_GIT_HASH "unknown"
#endif

namespace {

void write_interior_field(
    std::ofstream& out,
    const std::vector<double>& field,
    int nx,
    int ny,
    int ng
) {
    const int stride = nx + 2 * ng;
    for (int j = 0; j < ny; ++j) {
        const size_t row_offset = static_cast<size_t>(j + ng) * stride + ng;
        out.write(
            reinterpret_cast<const char*>(field.data() + row_offset),
            static_cast<std::streamsize>(nx) * sizeof(double)
        );
    }
}

} // namespace

std::string write_snapshot(
    const Config& cfg,
    int snapshot_index,
    int step,
    double time,
    const std::vector<double>& h,
    const std::vector<double>& hu,
    const std::vector<double>& hv,
    const std::vector<double>& b,
    int ng
) {
    const size_t expected_size =
        static_cast<size_t>(cfg.nx + 2 * ng) * static_cast<size_t>(cfg.ny + 2 * ng);
    if (h.size() != expected_size || hu.size() != expected_size ||
        hv.size() != expected_size || b.size() != expected_size) {
        throw std::invalid_argument("Field size does not match (nx + 2*ng) * (ny + 2*ng)");
    }

    std::filesystem::create_directories(cfg.output_dir);

    std::ostringstream stem;
    stem << "snapshot_" << std::setw(4) << std::setfill('0') << snapshot_index;
    const std::string bin_name = stem.str() + ".bin";
    const std::string json_name = stem.str() + ".json";

    const std::filesystem::path bin_path = std::filesystem::path(cfg.output_dir) / bin_name;
    const std::filesystem::path json_path = std::filesystem::path(cfg.output_dir) / json_name;

    // Write raw float64 arrays in order: h, hu, hv, b (each ny x nx, row-major)
    std::ofstream bin_out(bin_path, std::ios::binary);
    if (!bin_out) {
        throw std::runtime_error("Failed to open binary output file: " + bin_path.string());
    }
    write_interior_field(bin_out, h, cfg.nx, cfg.ny, ng);
    write_interior_field(bin_out, hu, cfg.nx, cfg.ny, ng);
    write_interior_field(bin_out, hv, cfg.nx, cfg.ny, ng);
    write_interior_field(bin_out, b, cfg.nx, cfg.ny, ng);
    bin_out.close();

    if (!bin_out) {
        throw std::runtime_error("Error writing binary output file: " + bin_path.string());
    }

    const double dx = cfg.lx / cfg.nx;
    const double dy = cfg.ly / cfg.ny;

    // Write matching JSON metadata
    std::ofstream json_out(json_path);
    if (!json_out) {
        throw std::runtime_error("Failed to open JSON metadata file: " + json_path.string());
    }
    json_out << std::setprecision(16);
    json_out << "{\n"
             << "  \"binary_file\": \"" << bin_name << "\",\n"
             << "  \"nx\": " << cfg.nx << ",\n"
             << "  \"ny\": " << cfg.ny << ",\n"
             << "  \"lx\": " << cfg.lx << ",\n"
             << "  \"ly\": " << cfg.ly << ",\n"
             << "  \"dx\": " << dx << ",\n"
             << "  \"dy\": " << dy << ",\n"
             << "  \"time\": " << time << ",\n"
             << "  \"step\": " << step << ",\n"
             << "  \"cfl\": " << cfg.cfl << ",\n"
             << "  \"bc\": \"" << cfg.bc << "\",\n"
             << "  \"bed_profile\": \"" << cfg.bed_profile << "\",\n"
             << "  \"fields\": [\"h\", \"hu\", \"hv\", \"b\"],\n"
             << "  \"dtype\": \"float64\",\n"
             << "  \"layout\": \"row_major_ny_nx\",\n"
             << "  \"units\": {\n"
             << "    \"x\": \"m\",\n"
             << "    \"y\": \"m\",\n"
             << "    \"t\": \"s\",\n"
             << "    \"h\": \"m\",\n"
             << "    \"hu\": \"m^2/s\",\n"
             << "    \"hv\": \"m^2/s\",\n"
             << "    \"b\": \"m\"\n"
             << "  },\n"
             << "  \"git_commit\": \"" << DAM_BREAK_GIT_HASH << "\"\n"
             << "}\n";

    return json_path.string();
}
