#include "config.hpp"

#include <cctype>
#include <fstream>
#include <stdexcept>

namespace {

std::string trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

} // namespace

void apply_kv(Config& cfg, const std::string& raw_key, const std::string& raw_val) {
    const std::string key = trim(raw_key);
    const std::string val = trim(raw_val);

    if (key == "nx") {
        cfg.nx = std::stoi(val);
    } else if (key == "ny") {
        cfg.ny = std::stoi(val);
    } else if (key == "lx") {
        cfg.lx = std::stod(val);
    } else if (key == "ly") {
        cfg.ly = std::stod(val);
    } else if (key == "init_case") {
        cfg.init_case = val;
    } else if (key == "x_dam") {
        cfg.x_dam = std::stod(val);
    } else if (key == "h_left") {
        cfg.h_left = std::stod(val);
    } else if (key == "h_right") {
        cfg.h_right = std::stod(val);
    } else if (key == "eta_0") {
        cfg.eta_0 = std::stod(val);
    } else if (key == "col_radius") {
        cfg.col_radius = std::stod(val);
    } else if (key == "hump_amp") {
        cfg.hump_amp = std::stod(val);
    } else if (key == "hump_sigma") {
        cfg.hump_sigma = std::stod(val);
    } else if (key == "bed_profile") {
        cfg.bed_profile = val;
    } else if (key == "bump_amp") {
        cfg.bump_amp = std::stod(val);
    } else if (key == "bump_xc") {
        cfg.bump_xc = std::stod(val);
    } else if (key == "bump_yc") {
        cfg.bump_yc = std::stod(val);
    } else if (key == "bump_sigma") {
        cfg.bump_sigma = std::stod(val);
    } else if (key == "g") {
        cfg.g = std::stod(val);
    } else if (key == "h_dry") {
        cfg.h_dry = std::stod(val);
    } else if (key == "cfl") {
        cfg.cfl = std::stod(val);
    } else if (key == "t_end") {
        cfg.t_end = std::stod(val);
    } else if (key == "output_interval") {
        cfg.output_interval = std::stod(val);
    } else if (key == "max_steps") {
        cfg.max_steps = std::stoi(val);
    } else if (key == "bc") {
        cfg.bc = val;
    } else if (key == "scheme") {
        cfg.scheme = val;
    } else if (key == "bed_scheme") {
        cfg.bed_scheme = val;
    } else if (key == "kernel") {
        cfg.kernel = val;
    } else if (key == "output_dir") {
        cfg.output_dir = val;
    } else if (key == "write_output") {
        cfg.write_output = std::stoi(val);
    } else if (key == "verbose") {
        cfg.verbose = std::stoi(val);
    } else {
        throw std::invalid_argument("Unknown config key: '" + key + "'");
    }
}

void load_config_file(Config& cfg, const std::string& filepath) {
    std::ifstream in(filepath);
    if (!in) {
        throw std::runtime_error("Could not open config file: " + filepath);
    }

    std::string line;
    int line_num = 0;
    while (std::getline(in, line)) {
        ++line_num;
        const size_t hash_pos = line.find('#');
        if (hash_pos != std::string::npos) {
            line = line.substr(0, hash_pos);
        }
        line = trim(line);
        if (line.empty()) {
            continue;
        }
        const size_t eq_pos = line.find('=');
        if (eq_pos == std::string::npos) {
            throw std::invalid_argument(
                "Malformed line " + std::to_string(line_num) + " in " + filepath + ": " + line);
        }
        apply_kv(cfg, line.substr(0, eq_pos), line.substr(eq_pos + 1));
    }
}

Config parse_args(int argc, char* argv[]) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--config" || arg == "-c") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("--config requires a file path");
            }
            load_config_file(cfg, argv[++i]);
        } else {
            const size_t eq_pos = arg.find('=');
            if (eq_pos != std::string::npos) {
                apply_kv(cfg, arg.substr(0, eq_pos), arg.substr(eq_pos + 1));
            } else {
                load_config_file(cfg, arg);
            }
        }
    }
    return cfg;
}
