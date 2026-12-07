#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// Minimal STREAM-style Copy & Triad benchmark to measure achievable DRAM bandwidth.
int main() {
    // 16M doubles = 128 MB per array (well above the 4 MB L3 cache on i5-6360U)
    const size_t N = 16ULL * 1024ULL * 1024ULL;
    const int n_reps = 7;

    std::vector<double> a(N), b(N), c(N);

    // Parallel first-touch initialization
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        a[i] = 1.0;
        b[i] = 2.0;
        c[i] = 0.0;
    }

    auto now_s = []() {
#ifdef _OPENMP
        return omp_get_wtime();
#else
        using clock = std::chrono::steady_clock;
        return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
#endif
    };

    double best_copy = 1e30;
    double best_triad = 1e30;
    const double scalar = 3.0;

    for (int r = 0; r < n_reps; ++r) {
        const double t0 = now_s();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            c[i] = a[i];
        }
        const double t1 = now_s();
        best_copy = std::min(best_copy, t1 - t0);

        const double t2 = now_s();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            a[i] = b[i] + scalar * c[i];
        }
        const double t3 = now_s();
        best_triad = std::min(best_triad, t3 - t2);
    }

    // Copy moves 2 * N * 8 bytes; Triad moves 3 * N * 8 bytes (minimum algorithmic traffic)
    const double copy_gb_s  = (2.0 * static_cast<double>(N) * sizeof(double)) / (best_copy  * 1e9);
    const double triad_gb_s = (3.0 * static_cast<double>(N) * sizeof(double)) / (best_triad * 1e9);

    const int threads =
#ifdef _OPENMP
        omp_get_max_threads();
#else
        1;
#endif

    // Prevent dead-code elimination
    const double checksum = a[N / 2] + c[N / 2];
    std::cout << std::setprecision(6)
              << "{\"threads\":" << threads
              << ",\"n_elements\":" << N
              << ",\"array_mb\":" << (static_cast<double>(N) * sizeof(double) / (1024.0 * 1024.0))
              << ",\"copy_gb_s\":" << copy_gb_s
              << ",\"triad_gb_s\":" << triad_gb_s
              << ",\"checksum\":" << checksum
              << "}\n";
    return 0;
}
