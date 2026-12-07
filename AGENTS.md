# Project Guide: Parallel 2-D Dam-Break Simulator

## 1. Required Reference Reading
Before proposing architecture or writing code, read the plain-text reference files in `docs/reference/text/`:
- `project_specifications.txt` (grading criteria, governing equations, experiments, deliverables)
- `guidelines.txt` (Stages 0–9 roadmap, verification checks, debugging, scaling methodology)
- `chapter1.txt`–`chapter8.txt` (course lecture notes on parallelization, strong/weak scaling, memory bandwidth, and HPC conventions)

Extract and follow any lecture-specific formulas, hardware/pinning conventions, and parallelization patterns alongside the rules below.
If a formula, table, or diagram reference looks unclear in the .txt file, check the original .pdf in docs/reference/.

## 2. Workflow & Stage Gates
- **Golden Rule:** Never parallelize or optimize code that has not been verified.
- Work strictly stage by stage (Stage 0 → Stage 9 from `guidelines.pdf`).
- At the end of each stage, run the stage's verification check and report the exact output. **Stop and wait for confirmation before starting the next stage.**
- Keep an AI-usage log (files/functions generated or modified + how we verified them) so it can be documented in `README.md` for the required AI-usage statement.

## 3. Code Style & Simplicity
- **Language:** Write the solver in clean, modern **C++17/20** (and use **Python** only for verification, analysis, and plotting scripts).
- **Keep it simple and readable:** Prefer straightforward functions, flat loops, clear variable names matching the math (`h`, `hu`, `hv`, `b`, `nx`, `ny`, `dx`, `dy`, `dt`), and brief comments explaining *why* a numerical step is done.
- **Avoid over-engineering:** Do NOT introduce unnecessary templates, deep inheritance hierarchies, factory patterns, or clever one-liners. Every file should be easy for a human to read, debug, and explain line-by-line in a presentation.

## 4. Repository & Build Standards
- **Layout:** `src/` (physics kernels in parallel-free files, separate from the OpenMP driver), `tests/`, `configs/`, `scripts/`, `README.md`.
- **Build:** C++17/20 with CMake (`Release`, `-O3`) and `find_package(OpenMP REQUIRED)`. Do **not** enable `-ffast-math` initially so bitwise reproducibility is preserved.
- **Config:** Parse a `key=value` config file with CLI `key=value` overrides so `nx`, `ny`, `bc`, `bed_profile`, `t_end`, `output_interval`, `cfl`, and `max_steps` can be changed without recompiling.
- **Output:** Raw binary arrays (`h`, `hu`, `hv`, `b`) + JSON metadata (grid dimensions, domain size, time, step number, CFL, units, Git commit hash). Do not commit binaries, large outputs, or generated figures.

## 5. Numerical & Physics Requirements
- **Baseline:** Uniform Cartesian finite-volume grid, Rusanov flux, explicit Euler, adaptive CFL (`0 < C_CFL <= 0.45`).
- **Dry-cell protection:** Single `velocity(h, hu)` helper (`h_dry = 1e-6`), `sqrt(g * max(h, 0))` for wave speeds, zero momentum when `h < h_dry`, **never** clip `h` to zero, and abort if `min(h) < -1e-8` or `dt` is `NaN`.
- **Boundary conditions:** Reflective walls (mirror ghost cells) on all four sides by default; zero-gradient outflow selectable at runtime.
- **Topography (Stage 4):** Audusse et al. (2004) hydrostatic reconstruction, initialized via surface elevation `eta = h + b`, verified with a surface-piercing lake-at-rest test (`|hu|, |hv| <= 1e-14`).
- **Extras (Stage 8):** MUSCL (minmod) + SSP-RK2 (`ng = 2` ghost cells) verified on a smooth Gaussian water hump (`N = 16..128` vs `1024`), plus the CFL instability sweep (`C = 0.3..1.3`).

## 6. Parallelization (OpenMP on MacBook), Testing & Scaling
- **Parallel strategy:** Intra-node shared-memory parallelism with **OpenMP** (targeted for local MacBook execution).
  - Avoid interface data races using either **Option A** (two-pass: compute `Fx`/`Fy` face flux arrays in parallel, then update cells in parallel) or **Option B** (gather form with `#pragma omp parallel for collapse(2)`).
  - Use `reduction(min: dt)` for the adaptive CFL step and a deterministic `static` schedule.
- **Correctness:** Multi-threaded OpenMP runs (`OMP_NUM_THREADS=1, 2, 4, ...`) must reproduce the serial baseline (expect bitwise agreement for fields, noting `reduction(+: mass)` may differ at ~`1e-15`).
- **Test suite (Stage 6):** One command (`ctest` or script) runs unit + integration tests: flux consistency, flux symmetry, wall zero-flux, dry states, CFL, closed-basin mass (`< 1e-10`), well-balance, OpenMP vs. serial equivalence, 64x64 Stoker regression, and CFL instability detection.
- **Benchmarks (Stage 7):**
  - Time **only** the time-stepping loop (`omp_get_wtime()` or `std::chrono::steady_clock`, fixed `max_steps`, I/O excluded, 3–5 repeats taking min/median). Report wall-clock time and CPU time separately.
  - Set `OMP_PLACES=cores` and `OMP_PROC_BIND=close`; run the main scaling curve across **physical cores** on the MacBook (keeping any extra threads separate) and record CPU model, compiler/flags, OpenMP version, precision, and Git hash.
  - Run strong scaling (fixed grid), weak scaling (fixed cells per thread), and grid sweep (`N x N`); output raw CSV/JSON; compute `T_cells` and `B_eff` (e.g., 56 bytes/cell double-precision model) against measured node memory bandwidth; explain bottlenecks (bandwidth saturation, overhead, or MacBook clock/power throttling).
- **Presentation (Stage 9):** One script regenerates all figures and at least one animation.