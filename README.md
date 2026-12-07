# Parallel 2-D Dam-Break Simulator

A clean, readable **C++17** finite-volume solver for the 2-D nonlinear shallow-water (Saint-Venant) equations with **OpenMP** shared-memory parallelization, **Audusse et al. (2004)** well-balanced hydrostatic reconstruction, **MUSCL (minmod) + SSP-RK2** second-order accuracy, a full **CTest** verification suite, and reproducible **Python** analysis/plotting scripts.

---

## Repository Layout

```text
CMakeLists.txt            Release (-O3, no -ffast-math) C++17 + OpenMP + CTest build
src/
  config.{hpp,cpp}        key=value config file parser + CLI key=value overrides
  io.{hpp,cpp}            raw float64 binary + JSON metadata snapshot writer
  physics.{hpp,cpp}       parallel-free physics kernels (Rusanov, hydrostatic flux, BCs, beds)
  solver.{hpp,cpp}        OpenMP time-stepping driver (Euler, MUSCL+SSP-RK2, 4 kernels)
  main.cpp                CLI executable
  bench_bandwidth.cpp     STREAM Copy & Triad microbenchmark for roofline reference
tests/
  test_stage0.cpp         config parsing, CLI overrides, ghost-aware binary/JSON I/O
  test_physics.cpp        unit tests: flux consistency, symmetry, wall zero-flux, dry states
  test_integration.cpp    CFL, mass, well-balance, OpenMP equivalence, 64x64 Stoker, instability
configs/                  reproducible parameter files for every experiment
scripts/                  verification, benchmarking, exact solutions, and figure/GIF generation
results/                  raw machine-readable benchmark, convergence, and CFL sweep CSV/JSON
```

*(Binaries, large snapshots in `output/`, generated plots in `figures/`, and `.venv/` are excluded via `.gitignore`.)*

---

## Prerequisites

- CMake ≥ 3.16 and a C++17 compiler (AppleClang / Clang / GCC)
- OpenMP runtime (on macOS with AppleClang: `brew install libomp`)
- Python 3 virtual environment `.venv` with `numpy`, `matplotlib`, `scipy`, `pillow`

---

## Quick Start: Build, Test, Run, Benchmark & Plot

### 1. Build (Release `-O3`, no `-ffast-math`, OpenMP enabled)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### 2. Run Full Verification Test Suite (11 CTest checks)
```bash
ctest --test-dir build --output-on-failure
```

### 3. Run Any Experiment (with Runtime CLI Overrides)
```bash
./build/dam_break configs/stoker_1d.cfg
./build/dam_break configs/ritter_1d.cfg
./build/dam_break configs/lake_at_rest.cfg
./build/dam_break configs/dam_break_island.cfg
# Override any parameter without recompiling:
OMP_NUM_THREADS=2 OMP_PLACES=cores OMP_PROC_BIND=close \
  ./build/dam_break configs/dam_break_bump.cfg nx=250 ny=100 cfl=0.45 bc=outflow
```

### 4. Reproduce All Benchmarks & Stage 8 Studies
```bash
.venv/bin/python scripts/run_benchmarks.py
.venv/bin/python scripts/verify_stage8_convergence.py
.venv/bin/python scripts/verify_stage8_cfl.py
```

### 5. Regenerate All Presentation Figures, Animation & HTML5 Viewer (One Command)
```bash
MPLCONFIGDIR=/tmp/mpl .venv/bin/python scripts/generate_all_figures.py
```
Outputs 8 publication figures (`figures/01_*.png` – `figures/08_*.png`), the animated GIF (`figures/dam_break_island.gif`), and the self-contained offline HTML5 interactive viewer (`figures/island_viewer.html`).

### 6. Launch Interactive Presentation (JupyterLab or Standalone HTML5 Viewer)
```bash
# Open interactive Jupyter presentation notebook (kernel: Python (.venv HPC Dam Break))
.venv/bin/jupyter lab presentation.ipynb

# Or open the self-contained HTML5 viewer directly in any browser (no server needed)
open figures/island_viewer.html
```

---

## Physical Model & Numerical Method

- **Governing equations:** 2-D nonlinear Saint-Venant equations for $\mathbf{q} = (h, hu, hv)^T$ with free surface $\eta = h + b(x,y)$ and $g = 9.81\text{ m/s}^2$.
- **Grid & memory layout:** Uniform Cartesian finite-volume grid with $n_g = 2$ ghost cells per side, Structure-of-Arrays (`h`, `hu`, `hv`, `b`) stored row-major with $x$ (`i`) unit-stride for cache locality and SIMD friendliness.
- **Baseline scheme (`scheme=euler`):** Local Lax–Friedrichs (Rusanov) numerical flux + explicit Euler + adaptive CFL $\Delta t = C_{\text{CFL}} \min_{i,j}\min\!\left(\frac{\Delta x}{|u|+c}, \frac{\Delta y}{|v|+c}\right)$ with $C_{\text{CFL}} \le 0.45$.
- **Dry-cell protection:** Single `velocity(h, mom, h_dry)` helper ($h_{\text{dry}} = 10^{-6}\text{ m}$), wave speed $\sqrt{g \max(h, 0)}$, momentum zeroed when $h < h_{\text{dry}}$, depth $h$ is **never** clipped, and the solver aborts cleanly if $\min(h) < -10^{-8}$ or $\Delta t$ is non-finite.
- **Bed topography & well-balancing (`bed_scheme=hydrostatic`):** Audusse et al. (2004) hydrostatic reconstruction, initialized via $\eta = h + b$ so $h = \max(0, \eta - b)$.
  - `flat`: $b(x,y) = 0$
  - `bump`: $b(x,y) = B_0 \exp\!\left(-\frac{(x-x_c)^2 + (y-y_c)^2}{2\sigma^2}\right)$ ($C^\infty$)
  - `obstacle`: $b(x,y) = B_0 \cos^2\!\left(\frac{\pi r}{2R}\right)$ for $r = \sqrt{(x-x_c)^2+(y-y_c)^2} < R$, and $0$ for $r \ge R$. Since $\frac{db}{dr} = -\frac{\pi B_0}{2R}\sin\!\left(\frac{\pi r}{R}\right) = 0$ at both $r = 0$ and $r = R$, this island profile is **$C^1$ everywhere**.
- **Second-order scheme (`scheme=muscl_rk2`):** Minmod MUSCL reconstruction on $(h, \eta, u, v)$ recovering $b_{\text{edge}} = \eta_{\text{edge}} - h_{\text{edge}}$, Audusse hydrostatic face fluxes, well-balanced cell-centered bed source $S_{hu,i}^{(x)} = -g \frac{h_i^- + h_i^+}{2}\frac{b_i^+ - b_i^-}{\Delta x}$, and 2-stage SSP-RK2 (Heun).
- **Parallelization (OpenMP):** Race-free Option A (`two_pass`, `two_pass_opt`) and Option B (`gather`, `gather_precomp`), single `#pragma omp parallel` region per stage, deterministic `schedule(static)`, `reduction(min: min_ratio)` for adaptive $\Delta t$. Multi-threaded runs (`P = 1, 2, 4`) are **100% bitwise identical** to serial execution.

---

## Verification Summary

| Check | Result | Target |
| :--- | :--- | :--- |
| Stoker 1-D wet dam break ($t=0.5\text{ s}$) | $L_1$: $1.56\times 10^{-1} \to 3.53\times 10^{-2}$ ($N=100\to 800$, order $0.70\text{–}0.73$) | Monotone convergence, $O(N^{-0.5}\text{–}N^{-1})$ |
| Ritter 1-D dry dam break ($t=0.5\text{ s}$) | $L_1$: $1.56\times 10^{-1} \to 4.08\times 10^{-2}$, $\min h = 0$, zero NaNs | No NaN, $h \ge 0$, front $\approx x_d + 2c_L t$ |
| 2-D vs 1-D invariance & symmetry | $\max|h_{2D} - h_{1D}| = 0$, $\max|hv| = 0$, $\epsilon_{\text{sym}} = 0$ | Round-off ($\lesssim 10^{-14}$) |
| Closed-basin mass conservation | $\max_t \epsilon_M(t) \le 3.3 \times 10^{-16}$ | $< 10^{-10}$ |
| Surface-piercing lake at rest ($\eta=0.5, B_0=0.6$) | Hydrostatic: $\max|hu|,|hv| \le 2.2\times 10^{-16}$ (Euler & MUSCL+RK2); Naive centered: $5.3\times 10^{-2}$ | $\le 10^{-14}$ |
| OpenMP reproducibility ($P=1,2,4$) | **Bitwise identical** (`184,320 / 184,320` bytes) across flat & bump beds | Bitwise identical |
| Smooth Gaussian hump ($N=16..128$ vs $1024$) | 1st-order Euler: $p_{L_1}=0.91, p_{L_2}=0.89$; MUSCL+RK2: **$p_{L_1}=1.90, p_{L_2}=1.85, p_{L_\infty}=1.67$** | $p \approx 1$ vs $p \approx 1.8\text{–}2.0$ |
| CFL instability sweep ($\Delta x = \Delta y = 0.1$) | Quasi-1-D stable up to $C=1.1$; 2-D radial blows up at $C=0.7$ along diagonals | 2-D unsplit bound $\approx 0.5$ |

---

## Hardware & Performance Results

### Hardware & Build Environment
- **CPU:** Intel Core i5-6360U @ 2.00 GHz (**2 physical cores**, 4 logical threads via 2-way SMT, 4 MB L3 cache)
- **Memory:** 8 GiB RAM — measured STREAM (`128 MB` arrays): **16.08 GB/s Copy / 15.06 GB/s Triad** at $P=2$
- **Compiler & Flags:** AppleClang 14.0.0 (`-O3 -Wall -Wextra -std=c++17`, no `-ffast-math`), OpenMP 5.0 (Homebrew `libomp 23.1.7`), `float64`, `OMP_PLACES=cores OMP_PROC_BIND=close`
- **Byte-count model for $B_{\text{eff}}$:** Read `(h, hu, hv, b)` + write `(h, hu, hv)` = **$7 \times 8 = 56\text{ B/cell/step}$** (5 repeats, reporting min wall-clock time; I/O excluded).

### Strong Scaling (`800 x 320`, 80 steps, `two_pass`)
| Threads $P$ | Type | Wall min [s] | CPU med [s] | Speedup $S(P)$ | Efficiency $E(P)$ | $T_{\text{cells}}$ [Mcells/s] | $B_{\text{eff}}$ [GB/s] |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Physical | 1.2340 | 1.2377 | 1.000× | 100.0% | 16.60 | 0.93 |
| 2 | Physical | 0.6793 | 1.1884 | **1.817×** | **90.8%** | 30.15 | 1.69 |
| 3 | SMT | 0.7438 | 1.9774 | 1.659× | 55.3% | 27.53 | 1.54 |
| 4 | SMT | 0.6056 | 1.7945 | 2.038× | 50.9% | 33.82 | 1.89 |

### Weak Scaling (fixed `128,000` cells/thread, 60 steps, `two_pass`)
| Threads $P$ | Type | Grid | Wall min [s] | $E_{\text{weak}}(P)$ | $T_{\text{cells}}$ [Mcells/s] |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | Physical | `400 x 320` | 0.4499 | 100.0% | 17.07 |
| 2 | Physical | `800 x 320` | 0.5095 | **88.3%** | 30.15 |
| 4 | SMT | `800 x 640` | 1.0170 | 44.2% | 30.21 |

### Kernel Optimization Study (`800 x 320`, 60 steps)
| Kernel | $P=1$ [Mcells/s] | $P=2$ [Mcells/s] | $P=4$ (SMT) [Mcells/s] | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `gather` (Option B) | 11.65 | 21.87 | 24.36 | 2× face flux work + repeated `hu/h` divisions |
| `gather_precomp` | 14.80 | 27.20 | 27.45 | Precomputed `u, v` (+27% over `gather`) |
| `two_pass` (Option A) | 16.59 | 30.10 | 33.49 | Each face computed once (+42% over `gather`) |
| `two_pass_opt` | **17.22** | **31.62** | **35.62** | Precomputed `u, v` + fused Euler update (**+48% over `gather`**, **+6.4% over `two_pass`** at $P=4$) |

### Bottleneck & Limitations Discussion
- **What limits performance & scaling:** At $B_{\text{eff}} = 1.69\text{–}1.99\text{ GB/s}$ vs. measured STREAM Triad bandwidth of **15.06 GB/s** ($\sim 11\text{–}13\%$), the hydrostatic Rusanov solver is **compute/latency-bound** (dominated by scalar `sqrt`, `div`, and branch checks in the face kernel), not DRAM-bandwidth-saturated. Physical-core efficiency reaches **90.8%** (strong) and **88.3%** (weak), with the remaining $\sim 9\text{–}12\%$ loss explained by all-core turbo frequency throttling on a 15 W laptop CPU plus OpenMP barrier overhead. Enabling SMT at $P=4$ yields an extra $\sim 12\%$ strong speedup by hiding FP `sqrt`/`div` pipeline latency, whereas $P=3$ slows down due to unbalanced static work across 2 physical cores.
- **Physical & numerical limitations:** First-order Rusanov introduces noticeable numerical diffusion (visible as front lag in Ritter's dry dam break); MUSCL+minmod reduces diffusion dramatically ($10\times$ smaller $L_1$ error on the smooth hump) while mildly flattening smooth extrema in $L_\infty$. The Saint-Venant model itself assumes hydrostatic pressure (neglecting vertical accelerations at the initial vertical water-column collapse), zero bottom friction (Manning/Chézy), and no wave breaking/turbulence.

---

## Output Format

Each snapshot in `output_dir` consists of:
- `snapshot_NNNN.bin`: contiguous little-endian IEEE-754 `float64` arrays in order `h`, `hu`, `hv`, `b`, each of shape `(ny, nx)` row-major (`x` unit-stride).
- `snapshot_NNNN.json`: metadata (`nx`, `ny`, `lx`, `ly`, `dx`, `dy`, `time`, `step`, `cfl`, `bc`, `bed_profile`, `fields`, `dtype`, `layout`, `units`, `git_commit`).

---

## AI-Usage Statement & Verification Log

In accordance with course policy, all AI-assisted code and how each component was independently verified are recorded below:

| Stage | Files Generated / Modified | Verification Performed |
| :--- | :--- | :--- |
| Stage 0 | `.gitignore`, `CMakeLists.txt`, `src/config.{hpp,cpp}`, `src/io.{hpp,cpp}`, `src/main.cpp`, `tests/test_stage0.cpp`, `configs/hello.cfg`, `scripts/plot_snapshot.py`, `README.md` | Clean CMake Release build, `ctest` (`stage0_config_and_io`), CLI override smoke run, and Python binary+JSON reader/plotter verification. |
| Stages 1–2 | `src/physics.{hpp,cpp}`, `src/solver.{hpp,cpp}`, `scripts/exact_solutions.py`, `scripts/verify_stage1_2.py` | Verified wet-bed Stoker ($N=100..800$, $L_1$ order $0.70\text{–}0.73$, mass $\le 1.6\times 10^{-16}$) and dry-bed Ritter ($\min h = 0$, zero NaNs, monotone $L_1$ convergence). |
| Stage 3 | `scripts/verify_stage3.py`, `configs/radial_symmetry.cfg` | Verified 2-D y-uniform dam break matches 1-D bitwise (`0.0` diff, `hv == 0`) and radial column mirror symmetry (`eps_sym = 0.0`) & mass (`eps_mass = 0.0`). |
| Stage 4 | `hydrostatic_face_flux` in `src/physics.hpp`, `src/solver.cpp`, `scripts/verify_stage4.py`, `configs/lake_at_rest.cfg`, `configs/dam_break_{bump,island}.cfg` | Verified surface-piercing lake-at-rest ($\eta=0.5, B_0=0.6$): hydrostatic keeps $|hu|,|hv| \le 2.2\times 10^{-16}$ vs naive centered $5.3\times 10^{-2}$; bump & $C^1$ obstacle dam breaks conserve mass to $\le 3.3\times 10^{-16}$. |
| Stage 5 | OpenMP parallel regions (`two_pass`, `gather`, `gather_precomp`, `reduction(min)` in `src/solver.cpp`), `scripts/verify_stage5.py` | Verified exact byte-for-byte (`184,320/184,320` bytes) bitwise equivalence across $P=1,2,4$ threads and all kernels on flat & bump beds. |
| Stage 6 | `tests/test_physics.cpp`, `tests/test_integration.cpp`, `CMakeLists.txt` | All 11 CTest unit & integration tests pass (`100% tests passed out of 11` in `< 1 s`). |
| Stage 7 | `src/bench_bandwidth.cpp`, `scripts/run_benchmarks.py`, `results/*.{csv,json}` | Measured STREAM Copy/Triad bandwidth and ran 5-repeat strong scaling, weak scaling, and grid sweep ($64^2..1024^2$) with `OMP_PLACES=cores OMP_PROC_BIND=close`. |
| Stage 8 | `compute_rhs_muscl`, `step_ssp_rk2`, `two_pass_opt` in `src/solver.cpp`, `scripts/verify_stage8_{convergence,cfl}.py`, `configs/smooth_hump.cfg` | Verified MUSCL+RK2 well-balance ($\le 10^{-14}$), smooth hump convergence ($p_{L_1}=1.90, p_{L_2}=1.85$ vs $N_{\text{ref}}=1024$), CFL diagonal blow-up ($C=0.7$ radial vs $1.2$ quasi-1-D), and `two_pass_opt` speedup. |
| Stage 9 | `scripts/generate_all_figures.py`, `scripts/build_html5_viewer.py`, `presentation.ipynb`, final `README.md` | Single-command regeneration of all 8 PNG figures, animated GIF (`figures/dam_break_island.gif`), self-contained HTML5 viewer (`figures/island_viewer.html`), and end-to-end execution of `presentation.ipynb` via `jupyter nbconvert --execute`. |
