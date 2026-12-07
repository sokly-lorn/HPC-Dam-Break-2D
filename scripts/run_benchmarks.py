#!/usr/bin/env python3
"""Stage 7 & Stage 8.5 benchmark harness.

Measures:
  1. Node memory bandwidth (STREAM Copy & Triad) across P = 1, 2, 4
  2. Strong scaling (fixed 800x320 grid, P = 1, 2 physical + 3, 4 SMT)
  3. Weak scaling (fixed 128,000 cells/thread, P = 1, 2 physical + 4 SMT)
  4. Grid sweep (N x N for N = 64, 128, 256, 512, 1024 at P = 1, 2)
  5. Kernel optimization comparison (two_pass vs two_pass_opt vs gather vs gather_precomp)

All solver runs exclude I/O (write_output=0), fix max_steps, pin threads via
OMP_PLACES=cores and OMP_PROC_BIND=close, repeat 5 times, and save raw CSV & JSON
under results/.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "dam_break"
BW_BIN = ROOT / "build" / "bench_bandwidth"
RESULTS = ROOT / "results"

# Byte-count model per time step (double precision, 8 bytes/scalar):
# minimum algorithmic traffic = read (h, hu, hv, b) + write (h, hu, hv) = 7 * 8 = 56 B/cell/step
BYTES_PER_CELL_MODEL = 56


def get_system_metadata() -> dict:
    def cmd_out(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"

    return {
        "cpu_model": cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "physical_cores": int(cmd_out(["sysctl", "-n", "hw.physicalcpu"]) or 0),
        "logical_cores": int(cmd_out(["sysctl", "-n", "hw.logicalcpu"]) or 0),
        "mem_gib": round(int(cmd_out(["sysctl", "-n", "hw.memsize"]) or 0) / (1024**3), 2),
        "os": platform.platform(),
        "compiler": cmd_out(["c++", "--version"]).splitlines()[0],
        "flags": "-O3 -Wall -Wextra -std=c++17 (no -ffast-math)",
        "openmp": "OpenMP 5.0 (Homebrew libomp)",
        "omp_places": "cores",
        "omp_proc_bind": "close",
        "precision": "float64",
        "byte_model_bytes_per_cell": BYTES_PER_CELL_MODEL,
        "git_commit": cmd_out(["git", "rev-parse", "--short", "HEAD"]),
    }


def make_omp_env(threads: int) -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_PLACES"] = "cores"
    env["OMP_PROC_BIND"] = "close"
    return env


def run_solver_repeats(
    nx: int,
    ny: int,
    lx: float,
    ly: float,
    max_steps: int,
    threads: int,
    kernel: str = "two_pass",
    repeats: int = 5,
) -> dict:
    env = make_omp_env(threads)
    wall_samples = []
    cpu_samples = []
    cmd = [
        str(BIN),
        f"nx={nx}", f"ny={ny}", f"lx={lx}", f"ly={ly}",
        f"x_dam={0.5 * lx}", "h_left=1.0", "h_right=0.1",
        "bc=wall", "bed_profile=bump", "bump_amp=0.2",
        f"bump_xc={0.6 * lx}", f"bump_yc={0.5 * ly}", "bump_sigma=0.6",
        "cfl=0.45", f"max_steps={max_steps}",
        f"kernel={kernel}", "write_output=0", "verbose=2",
    ]
    for _ in range(repeats):
        out = subprocess.check_output(cmd, env=env, text=True).strip()
        rec = json.loads(out)
        assert not rec["unstable"], f"Unstable during benchmark: {rec}"
        wall_samples.append(float(rec["wall_time_s"]))
        cpu_samples.append(float(rec["cpu_time_s"]))

    wall_min = min(wall_samples)
    wall_med = statistics.median(wall_samples)
    cpu_med = statistics.median(cpu_samples)
    n_cells = nx * ny
    t_cells_min = (n_cells * max_steps) / wall_min
    t_cells_med = (n_cells * max_steps) / wall_med
    t_step_min = wall_min / max_steps
    b_eff_gb_s = (n_cells * BYTES_PER_CELL_MODEL) / (t_step_min * 1e9)

    return {
        "nx": nx,
        "ny": ny,
        "n_cells": n_cells,
        "max_steps": max_steps,
        "threads": threads,
        "kernel": kernel,
        "repeats": repeats,
        "wall_min_s": wall_min,
        "wall_median_s": wall_med,
        "wall_max_s": max(wall_samples),
        "cpu_median_s": cpu_med,
        "cpu_to_wall_ratio": cpu_med / wall_med if wall_med > 0 else 0.0,
        "t_cells_max_mcells_s": t_cells_min * 1e-6,
        "t_cells_med_mcells_s": t_cells_med * 1e-6,
        "b_eff_gb_s": b_eff_gb_s,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    meta = get_system_metadata()
    phys_cores = meta["physical_cores"] or 2
    print("System metadata:", json.dumps(meta, indent=2))

    # 1. STREAM-style memory bandwidth
    print("\n=== 1. STREAM Memory Bandwidth (128 MB arrays) ===")
    bw_rows = []
    for p in [1, 2, 4]:
        out = subprocess.check_output([str(BW_BIN)], env=make_omp_env(p), text=True).strip()
        rec = json.loads(out)
        rec["core_type"] = "physical" if p <= phys_cores else "smt"
        bw_rows.append(rec)
        print(
            f"  P={p} ({rec['core_type']:8s}): copy={rec['copy_gb_s']:.2f} GB/s, "
            f"triad={rec['triad_gb_s']:.2f} GB/s"
        )
    write_csv(RESULTS / "bandwidth.csv", bw_rows)

    # 2. Strong scaling (fixed 800 x 320 grid, 256k cells, > 4 MB L3 cache)
    print("\n=== 2. Strong Scaling (800 x 320, max_steps=80, kernel=two_pass) ===")
    strong_rows = []
    t1_min = None
    for p in [1, 2, 3, 4]:
        row = run_solver_repeats(800, 320, 10.0, 4.0, max_steps=80, threads=p, kernel="two_pass", repeats=5)
        row["core_type"] = "physical" if p <= phys_cores else "smt"
        if p == 1:
            t1_min = row["wall_min_s"]
        row["speedup"] = t1_min / row["wall_min_s"]
        row["efficiency"] = row["speedup"] / p
        strong_rows.append(row)
        print(
            f"  P={p} ({row['core_type']:8s}): wall_min={row['wall_min_s']:.4f} s "
            f"(med={row['wall_median_s']:.4f} s, cpu={row['cpu_median_s']:.4f} s), "
            f"S(P)={row['speedup']:.3f}, E(P)={row['efficiency']:.3f}, "
            f"T={row['t_cells_max_mcells_s']:.2f} Mcells/s, B_eff={row['b_eff_gb_s']:.2f} GB/s"
        )
    write_csv(RESULTS / "strong_scaling.csv", strong_rows)

    # 3. Weak scaling (fixed 128,000 cells/thread, dx = dy = 0.025 m)
    print("\n=== 3. Weak Scaling (fixed 128,000 cells/thread, max_steps=60) ===")
    weak_configs = [
        (1, 400, 320, 10.0, 8.0),
        (2, 800, 320, 20.0, 8.0),
        (4, 800, 640, 20.0, 16.0),
    ]
    weak_rows = []
    t1_weak = None
    for p, nx, ny, lx, ly in weak_configs:
        row = run_solver_repeats(nx, ny, lx, ly, max_steps=60, threads=p, kernel="two_pass", repeats=5)
        row["core_type"] = "physical" if p <= phys_cores else "smt"
        if p == 1:
            t1_weak = row["wall_min_s"]
        row["weak_efficiency"] = t1_weak / row["wall_min_s"]
        weak_rows.append(row)
        print(
            f"  P={p} ({row['core_type']:8s}) {nx:4d}x{ny:<4d}: wall_min={row['wall_min_s']:.4f} s "
            f"(cpu={row['cpu_median_s']:.4f} s), E_weak={row['weak_efficiency']:.3f}, "
            f"T={row['t_cells_max_mcells_s']:.2f} Mcells/s, B_eff={row['b_eff_gb_s']:.2f} GB/s"
        )
    write_csv(RESULTS / "weak_scaling.csv", weak_rows)

    # 4. Grid sweep (N x N for N = 64..1024 at P = 1 and P = 2 physical max)
    print("\n=== 4. Grid Sweep (N x N at P=1 and P=2) ===")
    sweep_rows = []
    sweep_specs = [(64, 100), (128, 100), (256, 80), (512, 50), (1024, 20)]
    for n, steps in sweep_specs:
        r1 = run_solver_repeats(n, n, 10.0, 10.0, max_steps=steps, threads=1, kernel="two_pass", repeats=5)
        r2 = run_solver_repeats(n, n, 10.0, 10.0, max_steps=steps, threads=phys_cores, kernel="two_pass", repeats=5)
        r1["speedup_vs_p1"] = 1.0
        r2["speedup_vs_p1"] = r1["wall_min_s"] / r2["wall_min_s"]
        sweep_rows.extend([r1, r2])
        print(
            f"  N={n:4d} ({n*n:7d} cells, {steps:3d} steps): "
            f"P=1 {r1['t_cells_max_mcells_s']:6.2f} Mcells/s ({r1['b_eff_gb_s']:5.2f} GB/s) | "
            f"P={phys_cores} {r2['t_cells_max_mcells_s']:6.2f} Mcells/s ({r2['b_eff_gb_s']:5.2f} GB/s) | "
            f"S={r2['speedup_vs_p1']:.2f}x"
        )
    write_csv(RESULTS / "grid_sweep.csv", sweep_rows)

    # 5. Kernel optimization comparison (Stage 8.5: two_pass vs two_pass_opt vs gather vs gather_precomp)
    print("\n=== 5. Kernel Optimization Comparison (800 x 320, max_steps=60) ===")
    opt_rows = []
    base_times = {}
    for p in [1, 2, 4]:
        for kernel in ["two_pass", "two_pass_opt", "gather", "gather_precomp"]:
            row = run_solver_repeats(800, 320, 10.0, 4.0, max_steps=60, threads=p, kernel=kernel, repeats=5)
            row["core_type"] = "physical" if p <= phys_cores else "smt"
            if kernel == "two_pass":
                base_times[p] = row["wall_min_s"]
            row["speedup_vs_two_pass"] = base_times[p] / row["wall_min_s"]
            opt_rows.append(row)
            print(
                f"  P={p} kernel={kernel:14s}: wall_min={row['wall_min_s']:.4f} s, "
                f"T={row['t_cells_max_mcells_s']:6.2f} Mcells/s, "
                f"B_eff={row['b_eff_gb_s']:5.2f} GB/s, vs_two_pass={row['speedup_vs_two_pass']:.3f}x"
            )
    write_csv(RESULTS / "kernel_optimization.csv", opt_rows)

    summary = {
        "metadata": meta,
        "bandwidth": bw_rows,
        "strong_scaling": strong_rows,
        "weak_scaling": weak_rows,
        "grid_sweep": sweep_rows,
        "kernel_optimization": opt_rows,
    }
    (RESULTS / "benchmarks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved raw benchmark data to {RESULTS}/")


if __name__ == "__main__":
    main()
