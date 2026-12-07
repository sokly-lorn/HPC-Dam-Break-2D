#!/usr/bin/env python3
"""Stage 9: Regenerate all verification, performance, and showcase figures + animation.

One command reproduces every plot and animation for the presentation:
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python scripts/generate_all_figures.py

Reads raw benchmark/convergence/CFL data from results/ (or runs missing cases)
and writes all PNGs and the animated GIF to figures/.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exact_solutions import ritter_exact, stoker_exact, stoker_middle_state
from plot_snapshot import read_snapshot

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "dam_break"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})


def run_solver(args: list[str], threads: int = 2) -> None:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_PLACES"] = "cores"
    env["OMP_PROC_BIND"] = "close"
    subprocess.run([str(BIN), *args], env=env, check=True, capture_output=True, text=True)


def fig_01_stoker_ritter() -> None:
    print("Generating Figure 01: Stoker & Ritter verification...")
    grids = [100, 200, 400, 800]
    stoker_l1, ritter_l1 = [], []
    h_stoker_400 = h_ritter_400 = x_400 = None

    for nx in grids:
        # Wet-bed Stoker
        out_s = ROOT / "output" / f"fig1_stoker_{nx}"
        run_solver([
            f"nx={nx}", "ny=1", "lx=10.0", "ly=1.0", "x_dam=5.0",
            "h_left=1.0", "h_right=0.1", "bc=wall", "bed_profile=flat",
            "cfl=0.45", "t_end=0.5", "output_interval=0.5",
            f"output_dir={out_s}", "verbose=0",
        ])
        ms, fs = read_snapshot(out_s / "snapshot_0001.json")
        x = (np.arange(nx) + 0.5) * float(ms["dx"])
        h_ex_s, _ = stoker_exact(x, float(ms["time"]))
        stoker_l1.append(float(np.sum(np.abs(fs["h"][0] - h_ex_s)) * float(ms["dx"])))
        if nx == 400:
            x_400, h_stoker_400 = x, fs["h"][0]

        # Dry-bed Ritter
        out_r = ROOT / "output" / f"fig1_ritter_{nx}"
        run_solver([
            f"nx={nx}", "ny=1", "lx=10.0", "ly=1.0", "x_dam=5.0",
            "h_left=1.0", "h_right=0.0", "bc=wall", "bed_profile=flat",
            "cfl=0.45", "t_end=0.5", "output_interval=0.5",
            f"output_dir={out_r}", "verbose=0",
        ])
        mr, fr = read_snapshot(out_r / "snapshot_0001.json")
        h_ex_r, _ = ritter_exact(x, float(mr["time"]))
        ritter_l1.append(float(np.sum(np.abs(fr["h"][0] - h_ex_r)) * float(mr["dx"])))
        if nx == 400:
            h_ritter_400 = fr["h"][0]

    x_fine = np.linspace(0.0, 10.0, 2000)
    h_ex_s_fine, _ = stoker_exact(x_fine, 0.5)
    h_ex_r_fine, _ = ritter_exact(x_fine, 0.5)
    h_m, _, S = stoker_middle_state(1.0, 0.1, 9.81)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    ax = axes[0]
    ax.plot(x_fine, h_ex_s_fine, "k-", lw=1.8, label="Exact Stoker")
    ax.plot(x_400, h_stoker_400, "C0--", lw=1.6, label="Rusanov (N=400)")
    ax.axhline(h_m, color="gray", ls=":", lw=1.0, label=f"$h_m={h_m:.3f}$ m")
    ax.set_title(f"Wet Dam Break (Stoker, t=0.5 s, S={S:.2f} m/s)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("Water depth h [m]")
    ax.set_xlim(1.5, 8.5)
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(x_fine, h_ex_r_fine, "k-", lw=1.8, label="Exact Ritter")
    ax.plot(x_400, h_ritter_400, "C1--", lw=1.6, label="Rusanov (N=400)")
    front_x = 5.0 + 2.0 * np.sqrt(9.81) * 0.5
    ax.axvline(front_x, color="gray", ls=":", lw=1.0, label=f"Front {front_x:.2f} m")
    ax.set_title("Dry Dam Break (Ritter, t=0.5 s)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("Water depth h [m]")
    ax.set_xlim(1.5, 9.0)
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[2]
    n_arr = np.array(grids, dtype=float)
    ax.loglog(n_arr, stoker_l1, "o-", label="Stoker (wet) $L_1$")
    ax.loglog(n_arr, ritter_l1, "s-", label="Ritter (dry) $L_1$")
    ax.loglog(n_arr, stoker_l1[0] * (n_arr / n_arr[0]) ** (-0.5), "k:", lw=1.0, label="$O(N^{-0.5})$")
    ax.loglog(n_arr, stoker_l1[0] * (n_arr / n_arr[0]) ** (-1.0), "k--", lw=1.0, label="$O(N^{-1})$")
    ax.set_title("1-D Dam Break $L_1$ Error Convergence")
    ax.set_xlabel("Grid cells $N_x$")
    ax.set_ylabel("$\\|h - h_{\\mathrm{exact}}\\|_1$ [m$^2$]")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES / "01_stoker_ritter_verification.png")
    plt.close(fig)


def fig_02_mass_and_symmetry() -> None:
    print("Generating Figure 02: 2-D mass conservation & mirror symmetry...")
    out_dir = ROOT / "output" / "fig2_radial"
    run_solver([str(ROOT / "configs" / "radial_symmetry.cfg"), f"output_dir={out_dir}", "verbose=0"])

    snaps = sorted(out_dir.glob("snapshot_*.json"))
    times, eps_m, eps_sym_x, eps_sym_y = [], [], [], []
    meta0, f0 = read_snapshot(snaps[0])
    dx, dy = float(meta0["dx"]), float(meta0["dy"])
    m0 = float(np.sum(f0["h"]) * dx * dy)

    h_final = None
    for s in snaps:
        m, f = read_snapshot(s)
        h = f["h"]
        times.append(float(m["time"]))
        mt = float(np.sum(h) * dx * dy)
        eps_m.append(max(abs(mt - m0) / m0, 1e-17))
        eps_sym_x.append(max(float(np.sum(np.abs(h - h[:, ::-1])) / np.sum(np.abs(h))), 1e-17))
        eps_sym_y.append(max(float(np.sum(np.abs(h - h[::-1, :])) / np.sum(np.abs(h))), 1e-17))
        h_final = h

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    im = ax1.imshow(
        h_final, origin="lower",
        extent=[0.0, float(meta0["lx"]), 0.0, float(meta0["ly"])],
        cmap="viridis", aspect="equal",
    )
    fig.colorbar(im, ax=ax1, label="h [m]")
    ax1.set_title(f"Radial Column at t = {times[-1]:.2f} s ({meta0['nx']}x{meta0['ny']})")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")

    ax2.semilogy(times, eps_m, "o-", label="Mass error $\\epsilon_M(t)$")
    ax2.semilogy(times, eps_sym_x, "s--", label="x-Symmetry $\\epsilon_{\\mathrm{sym},x}(t)$")
    ax2.semilogy(times, eps_sym_y, "^:", label="y-Symmetry $\\epsilon_{\\mathrm{sym},y}(t)$")
    ax2.axhline(1e-10, color="red", ls="--", lw=1.2, label="Spec threshold $10^{-10}$")
    ax2.set_ylim(5e-18, 1e-8)
    ax2.set_title("Closed-Basin Conservation & Symmetry (Floor = $10^{-17}$)")
    ax2.set_xlabel("Time t [s]")
    ax2.set_ylabel("Relative error")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(FIGURES / "02_mass_and_symmetry.png")
    plt.close(fig)


def fig_03_lake_at_rest() -> None:
    print("Generating Figure 03: Lake-at-rest well-balanced comparison...")
    data = {}
    for bed_scheme in ["centered", "hydrostatic"]:
        out_dir = ROOT / "output" / f"fig3_lake_{bed_scheme}"
        run_solver([
            str(ROOT / "configs" / "lake_at_rest.cfg"),
            f"bed_scheme={bed_scheme}", f"output_dir={out_dir}", "verbose=0",
        ])
        snaps = sorted(out_dir.glob("snapshot_*.json"))
        meta, f = read_snapshot(snaps[-1])
        data[bed_scheme] = (meta, f)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, bed_scheme, title in [
        (axes[0], "centered", "Naive Centered Source (NOT Well-Balanced)"),
        (axes[1], "hydrostatic", "Audusse Hydrostatic Reconstruction (Well-Balanced)"),
    ]:
        meta, f = data[bed_scheme]
        nx, ny = int(meta["nx"]), int(meta["ny"])
        dx = float(meta["dx"])
        x = (np.arange(nx) + 0.5) * dx
        mid = ny // 2
        b_row = f["b"][mid]
        h_row = f["h"][mid]
        eta_row = h_row + b_row
        max_hu = float(np.max(np.abs(f["hu"])))

        ax.fill_between(x, 0.0, b_row, color="#8c6d46", alpha=0.85, label="Bed $b(x)$")
        wet = h_row > 1e-6
        ax.fill_between(x, b_row, np.where(wet, eta_row, b_row), color="#4ba3c7", alpha=0.55, label="Water $h(x)$")
        ax.plot(x, np.where(wet, eta_row, np.nan), "b-", lw=1.8, label="$\\eta = h + b$")
        ax.axhline(0.5, color="k", ls="--", lw=1.0, label="Initial $\\eta_0 = 0.5$ m")
        ax.set_title(f"{title}\nmax $|hu| = {max_hu:.2e}$ at t = {meta['time']:.1f} s")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("Elevation [m]")
        ax.set_ylim(0.0, 0.72)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES / "03_lake_at_rest_well_balanced.png")
    plt.close(fig)


def fig_04_smooth_convergence() -> None:
    print("Generating Figure 04: Smooth Gaussian hump grid convergence (1st vs 2nd order)...")
    conv = json.loads((RESULTS / "convergence.json").read_text(encoding="utf-8"))
    rows = conv["rows"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for scheme, label, marker in [("euler", "1st-Order Euler", "o"), ("muscl_rk2", "2nd-Order MUSCL + SSP-RK2", "s")]:
        sub = [r for r in rows if r["scheme"] == scheme]
        dx = np.array([r["dx"] for r in sub])
        l1 = np.array([r["l1"] for r in sub])
        l2 = np.array([r["l2"] for r in sub])
        linf = np.array([r["linf"] for r in sub])
        p1 = sub[-1]["p_l1"]
        p2 = sub[-1]["p_l2"]
        pinf = sub[-1]["p_linf"]

        ax1.loglog(dx, l1, f"{marker}-", lw=1.8, label=f"{label} ($p_{{L_1}}={p1:.2f}$)")
        ax2.loglog(dx, l2, f"{marker}-", lw=1.8, label=f"{label} $L_2$ ($p={p2:.2f}$)")
        ax2.loglog(dx, linf, f"{marker}--", lw=1.2, alpha=0.8, label=f"{label} $L_\\infty$ ($p={pinf:.2f}$)")

    dx_ref = np.array([r["dx"] for r in rows if r["scheme"] == "euler"])
    ax1.loglog(dx_ref, 0.45 * dx_ref, "k:", lw=1.1, label="$O(\\Delta x^1)$")
    ax1.loglog(dx_ref, 0.45 * dx_ref**2, "k--", lw=1.1, label="$O(\\Delta x^2)$")
    ax1.invert_xaxis()
    ax1.set_title(f"Smooth Gaussian Hump: $L_1$ Error vs $N_{{ref}}={conv['n_ref']}$")
    ax1.set_xlabel("Grid spacing $\\Delta x$ [m] (refining $\\rightarrow$)")
    ax1.set_ylabel("$\\|h - h_{\\mathrm{ref}}\\|_1$")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    ax2.loglog(dx_ref, 0.14 * dx_ref, "k:", lw=1.1, label="$O(\\Delta x^1)$")
    ax2.loglog(dx_ref, 0.14 * dx_ref**2, "k--", lw=1.1, label="$O(\\Delta x^2)$")
    ax2.invert_xaxis()
    ax2.set_title("$L_2$ and $L_\\infty$ Error (Minmod Flattens Extrema in $L_\\infty$)")
    ax2.set_xlabel("Grid spacing $\\Delta x$ [m] (refining $\\rightarrow$)")
    ax2.set_ylabel("Error norm")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES / "04_smooth_hump_convergence.png")
    plt.close(fig)


def fig_05_cfl_instability() -> None:
    print("Generating Figure 05: CFL instability sweep & diagonal blow-up map...")
    with (RESULTS / "cfl_sweep.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    blowup_meta = json.loads((RESULTS / "cfl_blowup_meta.json").read_text(encoding="utf-8"))
    blowup_dir = ROOT / blowup_meta["output_dir"]
    snaps = sorted(blowup_dir.glob("snapshot_*.json"))
    if not snaps:
        # Regenerate blow-up snapshot cleanly on a fresh clone where output/ is empty
        subprocess.run(
            [
                str(BIN),
                "init_case=radial_column", "nx=60", "ny=60", "lx=6.0", "ly=6.0",
                "col_radius=1.0", "h_left=1.0", "h_right=0.1",
                "bc=wall", "bed_profile=flat", "bed_scheme=hydrostatic",
                "scheme=euler", f"cfl={float(blowup_meta['cfl']):.1f}",
                "t_end=0.5", "output_interval=0.0", "write_output=1",
                f"output_dir={blowup_dir}", "verbose=0",
            ],
            check=False,
            capture_output=True,
        )
        snaps = sorted(blowup_dir.glob("snapshot_*.json"))
    meta_b, fields_b = read_snapshot(snaps[-1])
    h_b = fields_b["h"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for y_pos, case_name, label in [(1.0, "quasi_1d", "Quasi-1-D Dam Break"), (0.0, "radial_2d", "2-D Radial Dam Break")]:
        sub = [r for r in rows if r["case"] == case_name]
        c_ok = [float(r["cfl"]) for r in sub if r["stable"] == "True"]
        c_bad = [float(r["cfl"]) for r in sub if r["stable"] != "True"]
        ax1.scatter(c_ok, [y_pos] * len(c_ok), c="tab:green", s=90, marker="o", label="Stable" if y_pos == 1.0 else None)
        ax1.scatter(c_bad, [y_pos] * len(c_bad), c="tab:red", s=95, marker="X", label="Unstable (aborted)" if y_pos == 1.0 else None)

    ax1.axvline(0.5, color="navy", ls="--", lw=1.2, label="2-D unsplit bound $C \\approx 0.5$")
    ax1.axvline(1.0, color="gray", ls=":", lw=1.2, label="1-D bound $C = 1.0$")
    ax1.set_yticks([0.0, 1.0])
    ax1.set_yticklabels(["2-D Radial", "Quasi-1-D"])
    ax1.set_ylim(-0.6, 1.6)
    ax1.set_xlim(0.25, 1.35)
    ax1.set_xlabel("CFL number $C_{\\mathrm{CFL}}$ (square cells $\\Delta x = \\Delta y = 0.1$ m)")
    ax1.set_title("Stability Limit: 1-D vs 2-D Unsplit Scheme")
    ax1.grid(True, axis="x", alpha=0.3)
    ax1.legend(loc="center right", fontsize=8)

    im = ax2.imshow(
        h_b, origin="lower",
        extent=[0.0, float(meta_b["lx"]), 0.0, float(meta_b["ly"])],
        cmap="viridis", aspect="equal",
    )
    fig.colorbar(im, ax=ax2, label="h [m]")
    neg_j, neg_i = np.where(h_b < 0.0)
    dx, dy = float(meta_b["dx"]), float(meta_b["dy"])
    ax2.scatter(
        (neg_i + 0.5) * dx, (neg_j + 0.5) * dy,
        c="red", s=35, marker="x", lw=1.5,
        label=f"$h < 0$ ({len(neg_i)} cells, min={h_b.min():.3f} m)",
    )
    ax2.set_title(
        f"Radial Blow-Up Map ($C={blowup_meta['cfl']}$, step {meta_b['step']}): "
        "Diagonal First Failure"
    )
    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("y [m]")
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES / "05_cfl_instability_map.png")
    plt.close(fig)


def fig_06_scaling_and_roofline() -> None:
    print("Generating Figure 06: Strong scaling, weak scaling, grid sweep & roofline bandwidth...")
    bench = json.loads((RESULTS / "benchmarks.json").read_text(encoding="utf-8"))
    strong = bench["strong_scaling"]
    weak = bench["weak_scaling"]
    sweep = bench["grid_sweep"]
    bw = bench["bandwidth"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))

    # (a) Strong scaling
    ax = axes[0, 0]
    s_phys = [r for r in strong if r["core_type"] == "physical"]
    s_smt = [r for r in strong if r["core_type"] == "smt"]
    p_all = [r["threads"] for r in strong]
    ax.plot([1, 2], [1, 2], "k--", lw=1.1, label="Ideal linear (physical)")
    ax.plot([r["threads"] for r in s_phys], [r["speedup"] for r in s_phys], "C0o-", lw=2.0, ms=7, label="Physical cores (P=1,2)")
    ax.plot([r["threads"] for r in s_smt], [r["speedup"] for r in s_smt], "C1s--", lw=1.5, ms=7, label="SMT / Hyper-Threads (P=3,4)")
    for r in strong:
        ax.annotate(f"E={r['efficiency']*100:.0f}%", (r["threads"], r["speedup"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(p_all)
    ax.set_ylim(0.5, 2.6)
    ax.set_title("Strong Scaling (800 x 320, 80 steps, two_pass)")
    ax.set_xlabel("OpenMP threads $P$")
    ax.set_ylabel("Speedup $S(P) = t_1 / t_P$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    # (b) Weak scaling
    ax = axes[0, 1]
    labels = [f"P={r['threads']} ({r['core_type']})\n{r['nx']}x{r['ny']}" for r in weak]
    effs = [r["weak_efficiency"] for r in weak]
    colors = ["C0" if r["core_type"] == "physical" else "C1" for r in weak]
    bars = ax.bar(labels, effs, color=colors, width=0.5)
    ax.axhline(1.0, color="k", ls="--", lw=1.1, label="Ideal $E_{\\mathrm{weak}}=1$")
    for b, e in zip(bars, effs):
        ax.text(b.get_x() + b.get_width() / 2.0, e + 0.03, f"{e*100:.1f}%", ha="center", fontsize=9)
    ax.set_ylim(0.0, 1.18)
    ax.set_title("Weak Scaling (Fixed 128k cells/thread, 60 steps)")
    ax.set_ylabel("Weak Efficiency $E_{\\mathrm{weak}}(P) = t_1 / t_P$")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    # (c) Grid sweep
    ax = axes[1, 0]
    ns = sorted({r["nx"] for r in sweep})
    t_p1 = [next(r["t_cells_max_mcells_s"] for r in sweep if r["nx"] == n and r["threads"] == 1) for n in ns]
    t_p2 = [next(r["t_cells_max_mcells_s"] for r in sweep if r["nx"] == n and r["threads"] == 2) for n in ns]
    ax.semilogx(ns, t_p1, "C0o-", lw=2.0, label="P = 1 core")
    ax.semilogx(ns, t_p2, "C2s-", lw=2.0, label="P = 2 physical cores")
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{n}x{n}" for n in ns])
    ax.set_title("Grid Sweep: Cell-Update Throughput vs Grid Size")
    ax.set_xlabel("Grid size $N \\times N$")
    ax.set_ylabel("Throughput $T_{\\mathrm{cells}}$ [Mcells/s]")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # (d) Effective bandwidth vs measured STREAM
    ax = axes[1, 1]
    stream_triad_p2 = next(r["triad_gb_s"] for r in bw if r["threads"] == 2)
    stream_copy_p2 = next(r["copy_gb_s"] for r in bw if r["threads"] == 2)
    b_labels = ["Solver P=1\n(two_pass)", "Solver P=2\n(physical)", "Solver P=4\n(SMT)", "STREAM Triad\n(P=2)", "STREAM Copy\n(P=2)"]
    b_vals = [
        next(r["b_eff_gb_s"] for r in strong if r["threads"] == 1),
        next(r["b_eff_gb_s"] for r in strong if r["threads"] == 2),
        next(r["b_eff_gb_s"] for r in strong if r["threads"] == 4),
        stream_triad_p2,
        stream_copy_p2,
    ]
    b_colors = ["C0", "C0", "C1", "C3", "C4"]
    bars = ax.bar(b_labels, b_vals, color=b_colors, width=0.55)
    for b, v in zip(bars, b_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.35, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.set_ylim(0.0, max(b_vals) * 1.18)
    ax.set_title("Effective Bandwidth (56 B/cell) vs Measured STREAM")
    ax.set_ylabel("Bandwidth [GB/s]")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"HPC Performance Study — {bench['metadata']['cpu_model']}", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "06_scaling_and_roofline.png")
    plt.close(fig)


def fig_07_kernel_optimization() -> None:
    print("Generating Figure 07: Kernel optimization comparison...")
    with (RESULTS / "kernel_optimization.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    kernels = ["gather", "gather_precomp", "two_pass", "two_pass_opt"]
    kernel_labels = {
        "gather": "Option B: gather\n(2x faces)",
        "gather_precomp": "Option B: gather\n+ precomp u,v",
        "two_pass": "Option A: two_pass\n(baseline)",
        "two_pass_opt": "Option A: two_pass_opt\n+ precomp + fused",
    }
    threads_list = [1, 2, 4]
    x = np.arange(len(kernels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    for idx, p in enumerate(threads_list):
        vals = []
        for k in kernels:
            match = [r for r in rows if r["kernel"] == k and int(r["threads"]) == p]
            vals.append(float(match[0]["t_cells_max_mcells_s"]) if match else 0.0)
        offset = (idx - 1) * width
        label = f"P={p} ({'physical' if p <= 2 else 'SMT'})"
        bars = ax.bar(x + offset, vals, width, label=label)
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2.0, v + 0.6, f"{v:.1f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([kernel_labels[k] for k in kernels])
    ax.set_ylabel("Throughput $T_{\\mathrm{cells}}$ [Mcells/s]")
    ax.set_title("Roofline-Guided Kernel Optimization (800 x 320, 60 steps, float64)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES / "07_kernel_optimization.png")
    plt.close(fig)


def fig_08_island_showcase_and_animation() -> None:
    print("Generating Figure 08 + Animation: 2-D dam break around C^1 island (MUSCL + SSP-RK2)...")
    out_dir = ROOT / "output" / "fig8_island"
    run_solver([
        str(ROOT / "configs" / "dam_break_island.cfg"),
        f"output_dir={out_dir}", "verbose=0",
    ], threads=2)

    snaps = sorted(out_dir.glob("snapshot_*.json"))
    metas, hs = [], []
    b_field = None
    for s in snaps:
        m, f = read_snapshot(s)
        metas.append(m)
        hs.append(f["h"])
        if b_field is None:
            b_field = f["b"]

    lx, ly = float(metas[0]["lx"]), float(metas[0]["ly"])
    nx, ny = int(metas[0]["nx"]), int(metas[0]["ny"])
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * (lx / nx), (np.arange(ny) + 0.5) * (ly / ny))

    # Multi-panel snapshot sequence
    target_times = [0.0, 0.4, 0.8, 1.2, 1.8, 2.5]
    chosen = [int(np.argmin([abs(m["time"] - tt) for m in metas])) for tt in target_times]

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 6.2), sharex=True, sharey=True)
    im = None
    for ax, idx in zip(axes.flat, chosen):
        im = ax.imshow(
            hs[idx], origin="lower", extent=[0.0, lx, 0.0, ly],
            cmap="viridis", vmin=0.0, vmax=1.0, aspect="equal",
        )
        ax.contour(X, Y, b_field, levels=[0.1, 0.3, 0.5, 0.7], colors="white", linewidths=0.9, alpha=0.85)
        ax.set_title(f"t = {metas[idx]['time']:.2f} s")
    for ax in axes[1, :]:
        ax.set_xlabel("x [m]")
    for ax in axes[:, 0]:
        ax.set_ylabel("y [m]")
    fig.subplots_adjust(right=0.91, top=0.90, hspace=0.22, wspace=0.08)
    cbar_ax = fig.add_axes([0.93, 0.15, 0.018, 0.70])
    fig.colorbar(im, cax=cbar_ax, label="Water depth h [m]")
    fig.suptitle("2-D Dam Break Impacting a $C^1$ Island Obstacle (MUSCL + SSP-RK2, 200x80)", fontsize=12)
    fig.savefig(FIGURES / "08_dam_break_island_snapshots.png")
    plt.close(fig)

    # Animated GIF
    fig_a, ax_a = plt.subplots(figsize=(8.0, 3.6))
    im_a = ax_a.imshow(
        hs[0], origin="lower", extent=[0.0, lx, 0.0, ly],
        cmap="viridis", vmin=0.0, vmax=1.0, aspect="equal",
    )
    ax_a.contour(X, Y, b_field, levels=[0.1, 0.3, 0.5, 0.7], colors="white", linewidths=1.0, alpha=0.85)
    fig_a.colorbar(im_a, ax=ax_a, label="Water depth h [m]")
    title_a = ax_a.set_title(f"2-D Dam Break vs $C^1$ Island — t = {metas[0]['time']:.2f} s")
    ax_a.set_xlabel("x [m]")
    ax_a.set_ylabel("y [m]")
    fig_a.tight_layout()

    def update(frame_idx: int):
        im_a.set_data(hs[frame_idx])
        title_a.set_text(f"2-D Dam Break vs $C^1$ Island (MUSCL+RK2) — t = {metas[frame_idx]['time']:.2f} s")
        return im_a, title_a

    anim = animation.FuncAnimation(fig_a, update, frames=len(hs), interval=90, blit=False)
    gif_path = FIGURES / "dam_break_island.gif"
    anim.save(gif_path, writer=animation.PillowWriter(fps=12))
    plt.close(fig_a)
    print(f"  Saved animation -> {gif_path} ({len(hs)} frames)")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig_01_stoker_ritter()
    fig_02_mass_and_symmetry()
    fig_03_lake_at_rest()
    fig_04_smooth_convergence()
    fig_05_cfl_instability()
    fig_06_scaling_and_roofline()
    fig_07_kernel_optimization()
    fig_08_island_showcase_and_animation()
    from build_html5_viewer import build_viewer
    build_viewer()
    print(f"\nAll presentation figures, animation, and HTML5 viewer regenerated in {FIGURES}/")


if __name__ == "__main__":
    main()
