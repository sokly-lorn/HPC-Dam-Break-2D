#!/usr/bin/env python3
"""Stage 3 verification: Serial 2-D solver checks.

Checks:
1. Quasi-1-D invariance: 2-D y-uniform dam break reproduces 1-D h(x) identically and hv == 0.
2. Mirror symmetry: central circular water column symmetric about x = Lx/2 and y = Ly/2 to ~1e-14.
3. Mass conservation: closed basin relative mass error < 1e-12.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_snapshot import read_snapshot

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "dam_break"


def run_case(args: list[str]) -> None:
    subprocess.run([str(BIN), *args], check=True, capture_output=True, text=True)


def main() -> None:
    print("=== Stage 3.1: 2-D y-uniform dam break vs 1-D ===")
    out_1d = ROOT / "output" / "stage3_1d"
    out_2d = ROOT / "output" / "stage3_2d"
    run_case([
        "nx=100", "ny=1", "lx=10.0", "ly=4.0",
        "x_dam=5.0", "h_left=1.0", "h_right=0.1",
        "bc=wall", "bed_profile=flat", "cfl=0.45",
        "t_end=0.5", "output_interval=0.5", f"output_dir={out_1d}",
    ])
    run_case([
        "nx=100", "ny=40", "lx=10.0", "ly=4.0",
        "x_dam=5.0", "h_left=1.0", "h_right=0.1",
        "bc=wall", "bed_profile=flat", "cfl=0.45",
        "t_end=0.5", "output_interval=0.5", f"output_dir={out_2d}",
    ])
    _, f1d = read_snapshot(out_1d / "snapshot_0001.json")
    _, f2d = read_snapshot(out_2d / "snapshot_0001.json")

    max_diff_1d_2d = float(np.max(np.abs(f2d["h"] - f1d["h"][0:1, :])))
    max_abs_hv = float(np.max(np.abs(f2d["hv"])))
    print(f"  max |h_2D(i,j) - h_1D(i)| = {max_diff_1d_2d:.3e}")
    print(f"  max |hv_2D|               = {max_abs_hv:.3e}")
    assert max_diff_1d_2d < 1e-13, f"2-D does not match 1-D: {max_diff_1d_2d}"
    assert max_abs_hv == 0.0, f"Non-zero hv in y-uniform dam break: {max_abs_hv}"

    print("\n=== Stage 3.2: Mirror symmetry & closed-basin mass (radial column) ===")
    out_sym = ROOT / "output" / "stage3_sym"
    run_case([
        "init_case=radial_column", "nx=80", "ny=80", "lx=4.0", "ly=4.0",
        "col_radius=0.8", "h_left=1.0", "h_right=0.1",
        "bc=wall", "bed_profile=flat", "cfl=0.45",
        "t_end=0.6", "output_interval=0.2", f"output_dir={out_sym}",
    ])
    meta0, f0 = read_snapshot(out_sym / "snapshot_0000.json")
    dx, dy = float(meta0["dx"]), float(meta0["dy"])
    m0 = float(np.sum(f0["h"]) * dx * dy)

    for snap in sorted(out_sym.glob("snapshot_*.json")):
        m, f = read_snapshot(snap)
        h = f["h"]
        eps_sym_x = float(np.sum(np.abs(h - h[:, ::-1])) / np.sum(np.abs(h)))
        eps_sym_y = float(np.sum(np.abs(h - h[::-1, :])) / np.sum(np.abs(h)))
        mt = float(np.sum(h) * dx * dy)
        eps_m = abs(mt - m0) / m0
        print(
            f"  t={m['time']:.2f} s: eps_sym_x={eps_sym_x:.3e}, "
            f"eps_sym_y={eps_sym_y:.3e}, eps_mass={eps_m:.3e}"
        )
        assert eps_sym_x < 1e-14, f"x-symmetry broken: {eps_sym_x}"
        assert eps_sym_y < 1e-14, f"y-symmetry broken: {eps_sym_y}"
        assert eps_m < 1e-12, f"Mass conservation violated: {eps_m}"

    print("\nStage 3 verification: ALL PASSED")


if __name__ == "__main__":
    main()
