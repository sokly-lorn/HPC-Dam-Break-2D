#!/usr/bin/env python3
"""Stage 1 & Stage 2 verification: Stoker (wet) & Ritter (dry) 1-D dam-break checks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exact_solutions import ritter_exact, stoker_exact, stoker_middle_state
from plot_snapshot import read_snapshot

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "dam_break"


def run_case(extra_args: list[str]) -> str:
    cmd = [str(BIN), *extra_args]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return res.stdout


def main() -> None:
    h_m, u_m, S = stoker_middle_state(1.0, 0.1, 9.81)
    print(f"Stoker reference middle state: h_m={h_m:.6f} m, u_m={u_m:.6f} m/s, S={S:.6f} m/s")

    print("\n=== Stage 1: Wet-bed 1-D Dam Break (Stoker, t=0.5 s) ===")
    prev_l1 = None
    for nx in [100, 200, 400, 800]:
        out_dir = ROOT / "output" / f"stage1_stoker_{nx}"
        run_case([
            f"nx={nx}", "ny=1", "lx=10.0", "ly=1.0",
            "x_dam=5.0", "h_left=1.0", "h_right=0.1",
            "bc=wall", "bed_profile=flat", "cfl=0.45",
            "t_end=0.5", "output_interval=0.5",
            f"output_dir={out_dir}",
        ])
        meta0, f0 = read_snapshot(out_dir / "snapshot_0000.json")
        meta1, f1 = read_snapshot(out_dir / "snapshot_0001.json")
        dx = float(meta1["dx"])
        x = (np.arange(nx) + 0.5) * dx
        h_num = f1["h"][0]
        h_ex, _ = stoker_exact(x, float(meta1["time"]))
        l1 = float(np.sum(np.abs(h_num - h_ex)) * dx)
        m0 = float(np.sum(f0["h"]) * dx * float(meta0["dy"]))
        m1 = float(np.sum(f1["h"]) * dx * float(meta1["dy"]))
        rel_m = abs(m1 - m0) / m0
        rate_str = f"  order={np.log2(prev_l1 / l1):.3f}" if prev_l1 is not None else ""
        print(f"  nx={nx:4d}: L1={l1:.6e}{rate_str}, rel_mass_err={rel_m:.3e}, min(h)={h_num.min():.6f}")
        assert rel_m < 1e-13, f"Mass conservation violated: {rel_m}"
        if prev_l1 is not None:
            assert l1 < prev_l1, f"L1 error did not decrease: {l1} >= {prev_l1}"
        prev_l1 = l1

    print("\n=== Stage 2: Dry-bed 1-D Dam Break (Ritter, t=0.5 s) ===")
    c_L = np.sqrt(9.81 * 1.0)
    exact_front = 5.0 + 2.0 * c_L * 0.5
    prev_l1 = None
    for nx in [100, 200, 400, 800]:
        out_dir = ROOT / "output" / f"stage2_ritter_{nx}"
        run_case([
            f"nx={nx}", "ny=1", "lx=10.0", "ly=1.0",
            "x_dam=5.0", "h_left=1.0", "h_right=0.0",
            "bc=wall", "bed_profile=flat", "cfl=0.45",
            "t_end=0.5", "output_interval=0.5",
            f"output_dir={out_dir}",
        ])
        meta0, f0 = read_snapshot(out_dir / "snapshot_0000.json")
        meta1, f1 = read_snapshot(out_dir / "snapshot_0001.json")
        dx = float(meta1["dx"])
        x = (np.arange(nx) + 0.5) * dx
        h_num = f1["h"][0]
        h_ex, _ = ritter_exact(x, float(meta1["time"]))
        l1 = float(np.sum(np.abs(h_num - h_ex)) * dx)
        m0 = float(np.sum(f0["h"]) * dx * float(meta0["dy"]))
        m1 = float(np.sum(f1["h"]) * dx * float(meta1["dy"]))
        rel_m = abs(m1 - m0) / m0
        wet_idx = np.where(h_num > 1e-3)[0]
        num_front = float(x[wet_idx[-1]])
        assert np.all(np.isfinite(h_num)), "NaN/Inf in Ritter!"
        assert h_num.min() >= -1e-12, f"Negative depth in Ritter: {h_num.min()}"
        assert rel_m < 1e-13, f"Mass drift in Ritter: {rel_m}"
        rate_str = f"  order={np.log2(prev_l1 / l1):.3f}" if prev_l1 is not None else ""
        print(
            f"  nx={nx:4d}: L1={l1:.6e}{rate_str}, rel_mass_err={rel_m:.3e}, "
            f"min(h)={h_num.min():.3e}, front(h>1e-3)={num_front:.3f} m (exact={exact_front:.3f} m)"
        )
        prev_l1 = l1

    print("\nStage 1 & Stage 2 verification: ALL PASSED")


if __name__ == "__main__":
    main()
