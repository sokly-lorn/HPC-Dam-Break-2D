#!/usr/bin/env python3
"""Stage 4 verification: Bed topography and well-balanced lake-at-rest test."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_snapshot import read_snapshot

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "dam_break"


def run_case(args: list[str]) -> str:
    res = subprocess.run([str(BIN), *args], check=True, capture_output=True, text=True)
    return res.stdout


def main() -> None:
    print("=== Stage 4.1: Surface-piercing Lake-at-Rest (eta=0.5, B0=0.6, t=3.0 s) ===")
    for bed_scheme in ["hydrostatic", "centered"]:
        out_dir = ROOT / "output" / f"stage4_lake_{bed_scheme}"
        run_case([
            "init_case=lake_at_rest", "eta_0=0.5",
            "bed_profile=bump", "bump_amp=0.6", "bump_xc=5.0", "bump_yc=2.0", "bump_sigma=0.8",
            f"bed_scheme={bed_scheme}",
            "nx=80", "ny=32", "lx=10.0", "ly=4.0",
            "bc=wall", "cfl=0.45", "t_end=3.0", "output_interval=3.0",
            f"output_dir={out_dir}",
        ])
        meta0, f0 = read_snapshot(out_dir / "snapshot_0000.json")
        meta1, f1 = read_snapshot(out_dir / "snapshot_0001.json")
        max_hu = float(np.max(np.abs(f1["hu"])))
        max_hv = float(np.max(np.abs(f1["hv"])))
        max_dh = float(np.max(np.abs(f1["h"] - f0["h"])))
        m0 = float(np.sum(f0["h"]) * meta0["dx"] * meta0["dy"])
        m1 = float(np.sum(f1["h"]) * meta1["dx"] * meta1["dy"])
        rel_m = abs(m1 - m0) / m0
        print(
            f"  {bed_scheme:11s}: max|hu|={max_hu:.3e}, max|hv|={max_hv:.3e}, "
            f"max|dh|={max_dh:.3e}, rel_mass_err={rel_m:.3e}"
        )
        if bed_scheme == "hydrostatic":
            assert max_hu <= 1e-14 and max_hv <= 1e-14, f"Lake-at-rest failed: {max_hu}, {max_hv}"
            assert max_dh <= 1e-14, f"Depth drifted: {max_dh}"
            assert rel_m <= 1e-14, f"Mass drifted: {rel_m}"

    print("\n=== Stage 4.2: Dam break over Gaussian bump & C^1 island obstacle ===")
    for bed_profile, amp, sigma in [("bump", 0.2, 0.6), ("obstacle", 0.7, 0.9)]:
        out_dir = ROOT / "output" / f"stage4_dambreak_{bed_profile}"
        run_case([
            "init_case=dam_break", f"bed_profile={bed_profile}",
            f"bump_amp={amp}", "bump_xc=6.5", "bump_yc=2.0", f"bump_sigma={sigma}",
            "bed_scheme=hydrostatic",
            "nx=100", "ny=40", "lx=10.0", "ly=4.0",
            "x_dam=5.0", "h_left=1.0", "h_right=0.1",
            "bc=wall", "cfl=0.45", "t_end=1.0", "output_interval=1.0",
            f"output_dir={out_dir}",
        ])
        meta0, f0 = read_snapshot(out_dir / "snapshot_0000.json")
        meta1, f1 = read_snapshot(out_dir / "snapshot_0001.json")
        m0 = float(np.sum(f0["h"]) * meta0["dx"] * meta0["dy"])
        m1 = float(np.sum(f1["h"]) * meta1["dx"] * meta1["dy"])
        rel_m = abs(m1 - m0) / m0
        min_h = float(f1["h"].min())
        print(f"  {bed_profile:10s}: min(h)={min_h:.3e}, rel_mass_err={rel_m:.3e}, max(h)={f1['h'].max():.4f}")
        assert min_h >= -1e-12
        assert rel_m < 1e-12

    print("\nStage 4 verification: ALL PASSED")


if __name__ == "__main__":
    main()
