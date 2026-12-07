#!/usr/bin/env python3
"""Stage 8.3: Grid-convergence study on a smooth Gaussian water hump.

Compares first-order (euler) vs second-order (muscl_rk2) against a fine
N_ref = 1024 muscl_rk2 reference solution via exact cell-average block coarsening.
Saves raw table to results/convergence.csv and results/convergence.json.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_snapshot import read_snapshot

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "dam_break"
RESULTS = ROOT / "results"


def block_average(arr: np.ndarray, factor: int) -> np.ndarray:
    ny, nx = arr.shape
    assert ny % factor == 0 and nx % factor == 0
    return arr.reshape(ny // factor, factor, nx // factor, factor).mean(axis=(1, 3))


def run_hump(n: int, scheme: str, out_dir: Path, threads: int = 2) -> tuple[dict, np.ndarray]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_PLACES"] = "cores"
    env["OMP_PROC_BIND"] = "close"
    cfl = 0.40 if scheme == "muscl_rk2" else 0.45
    subprocess.run(
        [
            str(BIN),
            "init_case=gaussian_hump", "hump_amp=0.1", "hump_sigma=0.5",
            f"nx={n}", f"ny={n}", "lx=6.0", "ly=6.0",
            "bc=wall", "bed_profile=flat", "bed_scheme=hydrostatic",
            f"scheme={scheme}", f"cfl={cfl}",
            "t_end=0.3", "output_interval=0.3",
            f"output_dir={out_dir}", "verbose=0",
        ],
        env=env,
        check=True,
    )
    meta, fields = read_snapshot(out_dir / "snapshot_0001.json")
    return meta, fields["h"]


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    n_ref = 1024
    print(f"Running fine reference solution (N_ref={n_ref}, muscl_rk2, t=0.3 s)...")
    _, h_ref = run_hump(n_ref, "muscl_rk2", ROOT / "output" / f"stage8_ref_{n_ref}", threads=2)

    rows = []
    grids = [16, 32, 64, 128]
    for scheme in ["euler", "muscl_rk2"]:
        print(f"\n=== Smooth Gaussian Hump Convergence ({scheme}) ===")
        prev = None
        for n in grids:
            meta, h_num = run_hump(n, scheme, ROOT / "output" / f"stage8_{scheme}_{n}", threads=2)
            dx = float(meta["dx"])
            dy = float(meta["dy"])
            h_ref_coarse = block_average(h_ref, n_ref // n)
            err = h_num - h_ref_coarse
            l1 = float(np.sum(np.abs(err)) * dx * dy)
            l2 = float(np.sqrt(np.sum(err * err) * dx * dy))
            linf = float(np.max(np.abs(err)))

            p_l1 = float(np.log2(prev["l1"] / l1)) if prev else None
            p_l2 = float(np.log2(prev["l2"] / l2)) if prev else None
            p_linf = float(np.log2(prev["linf"] / linf)) if prev else None

            rec = {
                "scheme": scheme,
                "N": n,
                "dx": dx,
                "l1": l1,
                "l2": l2,
                "linf": linf,
                "p_l1": p_l1,
                "p_l2": p_l2,
                "p_linf": p_linf,
            }
            rows.append(rec)
            prev = rec
            p_str = (
                f"  p_L1={p_l1:.3f}, p_L2={p_l2:.3f}, p_Linf={p_linf:.3f}"
                if p_l1 is not None
                else ""
            )
            print(f"  N={n:3d}: L1={l1:.4e}, L2={l2:.4e}, Linf={linf:.4e}{p_str}")

    with (RESULTS / "convergence.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "convergence.json").write_text(
        json.dumps({"n_ref": n_ref, "t_end": 0.3, "rows": rows}, indent=2),
        encoding="utf-8",
    )

    # Verify first-order ~ 1 and second-order noticeably higher (~1.8-2.0 in L1/L2)
    e_128 = [r for r in rows if r["scheme"] == "euler" and r["N"] == 128][0]
    m_128 = [r for r in rows if r["scheme"] == "muscl_rk2" and r["N"] == 128][0]
    assert 0.8 <= e_128["p_l1"] <= 1.2, f"Unexpected 1st-order rate: {e_128['p_l1']}"
    assert m_128["p_l1"] >= 1.7 and m_128["p_l2"] >= 1.7, (
        f"MUSCL+RK2 did not achieve ~2nd order: L1={m_128['p_l1']}, L2={m_128['p_l2']}"
    )
    print("\nStage 8.3 convergence verification: PASSED")


if __name__ == "__main__":
    main()
