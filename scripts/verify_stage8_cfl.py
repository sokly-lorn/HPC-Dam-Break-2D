#!/usr/bin/env python3
"""Stage 8.4: CFL instability sweep on square cells (dx = dy = 0.1 m).

Sweeps C = 0.3, 0.4, ..., 1.3 for:
  1. Quasi-1-D y-uniform dam break (survives up to C ~ 1.0)
  2. 2-D radial dam break (blows up earlier, with h < 0 first along the diagonals)

Saves raw table to results/cfl_sweep.csv and saves the diagonal blow-up snapshot
at the first unstable radial CFL under output/stage8_cfl_blowup/.
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "dam_break"
RESULTS = ROOT / "results"


def run_cfl_case(case_name: str, cfl: float, save_dir: Path | None = None) -> dict:
    if case_name == "quasi_1d":
        args = [
            "init_case=dam_break", "nx=60", "ny=20", "lx=6.0", "ly=2.0",
            "x_dam=3.0", "h_left=1.0", "h_right=0.1",
        ]
    else:
        args = [
            "init_case=radial_column", "nx=60", "ny=60", "lx=6.0", "ly=6.0",
            "col_radius=1.0", "h_left=1.0", "h_right=0.1",
        ]

    extra = [
        "bc=wall", "bed_profile=flat", "bed_scheme=hydrostatic",
        "scheme=euler", f"cfl={cfl:.1f}", "t_end=0.5",
        "output_interval=0.0", "verbose=2",
    ]
    if save_dir is not None:
        extra.extend(["write_output=1", f"output_dir={save_dir}"])
    else:
        extra.append("write_output=0")

    proc = subprocess.run([str(BIN), *args, *extra], capture_output=True, text=True)
    rec = json.loads(proc.stdout.strip().splitlines()[-1])
    return {
        "case": case_name,
        "cfl": round(cfl, 2),
        "stable": not rec["unstable"],
        "steps": rec["steps"],
        "final_time": rec["final_time"],
        "min_h": rec["min_h"],
        "exit_code": proc.returncode,
        "error": proc.stderr.strip(),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    cfl_values = [round(0.3 + 0.1 * k, 1) for k in range(11)]
    rows = []
    saved_blowup = False

    for case_name in ["quasi_1d", "radial_2d"]:
        print(f"\n=== Stage 8.4: CFL Sweep ({case_name}, dx=dy=0.1 m) ===")
        for c in cfl_values:
            row = run_cfl_case(case_name, c)
            rows.append(row)
            status = "STABLE" if row["stable"] else f"UNSTABLE at step {row['steps']} (min_h={row['min_h']:.3e})"
            print(f"  C={c:3.1f}: {status}")
            if case_name == "radial_2d" and not row["stable"] and not saved_blowup:
                out_dir = ROOT / "output" / "stage8_cfl_blowup"
                run_cfl_case(case_name, c, save_dir=out_dir)
                (RESULTS / "cfl_blowup_meta.json").write_text(
                    json.dumps({"cfl": c, "output_dir": str(out_dir.relative_to(ROOT)), "row": row}, indent=2),
                    encoding="utf-8",
                )
                saved_blowup = True
                print(f"    -> saved blow-up snapshot to {out_dir}")

    with (RESULTS / "cfl_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    q1d_max_stable = max(r["cfl"] for r in rows if r["case"] == "quasi_1d" and r["stable"])
    r2d_max_stable = max(r["cfl"] for r in rows if r["case"] == "radial_2d" and r["stable"])
    print(f"\nMax stable CFL: quasi-1D = {q1d_max_stable:.1f}, radial 2-D = {r2d_max_stable:.1f}")
    assert r2d_max_stable < q1d_max_stable, "Expected radial 2-D to blow up at smaller CFL than quasi-1-D"
    print("Stage 8.4 CFL sweep verification: PASSED")


if __name__ == "__main__":
    main()
