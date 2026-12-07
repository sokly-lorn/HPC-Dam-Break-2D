#!/usr/bin/env python3
"""Stage 5 verification: Bitwise equivalence across OpenMP thread counts & kernels."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "dam_break"


def run_omp(threads: int, kernel: str, bed: str, out_dir: Path) -> bytes:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_PLACES"] = "cores"
    env["OMP_PROC_BIND"] = "close"
    subprocess.run(
        [
            str(BIN),
            "nx=120", "ny=48", "lx=10.0", "ly=4.0",
            "x_dam=5.0", "h_left=1.0", "h_right=0.1",
            "bc=wall", f"bed_profile={bed}", "bump_amp=0.25",
            "cfl=0.45", "t_end=0.4", "output_interval=0.4",
            f"kernel={kernel}", f"output_dir={out_dir}", "verbose=0",
        ],
        env=env,
        check=True,
    )
    return (out_dir / "snapshot_0001.bin").read_bytes()


def main() -> None:
    for bed in ["flat", "bump"]:
        print(f"=== Stage 5: Bitwise OpenMP equivalence (bed={bed}) ===")
        ref = run_omp(1, "two_pass", bed, ROOT / "output" / f"stage5_{bed}_two_pass_t1")
        for kernel in ["two_pass", "gather", "gather_precomp"]:
            for threads in [1, 2, 4]:
                out_dir = ROOT / "output" / f"stage5_{bed}_{kernel}_t{threads}"
                data = run_omp(threads, kernel, bed, out_dir)
                identical = (data == ref)
                print(f"  kernel={kernel:14s}, threads={threads}: bitwise_identical={identical} ({len(data)} bytes)")
                assert identical, f"Mismatch for bed={bed}, kernel={kernel}, threads={threads}"

    print("\nStage 5 verification: ALL BITWISE IDENTICAL")


if __name__ == "__main__":
    main()
