#!/usr/bin/env python3
"""Read and plot binary + JSON snapshots written by the dam_break C++ solver.

Usage:
    .venv/bin/python scripts/plot_snapshot.py output/hello/snapshot_0000.json
    .venv/bin/python scripts/plot_snapshot.py output/hello/snapshot_0000.json --out figures/hello.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read_snapshot(meta_path: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Load JSON metadata and raw float64 binary fields (h, hu, hv, b).

    Returns (meta, fields), where each field has shape (ny, nx) in row-major order.
    """
    meta_path = Path(meta_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bin_path = meta_path.parent / meta["binary_file"]

    nx = int(meta["nx"])
    ny = int(meta["ny"])
    field_names = meta["fields"]
    raw = bin_path.read_bytes()

    expected_bytes = len(field_names) * nx * ny * 8
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Binary size mismatch in {bin_path}: got {len(raw)} bytes, expected {expected_bytes}"
        )

    all_data = np.frombuffer(raw, dtype="<f8").reshape(len(field_names), ny, nx)
    fields = {name: all_data[idx].copy() for idx, name in enumerate(field_names)}
    return meta, fields


def plot_snapshot(meta: dict, fields: dict[str, np.ndarray], out_path: Path) -> None:
    """Save a 2-panel figure: 2-D depth map and 1-D centerline slice."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nx, ny = int(meta["nx"]), int(meta["ny"])
    dx, dy = float(meta["dx"]), float(meta["dy"])
    h = fields["h"]
    x = (np.arange(nx) + 0.5) * dx
    mid_j = ny // 2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    im = ax1.imshow(
        h,
        origin="lower",
        extent=[0.0, float(meta["lx"]), 0.0, float(meta["ly"])],
        aspect="auto",
        cmap="viridis",
    )
    fig.colorbar(im, ax=ax1, label="h [m]")
    ax1.set_title(f"Water depth h(x, y) at t = {meta['time']:.3f} s")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")

    ax2.plot(x, h[mid_j], lw=2.0)
    ax2.set_title(f"Centerline slice h(x, y={(mid_j + 0.5) * dy:.2f} m)")
    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("h [m]")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Read and plot a dam_break snapshot.")
    parser.add_argument("metadata_json", help="Path to snapshot_XXXX.json")
    parser.add_argument("--out", default=None, help="Output PNG path (default: figures/<stem>.png)")
    args = parser.parse_args()

    meta, fields = read_snapshot(args.metadata_json)
    h = fields["h"]
    mass = float(np.sum(h) * float(meta["dx"]) * float(meta["dy"]))
    print(
        f"Loaded {args.metadata_json}: grid={meta['nx']}x{meta['ny']}, "
        f"t={meta['time']} s, step={meta['step']}, bc={meta['bc']}, "
        f"bed={meta['bed_profile']}, git={meta['git_commit']}"
    )
    print(f"  h min={h.min():.6g} m, max={h.max():.6g} m, total mass={mass:.12g} m^3")

    stem = Path(args.metadata_json).stem
    out_path = Path(args.out) if args.out else Path("figures") / f"{stem}.png"
    plot_snapshot(meta, fields, out_path)
    print(f"  saved plot -> {out_path}")


if __name__ == "__main__":
    main()
