#!/usr/bin/env python3
"""Build a self-contained interactive HTML5 viewer for the 2-D island dam-break simulation.

Generates figures/island_viewer.html with zero external dependencies (works offline in
any browser). Includes Play/Pause, time slider, keyboard stepping, speed control,
depth vs. free-surface toggle, mouse hover probe, and click-to-move 1-D slice plot.

Usage:
    .venv/bin/python scripts/build_html5_viewer.py
"""

from __future__ import annotations

import base64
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
FIGURES = ROOT / "figures"

# 16-stop Viridis lookup table interpolated to 256 RGB entries in JS
VIRIDIS_STOPS = [
    [68, 1, 84], [72, 24, 106], [71, 45, 123], [63, 66, 135],
    [54, 86, 141], [45, 105, 142], [38, 123, 142], [32, 140, 141],
    [31, 158, 137], [46, 175, 128], [74, 193, 110], [112, 207, 87],
    [157, 217, 59], [202, 225, 31], [234, 229, 26], [253, 231, 37],
]


def ensure_island_snapshots(out_dir: Path) -> list[Path]:
    snaps = sorted(out_dir.glob("snapshot_*.json"))
    if snaps:
        return snaps
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["OMP_PLACES"] = "cores"
    env["OMP_PROC_BIND"] = "close"
    subprocess.run(
        [str(BIN), str(ROOT / "configs" / "dam_break_island.cfg"), f"output_dir={out_dir}", "verbose=0"],
        env=env,
        check=True,
        capture_output=True,
    )
    return sorted(out_dir.glob("snapshot_*.json"))


def quantize_b64(arr: np.ndarray, vmax: float) -> str:
    q = np.clip(np.round(arr / vmax * 255.0), 0, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def build_viewer(out_html: Path | None = None) -> Path:
    snap_dir = ROOT / "output" / "fig8_island"
    snaps = ensure_island_snapshots(snap_dir)

    meta0, f0 = read_snapshot(snaps[0])
    nx, ny = int(meta0["nx"]), int(meta0["ny"])
    lx, ly = float(meta0["lx"]), float(meta0["ly"])
    dx, dy = float(meta0["dx"]), float(meta0["dy"])
    b = f0["b"]

    h_max_global = 1.05
    b_max_global = max(float(b.max()), 1.0)

    frames_payload = []
    for s in snaps:
        m, f = read_snapshot(s)
        h = f["h"]
        frames_payload.append({
            "t": round(float(m["time"]), 4),
            "step": int(m["step"]),
            "h_min": float(h.min()),
            "h_max": float(h.max()),
            "mass": float(np.sum(h) * dx * dy),
            "h_b64": quantize_b64(h, h_max_global),
        })

    payload = {
        "nx": nx,
        "ny": ny,
        "lx": lx,
        "ly": ly,
        "dx": dx,
        "dy": dy,
        "h_scale": h_max_global,
        "b_scale": b_max_global,
        "b_b64": quantize_b64(b, b_max_global),
        "bc": meta0["bc"],
        "bed_profile": meta0["bed_profile"],
        "cfl": meta0["cfl"],
        "viridis": VIRIDIS_STOPS,
        "frames": frames_payload,
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>2-D Dam Break Around C¹ Island — Interactive HTML5 Viewer</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    margin: 0; padding: 20px; background: #0f172a; color: #e2e8f0;
  }}
  .container {{ max-width: 1080px; margin: 0 auto; }}
  h1 {{ margin: 0 0 4px 0; font-size: 22px; color: #f8fafc; }}
  .subtitle {{ margin: 0 0 16px 0; font-size: 13px; color: #94a3b8; }}
  .panel {{
    background: #1e293b; border: 1px solid #334155; border-radius: 10px;
    padding: 16px; margin-bottom: 14px;
  }}
  .controls {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 12px;
  }}
  button, select {{
    background: #3b82f6; color: white; border: none; border-radius: 6px;
    padding: 7px 13px; font-size: 13px; cursor: pointer; font-weight: 600;
  }}
  button.secondary {{ background: #334155; color: #e2e8f0; }}
  button:hover {{ filter: brightness(1.12); }}
  select {{ background: #334155; color: #e2e8f0; }}
  input[type="range"] {{ flex: 1; min-width: 180px; accent-color: #3b82f6; }}
  .stats {{
    display: flex; flex-wrap: wrap; gap: 18px; font-size: 13px; color: #cbd5e1;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .stats span strong {{ color: #38bdf8; }}
  .canvas-row {{ display: flex; gap: 14px; align-items: stretch; }}
  .map-wrap {{ flex: 1; position: relative; }}
  canvas {{ display: block; width: 100%; border-radius: 6px; background: #020617; }}
  #mapCanvas {{ cursor: crosshair; image-rendering: pixelated; }}
  .colorbar-wrap {{
    width: 58px; display: flex; flex-direction: column; align-items: center;
    font-size: 11px; color: #94a3b8;
  }}
  #cbCanvas {{ width: 18px; height: 100%; border-radius: 4px; }}
  .probe {{
    margin-top: 8px; font-size: 12.5px; color: #94a3b8;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .slice-title {{ font-size: 13px; color: #cbd5e1; margin: 0 0 8px 0; }}
</style>
</head>
<body>
<div class="container">
  <h1>2-D Dam Break Impacting a C¹ Island Obstacle</h1>
  <p class="subtitle">
    MUSCL (minmod) + SSP-RK2 + Audusse Hydrostatic Reconstruction &bull;
    Grid {nx}&times;{ny} on [0, {lx}]&times;[0, {ly}] m &bull;
    Click the 2-D map to move the 1-D slice &bull; Space = Play/Pause, &larr;/&rarr; = Step
  </p>

  <div class="panel">
    <div class="controls">
      <button id="playBtn">Play</button>
      <button id="prevBtn" class="secondary">&larr; Prev</button>
      <button id="nextBtn" class="secondary">Next &rarr;</button>
      <input id="slider" type="range" min="0" max="{len(frames_payload) - 1}" value="0">
      <label style="font-size:13px;">Speed:
        <select id="speedSel">
          <option value="180">0.5x</option>
          <option value="90" selected>1x</option>
          <option value="45">2x</option>
        </select>
      </label>
      <label style="font-size:13px;">Field:
        <select id="fieldSel">
          <option value="h" selected>Water depth h [m]</option>
          <option value="eta">Free surface &eta; = h + b [m]</option>
        </select>
      </label>
    </div>
    <div class="stats">
      <span>t = <strong id="statT">0.00 s</strong></span>
      <span>step = <strong id="statStep">0</strong></span>
      <span>min(h) = <strong id="statHmin">0.000 m</strong></span>
      <span>max(h) = <strong id="statHmax">1.000 m</strong></span>
      <span>mass = <strong id="statMass">0.000 m³</strong></span>
    </div>
  </div>

  <div class="panel">
    <div class="canvas-row">
      <div class="map-wrap">
        <canvas id="mapCanvas" width="800" height="320"></canvas>
      </div>
      <div class="colorbar-wrap">
        <span id="cbMax">1.05 m</span>
        <canvas id="cbCanvas" width="18" height="260"></canvas>
        <span>0.00 m</span>
      </div>
    </div>
    <div class="probe" id="probeText">Hover over the 2-D basin to inspect (x, y, h, b, &eta;). Click to move the 1-D cross-section line.</div>
  </div>

  <div class="panel">
    <p class="slice-title" id="sliceTitle">1-D Cross-Section at y = 2.00 m (white dashed line above)</p>
    <canvas id="sliceCanvas" width="960" height="210"></canvas>
  </div>
</div>

<script>
const DATA = {json.dumps(payload, separators=(",", ":"))};

function decodeB64(b64) {{
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}}

// Build 256-entry Viridis RGBA lookup table
const LUT = new Uint8ClampedArray(256 * 4);
for (let i = 0; i < 256; i++) {{
  const pos = (i / 255) * (DATA.viridis.length - 1);
  const lo = Math.floor(pos), hi = Math.min(lo + 1, DATA.viridis.length - 1);
  const t = pos - lo;
  LUT[4*i + 0] = Math.round(DATA.viridis[lo][0] * (1 - t) + DATA.viridis[hi][0] * t);
  LUT[4*i + 1] = Math.round(DATA.viridis[lo][1] * (1 - t) + DATA.viridis[hi][1] * t);
  LUT[4*i + 2] = Math.round(DATA.viridis[lo][2] * (1 - t) + DATA.viridis[hi][2] * t);
  LUT[4*i + 3] = 255;
}}

const bBytes = decodeB64(DATA.b_b64);
const hFrames = DATA.frames.map(f => decodeB64(f.h_b64));

const mapCanvas = document.getElementById("mapCanvas");
const mapCtx = mapCanvas.getContext("2d");
const offCanvas = document.createElement("canvas");
offCanvas.width = DATA.nx;
offCanvas.height = DATA.ny;
const offCtx = offCanvas.getContext("2d");
const imgData = offCtx.createImageData(DATA.nx, DATA.ny);

const sliceCanvas = document.getElementById("sliceCanvas");
const sliceCtx = sliceCanvas.getContext("2d");

// Draw colorbar once
const cbCanvas = document.getElementById("cbCanvas");
const cbCtx = cbCanvas.getContext("2d");
for (let y = 0; y < cbCanvas.height; y++) {{
  const idx = Math.round((1 - y / (cbCanvas.height - 1)) * 255);
  cbCtx.fillStyle = `rgb(${{LUT[4*idx]}},${{LUT[4*idx+1]}},${{LUT[4*idx+2]}})`;
  cbCtx.fillRect(0, y, cbCanvas.width, 1);
}}

let curFrame = 0;
let sliceJ = Math.floor(DATA.ny / 2);
let playing = false;
let timer = null;

function valH(frameIdx, i, j) {{
  return hFrames[frameIdx][j * DATA.nx + i] / 255.0 * DATA.h_scale;
}}
function valB(i, j) {{
  return bBytes[j * DATA.nx + i] / 255.0 * DATA.b_scale;
}}

function drawContours() {{
  const levels = [0.1, 0.3, 0.5, 0.7];
  const sx = mapCanvas.width / DATA.nx;
  const sy = mapCanvas.height / DATA.ny;
  mapCtx.strokeStyle = "rgba(255,255,255,0.75)";
  mapCtx.lineWidth = 1.2;
  for (const lvl of levels) {{
    mapCtx.beginPath();
    for (let j = 0; j < DATA.ny - 1; j++) {{
      for (let i = 0; i < DATA.nx - 1; i++) {{
        const b00 = valB(i, j), b10 = valB(i + 1, j), b01 = valB(i, j + 1);
        const py = mapCanvas.height - (j + 0.5) * sy;
        const px = (i + 0.5) * sx;
        if ((b00 < lvl) !== (b10 < lvl)) {{
          mapCtx.moveTo(px + 0.5 * sx, py - 0.5 * sy);
          mapCtx.lineTo(px + 0.5 * sx, py + 0.5 * sy);
        }}
        if ((b00 < lvl) !== (b01 < lvl)) {{
          mapCtx.moveTo(px - 0.5 * sx, py - 0.5 * sy);
          mapCtx.lineTo(px + 0.5 * sx, py - 0.5 * sy);
        }}
      }}
    }}
    mapCtx.stroke();
  }}
}}

function render() {{
  const mode = document.getElementById("fieldSel").value;
  const frame = DATA.frames[curFrame];
  const hArr = hFrames[curFrame];
  const vmax = (mode === "eta") ? 1.15 : DATA.h_scale;
  document.getElementById("cbMax").textContent = vmax.toFixed(2) + " m";

  for (let j = 0; j < DATA.ny; j++) {{
    const dstRow = (DATA.ny - 1 - j) * DATA.nx;
    const srcRow = j * DATA.nx;
    for (let i = 0; i < DATA.nx; i++) {{
      const h = hArr[srcRow + i] / 255.0 * DATA.h_scale;
      const b = bBytes[srcRow + i] / 255.0 * DATA.b_scale;
      const v = (mode === "eta") ? (h + b) : h;
      const cIdx = Math.max(0, Math.min(255, Math.round((v / vmax) * 255)));
      const p = 4 * (dstRow + i);
      imgData.data[p + 0] = LUT[4*cIdx + 0];
      imgData.data[p + 1] = LUT[4*cIdx + 1];
      imgData.data[p + 2] = LUT[4*cIdx + 2];
      imgData.data[p + 3] = 255;
    }}
  }}
  offCtx.putImageData(imgData, 0, 0);
  mapCtx.imageSmoothingEnabled = false;
  mapCtx.drawImage(offCanvas, 0, 0, mapCanvas.width, mapCanvas.height);
  drawContours();

  // Draw dashed slice line
  const sliceYpx = mapCanvas.height * (1 - (sliceJ + 0.5) / DATA.ny);
  mapCtx.save();
  mapCtx.strokeStyle = "rgba(248,250,252,0.85)";
  mapCtx.setLineDash([6, 4]);
  mapCtx.lineWidth = 1.5;
  mapCtx.beginPath();
  mapCtx.moveTo(0, sliceYpx);
  mapCtx.lineTo(mapCanvas.width, sliceYpx);
  mapCtx.stroke();
  mapCtx.restore();

  // Stats
  document.getElementById("statT").textContent = frame.t.toFixed(2) + " s";
  document.getElementById("statStep").textContent = frame.step;
  document.getElementById("statHmin").textContent = frame.h_min.toFixed(4) + " m";
  document.getElementById("statHmax").textContent = frame.h_max.toFixed(4) + " m";
  document.getElementById("statMass").textContent = frame.mass.toFixed(4) + " m³";
  document.getElementById("slider").value = curFrame;

  renderSlice();
}}

function renderSlice() {{
  const W = sliceCanvas.width, H = sliceCanvas.height;
  const padL = 48, padR = 16, padT = 16, padB = 28;
  const pw = W - padL - padR, ph = H - padT - padB;
  const yMax = 1.15;
  const yCoord = (sliceJ + 0.5) * DATA.dy;
  document.getElementById("sliceTitle").textContent =
    `1-D Cross-Section at y = ${{yCoord.toFixed(2)}} m (brown = bed b(x), blue = water η = h + b)`;

  sliceCtx.fillStyle = "#020617";
  sliceCtx.fillRect(0, 0, W, H);

  // Grid lines
  sliceCtx.strokeStyle = "#1e293b";
  sliceCtx.lineWidth = 1;
  sliceCtx.font = "11px monospace";
  sliceCtx.fillStyle = "#94a3b8";
  for (let v = 0; v <= 1.01; v += 0.25) {{
    const py = padT + ph * (1 - v / yMax);
    sliceCtx.beginPath(); sliceCtx.moveTo(padL, py); sliceCtx.lineTo(W - padR, py); sliceCtx.stroke();
    sliceCtx.fillText(v.toFixed(2) + "m", 4, py + 4);
  }}
  for (let x = 0; x <= DATA.lx; x += 2) {{
    const px = padL + (x / DATA.lx) * pw;
    sliceCtx.fillText(x + "m", px - 8, H - 8);
  }}

  const xPx = i => padL + ((i + 0.5) / DATA.nx) * pw;
  const yPx = v => padT + ph * (1 - Math.min(v, yMax) / yMax);

  // Fill water polygon between eta and b
  sliceCtx.beginPath();
  for (let i = 0; i < DATA.nx; i++) {{
    const eta = valH(curFrame, i, sliceJ) + valB(i, sliceJ);
    if (i === 0) sliceCtx.moveTo(xPx(i), yPx(eta)); else sliceCtx.lineTo(xPx(i), yPx(eta));
  }}
  for (let i = DATA.nx - 1; i >= 0; i--) {{
    sliceCtx.lineTo(xPx(i), yPx(valB(i, sliceJ)));
  }}
  sliceCtx.closePath();
  sliceCtx.fillStyle = "rgba(56, 189, 248, 0.45)";
  sliceCtx.fill();

  // Fill bed polygon
  sliceCtx.beginPath();
  sliceCtx.moveTo(xPx(0), yPx(0));
  for (let i = 0; i < DATA.nx; i++) sliceCtx.lineTo(xPx(i), yPx(valB(i, sliceJ)));
  sliceCtx.lineTo(xPx(DATA.nx - 1), yPx(0));
  sliceCtx.closePath();
  sliceCtx.fillStyle = "#926c45";
  sliceCtx.fill();

  // Free surface stroke
  sliceCtx.beginPath();
  for (let i = 0; i < DATA.nx; i++) {{
    const eta = valH(curFrame, i, sliceJ) + valB(i, sliceJ);
    if (i === 0) sliceCtx.moveTo(xPx(i), yPx(eta)); else sliceCtx.lineTo(xPx(i), yPx(eta));
  }}
  sliceCtx.strokeStyle = "#38bdf8";
  sliceCtx.lineWidth = 2;
  sliceCtx.stroke();
}}

function setPlaying(state) {{
  playing = state;
  document.getElementById("playBtn").textContent = playing ? "Pause" : "Play";
  if (timer) {{ clearInterval(timer); timer = null; }}
  if (playing) {{
    const ms = parseInt(document.getElementById("speedSel").value, 10);
    timer = setInterval(() => {{
      curFrame = (curFrame + 1) % DATA.frames.length;
      render();
    }}, ms);
  }}
}}

document.getElementById("playBtn").addEventListener("click", () => setPlaying(!playing));
document.getElementById("prevBtn").addEventListener("click", () => {{
  setPlaying(false);
  curFrame = (curFrame - 1 + DATA.frames.length) % DATA.frames.length;
  render();
}});
document.getElementById("nextBtn").addEventListener("click", () => {{
  setPlaying(false);
  curFrame = (curFrame + 1) % DATA.frames.length;
  render();
}});
document.getElementById("slider").addEventListener("input", e => {{
  setPlaying(false);
  curFrame = parseInt(e.target.value, 10);
  render();
}});
document.getElementById("speedSel").addEventListener("change", () => {{ if (playing) setPlaying(true); }});
document.getElementById("fieldSel").addEventListener("change", render);

mapCanvas.addEventListener("mousemove", e => {{
  const rect = mapCanvas.getBoundingClientRect();
  const i = Math.max(0, Math.min(DATA.nx - 1, Math.floor(((e.clientX - rect.left) / rect.width) * DATA.nx)));
  const j = Math.max(0, Math.min(DATA.ny - 1, Math.floor((1 - (e.clientY - rect.top) / rect.height) * DATA.ny)));
  const h = valH(curFrame, i, j), b = valB(i, j);
  document.getElementById("probeText").textContent =
    `Probe: x = ${{((i + 0.5) * DATA.dx).toFixed(2)}} m, y = ${{((j + 0.5) * DATA.dy).toFixed(2)}} m | ` +
    `h = ${{h.toFixed(3)}} m, b = ${{b.toFixed(3)}} m, η = ${{(h + b).toFixed(3)}} m`;
}});

mapCanvas.addEventListener("click", e => {{
  const rect = mapCanvas.getBoundingClientRect();
  sliceJ = Math.max(0, Math.min(DATA.ny - 1, Math.floor((1 - (e.clientY - rect.top) / rect.height) * DATA.ny)));
  render();
}});

window.addEventListener("keydown", e => {{
  if (e.code === "Space") {{ e.preventDefault(); setPlaying(!playing); }}
  else if (e.code === "ArrowRight") {{ setPlaying(false); curFrame = (curFrame + 1) % DATA.frames.length; render(); }}
  else if (e.code === "ArrowLeft") {{ setPlaying(false); curFrame = (curFrame - 1 + DATA.frames.length) % DATA.frames.length; render(); }}
}});

render();
</script>
</body>
</html>
"""

    FIGURES.mkdir(parents=True, exist_ok=True)
    dest = out_html if out_html is not None else (FIGURES / "island_viewer.html")
    dest.write_text(html, encoding="utf-8")
    print(f"Built self-contained HTML5 viewer -> {dest} ({dest.stat().st_size / 1024:.1f} KB, {len(frames_payload)} frames)")
    return dest


if __name__ == "__main__":
    build_viewer()
