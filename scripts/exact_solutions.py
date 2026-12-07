"""Exact 1-D analytical solutions for the flat-bed dam-break problem.

- Wet downstream (h_R > 0): Stoker (1957) solution (rarefaction + middle state + shock).
- Dry downstream (h_R = 0): Ritter (1892) solution (single rarefaction with front at 2*sqrt(g*h_L)).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def ritter_exact(
    x: np.ndarray,
    t: float,
    x_dam: float = 5.0,
    h_left: float = 1.0,
    g: float = 9.81,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (h, u) arrays for the dry-bed Ritter dam break at time t > 0."""
    c_L = np.sqrt(g * h_left)
    xi = (x - x_dam) / t
    h = np.zeros_like(x, dtype=np.float64)
    u = np.zeros_like(x, dtype=np.float64)

    left_mask = xi < -c_L
    fan_mask = (xi >= -c_L) & (xi < 2.0 * c_L)

    h[left_mask] = h_left
    u[left_mask] = 0.0

    h[fan_mask] = (2.0 * c_L - xi[fan_mask]) ** 2 / (9.0 * g)
    u[fan_mask] = (2.0 / 3.0) * (c_L + xi[fan_mask])
    return h, u


def stoker_middle_state(
    h_left: float = 1.0,
    h_right: float = 0.1,
    g: float = 9.81,
) -> tuple[float, float, float]:
    """Solve Stoker's Rankine-Hugoniot + rarefaction matching for (h_m, u_m, S)."""
    c_L = np.sqrt(g * h_left)

    def residual(h_m: float) -> float:
        u_raref = 2.0 * (c_L - np.sqrt(g * h_m))
        u_shock = (h_m - h_right) * np.sqrt(0.5 * g * (h_m + h_right) / (h_m * h_right))
        return u_raref - u_shock

    h_m = brentq(residual, h_right * (1.0 + 1e-12), h_left * (1.0 - 1e-12), xtol=1e-14)
    u_m = 2.0 * (c_L - np.sqrt(g * h_m))
    shock_speed = (h_m * u_m) / (h_m - h_right)
    return float(h_m), float(u_m), float(shock_speed)


def stoker_exact(
    x: np.ndarray,
    t: float,
    x_dam: float = 5.0,
    h_left: float = 1.0,
    h_right: float = 0.1,
    g: float = 9.81,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (h, u) arrays for the wet-bed Stoker dam break at time t > 0."""
    if h_right <= 0.0:
        return ritter_exact(x, t, x_dam=x_dam, h_left=h_left, g=g)

    c_L = np.sqrt(g * h_left)
    h_m, u_m, shock_speed = stoker_middle_state(h_left=h_left, h_right=h_right, g=g)
    c_m = np.sqrt(g * h_m)
    xi = (x - x_dam) / t

    h = np.full_like(x, h_right, dtype=np.float64)
    u = np.zeros_like(x, dtype=np.float64)

    left_mask = xi < -c_L
    fan_mask = (xi >= -c_L) & (xi < u_m - c_m)
    mid_mask = (xi >= u_m - c_m) & (xi < shock_speed)

    h[left_mask] = h_left
    u[left_mask] = 0.0

    h[fan_mask] = (2.0 * c_L - xi[fan_mask]) ** 2 / (9.0 * g)
    u[fan_mask] = (2.0 / 3.0) * (c_L + xi[fan_mask])

    h[mid_mask] = h_m
    u[mid_mask] = u_m
    return h, u
