"""Pressure-dependent background and injected leak models (FAVAD orifice law)."""

from __future__ import annotations

import numpy as np

from tanksense import N1_DEFAULT, REF_PRESSURE_M

LEAK_SIZE_LPS_AT_REF = {
    "small": 0.4,
    "medium": 0.9,
    "large": 1.8,
}


def sample_background_leak_c(
    rng: np.random.Generator,
    n_nodes: int,
    c_min: float = 0.001,
    c_max: float = 0.003,
) -> np.ndarray:
    """Sample small background orifice leakage coefficients per node."""
    c_bg = rng.uniform(c_min, c_max, size=n_nodes)
    c_bg[0] = 0.0
    return c_bg


def leak_coeff_from_ref_size(
    size_lps_at_ref: float,
    ref_pressure_m: float = REF_PRESSURE_M,
    n1: float = N1_DEFAULT,
) -> float:
    """Convert reference leak flow at 30 m head into orifice coefficient C."""
    return float(size_lps_at_ref) / (ref_pressure_m ** n1)


def compute_leak_flow_lps(
    c_vec: np.ndarray,
    pressures_m: np.ndarray,
    n1: float = N1_DEFAULT,
) -> np.ndarray:
    """Compute pressure-dependent leak flow ``Q = C * P^N1`` at each node."""
    q = c_vec * (np.maximum(pressures_m, 0.0) ** n1)
    q[0] = 0.0
    return q
