"""Shared helpers for the forecasting models: state-vector layout and window extraction.

Author: om2425 (Oluwaseyi Moronfoye).
"""

from __future__ import annotations

import numpy as np

from ipctrl.data.preprocess import ShotData
from ipctrl.eval.windows import N_IN, N_OUT

# State vector x = [I_sol, I_coil (10), I_p]
N_COIL = 10
IDX_SOL = 0
IDX_COIL = slice(1, 1 + N_COIL)
IDX_IP = 1 + N_COIL
N_X = 2 + N_COIL
N_V = 4  # coil voltages P1 (solenoid), P2, P4, P5


def state(sd: ShotData) -> np.ndarray:
    """State trajectory x(t) = [I_sol, I_coil(10), I_p].  Output: (T, 12) [A]."""
    return np.column_stack([sd.sol_current, sd.coil_current, sd.ip])


def state_dot(sd: ShotData) -> np.ndarray:
    """Measured state derivative dx/dt (Savitzky-Golay).  Output: (T, 12) [A/s]."""
    return np.column_stack([sd.dsol_dt, sd.dcoil_dt, sd.dip_dt])


def actuators(sd: ShotData) -> np.ndarray:
    """Benchmark actuators: 4 coil voltages [V] and NBI power [W].  Output: (T, 5)."""
    return np.column_stack([sd.coil_voltage, sd.power_nbi])


def split_outputs(X: np.ndarray) -> dict:
    """(n, T, 12) state trajectories -> dict of Task 2-1 current outputs."""
    return {"sol_current": X[..., IDX_SOL], "coil_current": X[..., IDX_COIL], "ip": X[..., IDX_IP]}


def gather(a: np.ndarray, ks: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Stack the slices a[k+lo : k+hi] for every window start k.

    Input : a (T, ...), ks (n,), offsets lo < hi.   Output: (n, hi-lo, ...).
    Indices are clipped at the array edges, as in TokaMark.
    """
    idx = ks[:, None] + np.arange(lo, hi)[None, :]
    idx = np.clip(idx, 0, a.shape[0] - 1)
    return a[idx]


def true_outputs(sd: ShotData, ks: np.ndarray) -> dict:
    """Measured currents over each 25 ms forecast window (dict of (n, 100[, 10]))."""
    return split_outputs(gather(state(sd), ks, 0, N_OUT))


def last_input(sd: ShotData, ks: np.ndarray) -> np.ndarray:
    """Last measured state before each window, x(k-1).  Output: (n, 12)."""
    return state(sd)[ks - 1]


def windows_inside_plasma(sd: ShotData, ks: np.ndarray) -> np.ndarray:
    """True for windows whose whole 25 ms forecast lies in the plasma phase ('plasma' scope)."""
    return gather(sd.mask_plasma.astype(float), ks, -1, N_OUT).min(1) > 0


__all__ = ["N_IN", "N_OUT"]
