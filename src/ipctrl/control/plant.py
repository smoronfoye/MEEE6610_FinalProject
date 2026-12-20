"""Closed-loop simulation plant built from a real MAST shot.

Author: om2425 (Oluwaseyi Moronfoye).

The 'true' plant is the richer identified model A2 (l_i-dependent inductance and
NBI-dependent resistance), driven by the shot's *measured* l_i(t) and P_NBI(t)
trajectories, so the controller (which only knows the simpler nominal model A1)
faces realistic, time-varying parameters:

    dIp/dt = g(t) V + f(Ip, t) + d(t)
    g(t)   = 1e5 (W0 + W5 dli(t))                        dli = l_i - 1
    f      = 1e5 [ (W1 + W4 p + W6 dli) Ip_s + W2 + W3 p ] * rho(t)

d(t) is the model residual measured on the same shot (unmodelled dynamics,
MHD events, noise), low-pass filtered. rho(t) scales the resistive terms to
emulate scenario changes:

    nominal      rho = 1
    drift        rho ramps from 1 to 2 between 30% and 60% of the shot
                 (e.g. impurity influx / radiative cooling raising R_p)
    step         rho jumps to 1.8 at 40% of the shot (sudden confinement change)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from ipctrl.data.preprocess import DT, ShotData
from ipctrl.models.circuit import PlasmaModelA

IP_S, P_S = 1e5, 1e6


@dataclass
class ShotPlant:
    """One simulated plasma: time base, smoothed reference and its rate, NBI power,
    dli = l_i - 1, disturbance d(t), resistance factor rho(t), Heating+Profile coefficients W."""

    t: np.ndarray
    ip_ref: np.ndarray
    dip_ref: np.ndarray
    p_nbi: np.ndarray
    dli: np.ndarray
    d: np.ndarray
    rho: np.ndarray
    W: np.ndarray                 # A2 coefficients
    ip_meas: np.ndarray           # measured Ip (for context in plots)
    shot: int

    def g(self, i):
        """Control effectiveness g(t_i) = 1e5 (W0 + W5 dli) [A/(V s)]."""
        return IP_S * (self.W[0] + self.W[5] * self.dli[i])

    def f(self, i, ip):
        """Drift term f(Ip, t_i) = 1e5 rho [(W1 + W4 p + W6 dli) Ip_s + W2 + W3 p] [A/s]."""
        W, p, dli = self.W, self.p_nbi[i] / P_S, self.dli[i]
        return IP_S * self.rho[i] * ((W[1] + W[4] * p + W[6] * dli) * ip / IP_S + W[2] + W[3] * p)


def make_plant(sd: ShotData, a2: PlasmaModelA, scenario: str = "nominal", disturbance: bool = True) -> ShotPlant:
    """Build the simulated plasma for one test shot.

    Input : ShotData, fitted Heating+Profile model a2, scenario 'nominal'|'drift'|'step'.
    Output: ShotPlant over the plasma phase of the shot.
    Pseudo-code:
        ref  = programmed Ip reference, 10 ms Savitzky-Golay smoothed; dref = its derivative
        d(t) = measured dIp/dt - a2 prediction on this shot, 5 ms low-pass  (real model error)
        rho  = 1 (nominal); ramp 1 -> 2 over 30-60 % of the shot (drift); 1.8 from 40 % (step)
    """
    m = sd.mask_plasma
    i0, i1 = np.flatnonzero(m)[[0, -1]]
    sl = slice(i0, i1 + 1)
    t = sd.t[sl]
    ref = np.nan_to_num(sd.ip_ref[sl], nan=0.0)
    ref = savgol_filter(ref, 41, 2)                       # 10 ms smoothing of the programmed reference
    dref = savgol_filter(ref, 41, 2, deriv=1, delta=DT)
    li = PlasmaModelA._li(sd)[sl]
    p = sd.power_nbi[sl]
    # disturbance = identification residual of A2 on this shot (low-passed, 5 ms: removes derivative noise)
    phi = a2.phi(np.nan_to_num(sd.v_loop[sl]), sd.ip[sl], p, li)
    resid = np.nan_to_num(sd.dip_dt[sl] - IP_S * phi @ a2.W)
    d = savgol_filter(resid, 21, 1) if disturbance else np.zeros_like(t)   # 5 ms low-pass
    n = len(t)
    rho = np.ones(n)
    s = np.arange(n) / max(n - 1, 1)
    if scenario == "drift":
        rho = 1 + np.clip((s - 0.3) / 0.3, 0, 1)
    elif scenario == "step":
        rho = np.where(s >= 0.4, 1.8, 1.0)
    elif scenario != "nominal":
        raise ValueError(scenario)
    return ShotPlant(t, ref, dref, p, li - 1.0, d, rho, a2.W, sd.ip[sl], sd.shot)


def simulate(plant: ShotPlant, controller, n_sub: int = 5):
    """Closed-loop simulation.

    Input : ShotPlant, controller with reset() and __call__(t, ip, ip_ref, dip_ref, p_nbi) -> u.
    Output: Ip (T,) [A] and u (T,) [V].
    Pseudo-code: Ip = ref(0); for each 0.25 ms sample: u = controller(...);
                 5 Euler sub-steps of dIp/dt = g u + f(Ip) + d   (plant at 20 kHz).
    """
    n = len(plant.t)
    ip = float(plant.ip_ref[0])
    IP, U = np.empty(n), np.empty(n)
    controller.reset()
    h = DT / n_sub
    for i in range(n):
        u = controller(plant.t[i], ip, plant.ip_ref[i], plant.dip_ref[i], plant.p_nbi[i])
        IP[i], U[i] = ip, u
        for _ in range(n_sub):
            ip += h * (plant.g(i) * u + plant.f(i, ip) + plant.d[i])
    return IP, U


def metrics(plant: ShotPlant, ip, u):
    """Tracking and actuator metrics: RMS / flat-top RMS / max error [kA],
    RMS voltage [V], actuator activity = RMS dV/dt [V/ms], fraction of time saturated."""
    e = ip - plant.ip_ref
    flat = plant.ip_ref > 0.9 * plant.ip_ref.max()
    return {
        "rms_err_kA": float(np.sqrt(np.mean(e ** 2)) / 1e3),
        "rms_err_flat_kA": float(np.sqrt(np.mean(e[flat] ** 2)) / 1e3) if flat.any() else np.nan,
        "max_err_kA": float(np.max(np.abs(e)) / 1e3),
        "rms_u_V": float(np.sqrt(np.mean(u ** 2))),
        "rms_du_V_per_ms": float(np.sqrt(np.mean(np.diff(u) ** 2)) / (DT * 1e3)),
        "sat_frac": float(np.mean(np.abs(u) >= 9.999)),
    }
