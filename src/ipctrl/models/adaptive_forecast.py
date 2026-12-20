"""Heating-model forecaster whose parameters are adapted online by the Lyapunov observer.

Author: om2425 (Oluwaseyi Moronfoye).

The offline fit gives one parameter vector for all shots. Here the resistive / offset part of the
Heating model (A1), w = [r, c, theta_p, theta_pIp] multiplying phi = [Ip, 1, P_NBI, P_NBI Ip],
is re-estimated causally along each shot by ``lyapunov_observer`` (series-parallel observer); each 25 ms
forecast starting at t_cut uses w_hat(t_cut - dt), i.e. only data before the forecast window.
"""

from __future__ import annotations

import numpy as np

from ipctrl.control.adaptive import lyapunov_observer
from ipctrl.data.preprocess import DT, ShotData
from ipctrl.eval.windows import N_OUT
from ipctrl.models.circuit import P_SCALE, X_SCALE, PlasmaModelA
from ipctrl.models.common import gather


def _phi(ip, p):
    """Observer regressor phi = [Ip_s, 1, p, p Ip_s] (Ip_s = Ip/1e5, p = P_NBI/1e6).  Output: (T, 4)."""
    ip_s, p_s = np.nan_to_num(ip) / X_SCALE, np.nan_to_num(p) / P_SCALE
    return np.column_stack([ip_s, np.ones_like(ip_s), p_s, p_s * ip_s])


def _active(sd):
    """Samples where the observer adapts: plasma current established (Ip > 100 kA, causal)."""
    return np.nan_to_num(sd.ip) > 1e5


class AdaptiveA:
    """Heating model with online-adapted w (forecasting with the series-parallel observer).

    Input to the constructor: a fitted PlasmaModelA('A1'), adaptation gains Gamma (4,),
    observer pole a_m [1/s], sigma-modification sigma.
    """

    def __init__(self, base: PlasmaModelA, gamma=(20.0, 20.0, 20.0, 20.0), a_m=100.0, sigma=0.0):
        """Input: fitted Heating model (base), adaptation gains Gamma (4,), observer pole a_m, sigma-modification."""
        assert base.variant == "A1"
        self.base, self.gamma, self.a_m, self.sigma = base, np.asarray(gamma, float), a_m, sigma
        self.name = "A1 adaptive (Lyapunov observer), measured V_loop"

    def fit(self, *a):
        """Nothing to fit: the base model is already fitted and adaptation happens online."""
        return self

    def estimates(self, sd: ShotData):
        """Parameter estimates w_hat(t) along one shot.

        Output: (T, 4). Pseudo-code: known part = W0 * V_loop(t); start from the offline
        w0 = W[1:5]; run lyapunov_observer on the measured Ip.
        """
        W = self.base.W   # [V, Ip_s, 1, p, p Ip_s]
        base = W[0] * np.nan_to_num(sd.v_loop)
        w0 = W[1:5]
        return lyapunov_observer(sd.ip, base, _phi(sd.ip, sd.power_nbi), w0, self.gamma,
                                 _active(sd), self.a_m, self.sigma)

    def predict(self, sd: ShotData, ks):
        """25 ms Ip forecasts with the latest estimate w_hat(k-1) frozen over each window.

        Pseudo-code: Ip = Ip(k-1); for each step: Ip += DT * (W0 V + w0 Ip + w1 + w2 p + w3 p Ip).
        """
        w = self.estimates(sd)[ks - 1]                      # (n, 4)
        a = self.base.W[0]
        VL = gather(np.nan_to_num(sd.v_loop), ks, -1, N_OUT - 1)
        P = gather(sd.power_nbi, ks, -1, N_OUT - 1) / P_SCALE
        ip = sd.ip[ks - 1] / X_SCALE
        out = np.empty_like(VL)
        for t in range(VL.shape[1]):
            f = a * VL[:, t] + w[:, 0] * ip + w[:, 1] + w[:, 2] * P[:, t] + w[:, 3] * P[:, t] * ip
            ip = ip + DT * f
            out[:, t] = ip
        return {"ip": out * X_SCALE}
