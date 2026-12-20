"""Reference forecasters for Task 2-1 currents: mean, persistence and linear ARX.

Author: om2425 (Oluwaseyi Moronfoye).
Every model has  fit(shots, windows) -> self  and  predict(sd, ks) -> dict of (n, 100[, 10])
forecasts of 'ip', 'sol_current', 'coil_current' for the windows starting at ks.
"""

from __future__ import annotations

import numpy as np

from ipctrl.data.preprocess import ShotData
from ipctrl.eval.windows import N_IN, N_OUT
from ipctrl.models.common import N_X, actuators, gather, last_input, split_outputs, state

X_SCALE = 1e5            # A
U_SCALE = np.array([1e3, 1e3, 1e3, 1e3, 1e6])  # V, V, V, V, W


class MeanModel:
    """TokaMark 'Mean' baseline: predict the published training-set mean of each signal.

    fit    : read the means from the TokaMark statistics file of the protocol.
    predict: return the mean for every window and every forecast sample.
    """

    name = "Mean"

    def __init__(self, protocol: str = "random"):
        """Input: protocol whose TokaMark training-set means are used."""
        self.protocol = protocol

    def fit(self, shots=None, windows=None):
        """Read the TokaMark per-signal training means (stats_<protocol>.yaml) into mu (12,). Output: self."""
        import yaml

        from ipctrl.data.splits import fetch

        st = yaml.safe_load(fetch(f"stats_{self.protocol}").read_text())
        self.mu = np.empty(N_X)
        self.mu[0] = st["pf_active-solenoid_current"]["mean"]
        self.mu[1:-1] = st["pf_active-coil_current"]["mean"]
        self.mu[-1] = st["summary-ip"]["mean"]
        return self

    def predict(self, sd: ShotData, ks):
        """Input: shot, window starts ks (n,). Output: dict of forecasts, every sample equal to mu."""
        return split_outputs(np.broadcast_to(self.mu, (ks.size, N_OUT, N_X)).copy())


class PersistenceModel:
    """Persistence baseline: x(k+j) = x(k-1) for every forecast sample j."""

    name = "Persistence"

    def fit(self, shots, windows):
        """Nothing to fit. Output: self."""
        return self

    def predict(self, sd: ShotData, ks):
        """Input: shot, window starts ks (n,). Output: dict of forecasts holding x(k-1) for all 100 samples."""
        x0 = last_input(sd, ks)
        return split_outputs(np.repeat(x0[:, None, :], N_OUT, axis=1))


class ARXModel:
    """ARX baseline: multi-output ridge regression on the circuit model's information.

    Features F(k): last state x(k-1); the 5 ms state history (every 1 ms, relative to x(k-1));
    actuators (coil voltages, NBI) over the 5 ms input and the 25 ms forecast (every 1 ms); 1.
    Targets: x(k+j) - x(k-1), j = 0..99 (all 12 currents).
    Pseudo-code:
        fit    : accumulate A = sum F^T F and B = sum F^T Y over training windows (shot by shot);
                 W = (A + lam * tr(A)/n * I)^-1 B
        predict: x_hat(k+j) = x(k-1) + (F(k) W)_j
    """

    name = "ARX (ridge)"

    def __init__(self, lam: float = 1e-2, sub: int = 4):
        """Input: ridge strength lam (relative to tr(A)/n), sub-sampling step of the features [samples]."""
        self.lam, self.sub = lam, sub

    def _features(self, sd, ks):
        """Feature matrix F (n, n_feat) and last states x0 (n, 12), in scaled units."""
        x = state(sd) / X_SCALE
        u = actuators(sd) / U_SCALE
        x0 = x[ks - 1]
        hist = gather(x, ks, -N_IN, 0)[:, :: self.sub] - x0[:, None, :]
        act = gather(np.nan_to_num(u), ks, -N_IN, N_OUT)[:, :: self.sub]
        F = np.concatenate([x0, hist.reshape(ks.size, -1), act.reshape(ks.size, -1), np.ones((ks.size, 1))], 1)
        return np.nan_to_num(F), x0

    def fit(self, shots, windows):
        """Input: training shots and their window starts. Accumulate normal equations, solve the ridge problem (class pseudo-code). Output: self with W."""
        A = B = None
        for sd, ks in zip(shots, windows):
            if not ks.size:
                continue
            F, x0 = self._features(sd, ks)
            Y = gather(state(sd) / X_SCALE, ks, 0, N_OUT) - x0[:, None, :]
            Y = Y.reshape(ks.size, -1)
            ok = np.isfinite(Y).all(1)
            F, Y = F[ok], Y[ok]
            A = F.T @ F if A is None else A + F.T @ F
            B = F.T @ Y if B is None else B + F.T @ Y
        reg = self.lam * np.trace(A) / A.shape[0]
        self.W = np.linalg.solve(A + reg * np.eye(A.shape[0]), B)
        return self

    def predict(self, sd: ShotData, ks):
        """Input: shot, window starts ks (n,). Output: dict of forecasts x(k-1) + F(k) W, in physical units."""
        F, x0 = self._features(sd, ks)
        Y = (F @ self.W).reshape(ks.size, N_OUT, N_X) + x0[:, None, :]
        return split_outputs(Y * X_SCALE)
