"""
Author: om2425 (Oluwaseyi Moronfoye)

For signal s and shot with windows w = 1..N_w:
    RMSE_{s,w}  = sqrt(mean over samples (and channels) in window w of err^2)
    RMSE_s(shot) = sqrt(mean_w RMSE_{s,w}^2)
    NRMSE_s(shot) = RMSE_s(shot) / sigma_s           (sigma_s: TokaMark global std)
    SignalNRMSE  = mean over shots of NRMSE_s(shot)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ipctrl.data.splits import signal_std

# Project signal names -> TokaMark signal names
TOKAMARK_NAME = {
    "ip": "summary-ip",
    "sol_current": "pf_active-solenoid_current",
    "coil_current": "pf_active-coil_current",
}


def window_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Per-window RMSE.

    Input : y_true, y_pred (n_windows, n_samples[, n_channels]).   Output: (n_windows,).
    """
    err = (y_pred - y_true).reshape(y_true.shape[0], -1)
    return np.sqrt(np.nanmean(err ** 2, axis=1))


def shot_rmse(rmse_windows: np.ndarray) -> float:
    """Shot RMSE = sqrt(mean of squared window RMSEs).  Input: (n_windows,).  Output: float."""
    return float(np.sqrt(np.nanmean(rmse_windows ** 2)))


class NRMSEAccumulator:
    """Collects per-shot RMSE / NRMSE for several models and signals.

    Usage: acc.add(model, signal, shot, y_true, y_pred) for every shot, then
           acc.per_shot() -> DataFrame(model, signal, shot, rmse, nrmse)
           acc.summary()  -> mean NRMSE over shots, models x signals.
    """

    def __init__(self, protocol: str):
        """Input: protocol ('random'/'temporal'), which selects the TokaMark sigma values."""
        self.protocol = protocol
        self.rows = []
        self._std = {}

    def sigma(self, signal: str) -> float:
        """sigma_s of a project signal for this protocol (cached)."""
        if signal not in self._std:
            name = TOKAMARK_NAME.get(signal, signal)
            self._std[signal] = signal_std(name, self.protocol)
        return self._std[signal]

    def add(self, model: str, signal: str, shot: int, y_true, y_pred):
        """Add one shot: rmse = shot_rmse(window_rmse(y_true, y_pred)); nrmse = rmse / sigma."""
        if len(y_true) == 0:
            return
        r = shot_rmse(window_rmse(y_true, y_pred))
        self.rows.append(dict(model=model, signal=signal, shot=shot, rmse=r, nrmse=r / self.sigma(signal)))

    def per_shot(self) -> pd.DataFrame:
        """All added rows: DataFrame(model, signal, shot, rmse, nrmse)."""
        return pd.DataFrame(self.rows)

    def summary(self) -> pd.DataFrame:
        """Mean NRMSE over shots: DataFrame index model, columns signal."""
        df = self.per_shot()
        return df.pivot_table(index="model", columns="signal", values="nrmse", aggfunc="mean")
