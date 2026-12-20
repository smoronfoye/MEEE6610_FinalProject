"""
Author: om2425 (Oluwaseyi Moronfoye) the windowing rule re-implements the
one in the open-source TokaMark code (``tokamark/tools/TokaMark_dataset.py``, markovian task,
delta = 0, https://github.com/UKAEA-IBM-STFC-Fusion-FMs/tokamark); no TokaMark code is copied.

* cut times ``t_cut`` every 1 ms from ``t_start + 5 ms`` to ``t_end - 25 ms``;
* input window    = the 5 ms (20 samples) strictly before ``t_cut``;
* actuator window = input window + the 25 ms (100 samples) after ``t_cut``;
* output window   = the 25 ms (100 samples) from ``t_cut``.

A window is kept only if the equilibrium outputs of the full benchmark have at least one valid
sample in it, i.e. at least one converged EFIT time lies in [t_cut, t_cut + 25 ms). The EFIT
times are stored in each processed shot (``ShotData.efit_valid_t``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ipctrl.data.preprocess import DT, ShotData

N_IN = int(round(0.005 / DT))     # 20 input samples (5 ms)
N_OUT = int(round(0.025 / DT))    # 100 forecast samples (25 ms)
STRIDE = int(round(0.001 / DT))   # 4 samples (1 ms) between windows


@dataclass
class Windows:
    """Windows of one shot: k[i] is the grid index of the first forecast sample (t_cut)."""

    shot: int
    k: np.ndarray


def task21_windows(sd: ShotData) -> Windows:
    """All TokaMark Task 2-1 windows of one shot.

    Input : ShotData (needs t, ip, efit_valid_t).
    Output: Windows with the cut indices k.
    Pseudo-code:
        t_end = last time with a valid Ip sample
        k     = N_IN, N_IN + STRIDE, ..., up to index(t_end) - N_OUT
        keep k if some converged EFIT time lies in [t[k], t[k] + 25 ms)
    """
    t = sd.t
    tv = np.asarray(sd.efit_valid_t, float)
    if not tv.size:
        return Windows(sd.shot, np.array([], int))
    t_end = t[np.isfinite(sd.ip)][-1]
    k_start = N_IN
    k_stop = int(np.searchsorted(t, t_end)) - N_OUT
    ks = np.arange(k_start, max(k_start, k_stop), STRIDE)
    if ks.size == 0:
        return Windows(sd.shot, ks)
    lo = np.searchsorted(tv, t[ks] - 1e-9)
    hi = np.searchsorted(tv, t[ks] + N_OUT * DT - 1e-9)
    keep = hi > lo
    return Windows(sd.shot, ks[keep])
