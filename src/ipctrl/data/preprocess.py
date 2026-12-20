"""Align raw TokaMark/FAIR-MAST signals onto one time base and derive model quantities.

All signals are mapped onto the pf_active / summary time base (dt = 0.25 ms, 4 kHz),
which is where the plasma current, coil currents and coil voltages live.

Derived quantities
------------------
* ``v_loop``   : loop voltage V = -d(psi)/dt from the central-column flux loop ``AMB_FL/CC03``
                 (the stored flux is the total flux in Wb, so no 2*pi factor).
* ``dip_dt``   : time derivative of the plasma current (Savitzky-Golay, 2 ms quadratic fit).
* ``dsol_dt``  : time derivative of the solenoid (P1) current.
* ``dcoil_dt`` : time derivatives of the 10 PF coil currents.
* EFIT quantities (l_i, ...) are linearly interpolated from their ~200 Hz grid, NaN where no
  EFIT reconstruction is close in time.
* ``efit_valid_t`` : native times at which EFIT converged; used by the TokaMark windowing rule
  (ipctrl.eval.windows) so evaluation needs only the processed files, not the raw download.

Plasma window
-------------
``mask_plasma`` marks samples where the plasma current is established (Ip > 100 kA) and ends
5 ms before the current quench at the end of the shot, where the circuit models do not hold.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import savgol_filter

DT = 2.5e-4  # 4 kHz common grid [s]
FLUX_LOOP_CHANNEL = "AMB_FL/CC03"
SG_WINDOW_S = 2.0e-3  # Savitzky-Golay window for derivatives (2 ms = 9 samples)
SG_ORDER = 2


@dataclass
class ShotData:
    """All signals of one shot on the common 4 kHz grid (one processed .npz file).

    Fields (T = number of samples): t (T,), ip, ip_ref, sol_current (T,) [A]; coil_current
    (T, 10) [A]; coil_voltage (T, 4) [V] for P1, P2, P4, P5; v_loop (T,) [V]; power_nbi (T,) [W];
    ne_line (T,); eq: dict of EFIT signals (T,); derivatives dip_dt, dsol_dt, dcoil_dt [A/s];
    mask_plasma (T,) bool; efit_valid_t (n_efit,) [s].
    """

    shot: int
    t: np.ndarray
    ip: np.ndarray
    ip_ref: np.ndarray
    sol_current: np.ndarray
    coil_current: np.ndarray          # (T, n_coils)
    coil_names: list
    coil_voltage: np.ndarray          # (T, 4)  P1 (solenoid), P2, P4, P5
    voltage_names: list
    v_loop: np.ndarray
    power_nbi: np.ndarray
    nbi_available: bool
    ne_line: np.ndarray
    eq: dict = field(default_factory=dict)  # EFIT quantities on the common grid
    dip_dt: np.ndarray = None
    dsol_dt: np.ndarray = None
    dcoil_dt: np.ndarray = None
    mask_plasma: np.ndarray = None
    efit_valid_t: np.ndarray = None   # times of converged EFIT reconstructions

    def to_npz_dict(self) -> dict:
        """Flatten to a dict of arrays for np.savez_compressed.

        Input : self.   Output: dict name -> array (EFIT signals stored as 'eq_<name>').
        Pseudo-code: copy every field except eq; store names as arrays; add eq_<k> = eq[k].
        """
        d = {k: v for k, v in self.__dict__.items() if k != "eq"}
        d["coil_names"] = np.array(self.coil_names)
        d["voltage_names"] = np.array(self.voltage_names)
        for k, v in self.eq.items():
            d[f"eq_{k}"] = v
        return d

    @classmethod
    def from_npz(cls, npz) -> "ShotData":
        """Inverse of to_npz_dict.

        Input : loaded npz (np.load of data/processed/<shot>.npz).   Output: ShotData.
        Pseudo-code: read all arrays; move 'eq_*' keys into the eq dict; cast scalars/names back.
        """
        d = {k: npz[k] for k in npz.files}
        eq = {k[3:]: d.pop(k) for k in list(d) if k.startswith("eq_")}
        d["shot"] = int(d["shot"])
        d["nbi_available"] = bool(d["nbi_available"])
        d["coil_names"] = [str(c) for c in d["coil_names"]]
        d["voltage_names"] = [str(c) for c in d["voltage_names"]]
        return cls(eq=eq, **d)


def load_processed(path) -> ShotData:
    """Read one processed shot file.  Input: path to <shot>.npz.  Output: ShotData."""
    return ShotData.from_npz(np.load(path, allow_pickle=False))


def _sg_deriv(x: np.ndarray, dt: float, window_s: float = SG_WINDOW_S) -> np.ndarray:
    """Savitzky-Golay derivative.

    Input : x (T,) or (T, n) signal, dt sample time, window length [s].
    Output: dx/dt, same shape as x.
    Pseudo-code: n = odd number of samples in the window; fill NaNs by interpolation;
                 fit a quadratic in each sliding window and return its slope at the centre.
    """
    n = int(round(window_s / dt)) | 1
    n = max(n, SG_ORDER + 2 | 1)
    x = _fill_nan(x)
    return savgol_filter(x, n, SG_ORDER, deriv=1, delta=dt, axis=0)


def _fill_nan(x: np.ndarray) -> np.ndarray:
    """Linear interpolation over interior NaNs (edges held constant).

    Input : x (T,) or (T, n).   Output: copy of x without NaNs (all-NaN columns -> zeros).
    """
    x = np.array(x, dtype=float, copy=True)
    if x.ndim == 2:
        return np.column_stack([_fill_nan(x[:, i]) for i in range(x.shape[1])])
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        idx = np.arange(x.size)
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def _interp(t_new, t, x, left=np.nan, right=np.nan):
    """Linear interpolation of x(t) onto t_new, ignoring NaN samples.

    Input : t_new (N,), t (M,), x (M,) or (M, n).   Output: x on t_new, (N,) or (N, n);
            NaN outside the data span (or everywhere if < 2 valid samples).
    """
    if x.ndim == 2:
        return np.column_stack([_interp(t_new, t, x[:, i], left, right) for i in range(x.shape[1])])
    ok = np.isfinite(x) & np.isfinite(t)
    if ok.sum() < 2:
        return np.full(t_new.shape, np.nan)
    return np.interp(t_new, t[ok], x[ok], left=left, right=right)


def _interp_efit(t_new, t, x, max_gap=0.0125):
    """Interpolate a slow EFIT signal; NaN where the nearest valid point is > max_gap away.

    Input : t_new (N,), EFIT time t (M,), values x (M,).   Output: (N,) array.
    Pseudo-code: y = _interp(...); for each new time find the distance to the nearest valid
                 EFIT time; set y = NaN where that distance exceeds max_gap (12.5 ms).
    """
    y = _interp(t_new, t, x)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return y
    tv = t[ok]
    j = np.clip(np.searchsorted(tv, t_new), 1, tv.size - 1)
    gap = np.minimum(np.abs(t_new - tv[j - 1]), np.abs(tv[j] - t_new))
    y[gap > max_gap] = np.nan
    return y


def plasma_window(t, ip, ip_min=1.0e5, quench_rate=-2.0e7, guard=5e-3):
    """Boolean mask of the 'plasma phase' (established plasma, before the quench).

    Input : t (T,) [s], ip (T,) [A]; thresholds ip_min [A], quench_rate [A/s], guard [s].
    Output: mask (T,) bool.
    Pseudo-code:
        i0  = first sample with Ip > ip_min
        ipk = sample of peak Ip after i0
        i1  = first sample after ipk with dIp/dt < quench_rate or Ip < ip_min (the quench)
        mask = (t >= t[i0]) and (t <= t[i1] - guard) and (Ip > ip_min)
    """
    mask = np.zeros(t.size, dtype=bool)
    ip_f = _fill_nan(ip)
    above = np.flatnonzero(ip_f > ip_min)
    if above.size < 10:
        return mask
    i0 = above[0]
    dip = _sg_deriv(ip_f, np.median(np.diff(t)))
    ipk = i0 + int(np.argmax(ip_f[i0:]))
    after = np.arange(ipk, t.size)
    end_cands = after[(dip[after] < quench_rate) | (ip_f[after] < ip_min)]
    i1 = end_cands[0] if end_cands.size else t.size - 1
    t_end = t[i1] - guard
    mask[i0:] = True
    mask &= t <= t_end
    mask &= ip_f > ip_min
    return mask


def build_shot(raw: dict) -> ShotData | None:
    """Convert the dict returned by ``fairmast.load_shot`` into aligned ShotData.

    Input : raw dict  key -> (time, values, channel names) or None if missing.
    Output: ShotData on the 4 kHz grid, or None if a required signal is missing.
    Pseudo-code:
        1. common grid t = Ip time span with step DT
        2. V_loop = -d(flux of loop CC03)/dt on its native grid, then interpolate onto t
        3. interpolate Ip, reference, solenoid/coil currents, coil voltages, NBI power, density
        4. interpolate EFIT signals with the gap rule; keep the times where EFIT converged
        5. Savitzky-Golay derivatives of Ip, solenoid and coil currents
        6. plasma-phase mask
    """
    need = ["ip", "ip_ref", "sol_current", "coil_current", "coil_voltage", "flux_loop"]
    if any(raw.get(k) is None for k in need):
        return None
    t_ip, ip, _ = raw["ip"]
    t = np.arange(t_ip[0], t_ip[-1] + 0.5 * DT, DT)
    on = lambda key: _interp(t, *raw[key][:2])

    tf, flux, chf = raw["flux_loop"]
    ch = chf.index(FLUX_LOOP_CHANNEL) if chf and FLUX_LOOP_CHANNEL in chf else 0
    v_loop_native = -_sg_deriv(flux[:, ch], np.median(np.diff(tf)))
    v_loop = _interp(t, tf, v_loop_native)

    tc, cc, coil_names = raw["coil_current"]
    tv, cv, v_names = raw["coil_voltage"]
    v_names = [n.replace("/xdc/pf/f/", "P").replace("XDC_PF_F_", "").upper() for n in v_names]
    coil_names = [n.replace("AMC_", "").replace(" FEED CURRENT", "") for n in coil_names]

    nbi_available = raw.get("power_nbi") is not None
    power_nbi = on("power_nbi") if nbi_available else np.zeros_like(t)
    power_nbi = np.clip(_fill_nan(power_nbi), 0, None)

    eq = {}
    for k in ["li", "minor_radius", "magnetic_axis_r", "elongation", "vloop_efit"]:
        if raw.get(k) is not None:
            te, xe, _ = raw[k]
            eq[k] = _interp_efit(t, te, xe)
    # EFIT converged where elongation is finite (TokaMark's equilibrium availability rule)
    efit_valid_t = np.array([])
    if raw.get("elongation") is not None:
        te, xe, _ = raw["elongation"]
        efit_valid_t = np.asarray(te, float)[np.isfinite(np.asarray(xe, float))]

    ip_a = on("ip")
    sol = on("sol_current")
    coil = _interp(t, tc, cc)
    sd = ShotData(
        shot=int(raw["shot"]), t=t, ip=ip_a, ip_ref=on("ip_ref"), sol_current=sol,
        coil_current=coil, coil_names=coil_names, coil_voltage=_interp(t, tv, cv),
        voltage_names=v_names, v_loop=v_loop, power_nbi=power_nbi,
        nbi_available=nbi_available,
        ne_line=on("ne_line") if raw.get("ne_line") is not None else np.full_like(t, np.nan),
        eq=eq, efit_valid_t=efit_valid_t,
    )
    sd.dip_dt = _sg_deriv(ip_a, DT)
    sd.dsol_dt = _sg_deriv(sol, DT)
    sd.dcoil_dt = _sg_deriv(coil, DT)
    sd.mask_plasma = plasma_window(t, ip_a)
    return sd


def quality_report(sd: ShotData) -> dict:
    """Per-shot quality metrics used to keep or drop a shot.

    Input : ShotData.   Output: dict with plasma duration [s], peak Ip [kA], NBI flags,
            fraction of NaNs in the key signals, fraction of valid l_i, median V_loop.
    """
    m = sd.mask_plasma
    dur = m.sum() * DT
    rep = {
        "shot": sd.shot,
        "plasma_duration_s": dur,
        "ip_max_kA": float(np.nanmax(sd.ip) / 1e3),
        "nbi": sd.nbi_available and float(np.nanmax(sd.power_nbi)) > 1e5,
        "nbi_max_MW": float(np.nanmax(sd.power_nbi) / 1e6),
    }
    if dur > 0:
        rep["nan_frac"] = float(np.mean([
            np.isnan(sd.ip[m]).mean(), np.isnan(sd.v_loop[m]).mean(),
            np.isnan(sd.sol_current[m]).mean(), np.isnan(sd.coil_voltage[m]).mean(),
        ]))
        li = sd.eq.get("li")
        rep["li_valid_frac"] = float(np.isfinite(li[m]).mean()) if li is not None else 0.0
        rep["vloop_median"] = float(np.nanmedian(sd.v_loop[m]))
    else:
        rep.update(nan_frac=1.0, li_valid_frac=0.0, vloop_median=np.nan)
    return rep
