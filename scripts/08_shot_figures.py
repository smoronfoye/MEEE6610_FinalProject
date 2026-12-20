"""Step 8 (testing pipeline): figures that need the data or a simulation, and the example-shot table.

Author: om2425 (Oluwaseyi Moronfoye).

Usage:
    python scripts/08_shot_figures.py            (no arguments)

Inputs : models/forecast_random.pkl, models/controller_gains.json, results/online_resistance_test.csv,
         data/processed/*.npz (random-split test shots).
Outputs:
    figures/fig_example_shot.png              Transformer forecasts on test shot 18811
    tables/tab_example_shot.csv               per-signal NRMSE on shot 18811
    figures/fig_online_resistance.png         online resistance estimate
    figures/fig_closed_loop_example.png       drift scenario on test shot 12255

Pseudo-code:
    fig_example_shot / tab_example_shot: predict all Task 2-1 windows of shot 18811 with the Transformer model;
        plot measured current vs the forecast made 25 ms earlier and its error;
        NRMSE per signal / coil group in the plasma phase and over all windows
    fig_online_resistance: observer with the ohmic (Basic) prior on the first heated test shot; scatter of per-shot
        medians with NBI on vs off
    fig_closed_loop_example: simulate the three tuned controllers (0.5 V/ms limit) on the drift scenario of shot 12255
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  
import numpy as np  
import pandas as pd  

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ipctrl import plotstyle as S  
from ipctrl.control.plant import make_plant, simulate  
from ipctrl.eval.metrics import NRMSEAccumulator, shot_rmse, window_rmse  
from ipctrl.eval.windows import N_OUT, task21_windows  
from ipctrl.models.common import true_outputs, windows_inside_plasma  
from ipctrl.pipeline import (FIGURES, HEATING, RESULTS, TABLES, TRANSFORMER, load_gains,  
                             load_models, load_shots)


def _module(name, file):
    """Import a numbered script as a module (to reuse its functions)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


OE = _module("online_est", "05_online_estimation.py")
TU = _module("tune", "03_tune_controllers.py")
S.apply()
C = S.C
EXAMPLE_SHOT = 18811
DRIFT_SHOT = 12255
GROUPS = [("P2", ["P2IL", "P2IU", "P2OL", "P2OU"]), ("P3", ["P3L", "P3U"]),
          ("P4", ["P4L", "P4U"]), ("P5", ["P5L", "P5U"])]
PANELS = [("$I_p$", "ip", None), ("$I_{sol}$", "sol_current", None),
          ("P2IL", "coil_current", "P2IL"), ("P4L", "coil_current", "P4L"), ("P5L", "coil_current", "P5L")]


# ------------------------------------------- example-shot figure and table
def series(d, key, coil, names):
    """One panel's signal in kA from an output dict or the measured signals."""
    v = d[key] if coil is None else d[key][..., list(names).index(coil)]
    return v / 1e3


def fig_example_shot(sd, pred, tru, ks):
    """Figure fig_example_shot: measured vs 25 ms-ahead forecast (top) and its error (bottom)."""
    t_end = sd.t[np.clip(ks + N_OUT - 1, 0, len(sd.t) - 1)]
    inside = windows_inside_plasma(sd, ks)
    m = sd.mask_plasma
    meas = {"ip": sd.ip, "sol_current": sd.sol_current, "coil_current": sd.coil_current}
    fig, ax = plt.subplots(2, len(PANELS), figsize=(S.COL2, 1.9), sharex=True,
                           gridspec_kw=dict(height_ratios=[1.4, 1]))
    for j, (lab, key, coil) in enumerate(PANELS):
        a, b = ax[0, j], ax[1, j]
        a.plot(sd.t, series(meas, key, coil, sd.coil_names), color=C["text"], lw=0.9, label="measured")
        p = series(pred, key, coil, sd.coil_names)[:, -1]
        a.plot(t_end, p, color=C["blue"], lw=0.8, label="forecast 25 ms ahead")
        e = p - series(tru, key, coil, sd.coil_names)[:, -1]
        b.plot(t_end, e, color=C["blue"], lw=0.7)
        b.axhline(0, color=C["text"], lw=0.5)
        lo, hi = np.nanpercentile(e[inside], [0.5, 99.5])
        pad = 0.15 * (hi - lo)
        b.set_ylim(lo - pad, hi + pad)
        y = series(meas, key, coil, sd.coil_names)[m]
        ylo, yhi = np.nanmin(y), np.nanmax(y)
        a.set_ylim(ylo - 0.08 * (yhi - ylo), yhi + 0.08 * (yhi - ylo))
        a.set_title(lab + (" coil" if coil else ""), fontsize=7)
        for x in (a, b):
            x.tick_params(labelsize=6)
        b.set_xlabel("time [s]", fontsize=7)
    ax[0, 0].set_ylabel("current [kA]", fontsize=7)
    ax[1, 0].set_ylabel("error [kA]", fontsize=7)
    ax[0, 1].legend(frameon=False, fontsize=5.5, loc="upper right")
    ax[0, 0].set_xlim(sd.t[m][0], sd.t[m][-1] + 0.03)
    fig.align_ylabels(ax[:, 0])
    fig.tight_layout(pad=0.2, w_pad=0.6, h_pad=0.2)
    fig.savefig(FIGURES / "fig_example_shot.png")
    plt.close(fig)


def tab_example_shot(sd, pred, tru, ks):
    """Table tables/tab_example_shot.csv: per-signal NRMSE of one shot (coil groups use the PF-coil sigma).

    Output: rows = scope (plasma phase, all windows); columns = Ip, Isol, P2..P5, all PF.
    """
    inside = windows_inside_plasma(sd, ks)
    acc = NRMSEAccumulator("random")
    cols = [("Ip", "ip", None), ("Isol", "sol_current", None)]
    cols += [(g, "coil_current", c) for g, c in GROUPS] + [("all PF", "coil_current", None)]
    rows = {}
    for scope, sel in [("plasma phase", inside), ("all windows", np.ones_like(inside))]:
        vals = []
        for name, key, coils in cols:
            yt, yp = tru[key][sel], pred[key][sel]
            if coils is not None:
                idx = [list(sd.coil_names).index(c) for c in coils]
                yt, yp = yt[..., idx], yp[..., idx]
            vals.append(shot_rmse(window_rmse(yt, yp)) / acc.sigma(key))
        rows[scope] = vals
    print(pd.DataFrame(rows, index=[c[0] for c in cols]).T.round(3))
    TABLES.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame(rows, index=[c[0].replace("$", "").replace("{", "").replace("}", "") for c in cols]).T
    tab.index.name = "scope"
    tab.round(4).to_csv(TABLES / "tab_example_shot.csv")


# --------------------------------------------------- online resistance figure
def fig_online(models, test):
    """Figure fig_online_resistance: R_hat(t) on one heated test shot (left), per-shot medians (right)."""
    a1 = models[HEATING]
    obs0 = OE.ohmic_prior_observer(models[OE.BASIC])
    for sd in test:                              # first heated test shot with enough samples
        m, nbi = OE.heating_phases(sd)
        if sd.nbi_available and (m & nbi).sum() > 400 and (m & ~nbi).sum() > 200:
            break
    R, _ = OE.resistance(obs0, sd)
    m = sd.mask_plasma
    L = 1 / (1e5 * a1.W[0])
    R_a1 = -(a1.W[1] + a1.W[4] * sd.power_nbi / 1e6) * L * 1e6
    R0 = -obs0.base.W[1] / (1e5 * obs0.base.W[0]) * 1e6
    rr = pd.read_csv(RESULTS / "online_resistance_test.csv")

    fig, ax = plt.subplots(1, 2, figsize=(S.COL1, 1.9), gridspec_kw=dict(width_ratios=[1.6, 1]))
    nb = sd.power_nbi > 0.5e6
    t0 = sd.t[m & nb]
    ax[0].axvspan(t0[0], t0[-1], color=C["shade"], lw=0, label="NBI on")
    ax[0].plot(sd.t[m], R[m], color=C["blue"], lw=1, label=r"online $\hat R_p$")
    ax[0].axhline(R0, color=C["text"], ls=":", lw=1, label="prior (Basic)")
    ax[0].plot(sd.t[m], R_a1[m], "--", color=C["orange"], lw=1, label="offline Heating")
    ax[0].set_ylim(0, max(5, np.nanpercentile(R[m], 99) * 1.15))
    ax[0].set_xlabel("time [s]")
    ax[0].set_ylabel(r"$R_p$ [$\mu\Omega$]")
    ax[0].set_title(f"test shot {sd.shot}")
    ax[0].legend(frameon=False, fontsize=5.5, loc="upper right", ncol=2)
    lim = [0, np.nanpercentile(rr[["R_ohmic_uOhm", "R_nbi_uOhm"]].to_numpy(), 98) * 1.1]
    for proto, col in [("random", C["blue"]), ("temporal", C["orange"])]:
        q = rr[rr.protocol == proto]
        ax[1].scatter(q.R_ohmic_uOhm, q.R_nbi_uOhm, s=8, color=col, label=proto, lw=0)
    ax[1].plot(lim, lim, color=C["text"], ls="--", lw=0.8)
    ax[1].set(xlim=lim, ylim=lim)
    ax[1].set_xlabel(r"ohmic phase [$\mu\Omega$]")
    ax[1].set_ylabel(r"NBI phase [$\mu\Omega$]")
    ax[1].set_title("median $\\hat R_p$ per shot")
    ax[1].legend(frameon=False, fontsize=6, loc="upper left", handletextpad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(FIGURES / "fig_online_resistance.png")
    plt.close(fig)


# ------------------------------------------------ closed-loop example figure
def fig_closed_loop(test, budget=0.5):
    """Figure fig_closed_loop_example: current, error, voltage and resistance factor, drift scenario."""
    nom, a2 = TU.nominal_and_plant_models()
    chosen = load_gains()[budget]
    sd = next(s for s in test if s.shot == DRIFT_SHOT)
    pl = make_plant(sd, a2, "drift")
    fig, ax = plt.subplots(4, 1, figsize=(S.COL1, 3.9), sharex=True,
                           gridspec_kw=dict(height_ratios=[1.1, 1.3, 1, 0.55]))
    ax[0].plot(pl.t, pl.ip_ref / 1e3, color=C["text"], ls="--", lw=1, label="reference")
    for fam in ["Fixed-parameter", "PID", "Adaptive (Lyapunov)"]:
        ip, u = simulate(pl, TU.build(fam, chosen[fam], nom))
        lab = fam.replace(" (Lyapunov)", "")
        ax[0].plot(pl.t, ip / 1e3, color=S.CTRL[fam], lw=1, label=lab)
        ax[1].plot(pl.t, (ip - pl.ip_ref) / 1e3, color=S.CTRL[fam], lw=1)
        ax[2].plot(pl.t, u, color=S.CTRL[fam], lw=0.8)
    ax[3].plot(pl.t, pl.rho, color=C["text"], lw=1)
    ax[0].set_ylabel("$I_p$ [kA]")
    ax[0].legend(frameon=False, loc="lower right", ncol=2, fontsize=6)
    ax[1].set_ylabel("error [kA]")
    ax[1].set_ylim(-12, 8)
    ax[1].axhline(0, color=C["text"], lw=0.6)
    ax[2].set_ylabel("$u=V_{loop}$ [V]")
    ax[3].set_ylabel(r"$R_p/R_{p,0}$")
    ax[3].set_ylim(0.8, 2.2)
    ax[3].set_xlabel("time [s]")
    fig.align_ylabels(ax)
    fig.tight_layout(pad=0.3, h_pad=0.3)
    fig.savefig(FIGURES / "fig_closed_loop_example.png")
    plt.close(fig)


def main():
    """Entry point: parse the command-line arguments (see module docstring) and run the steps above."""
    models = load_models("random")
    test = load_shots("random", "test")
    sd = next(s for s in test if s.shot == EXAMPLE_SHOT)
    ks = task21_windows(sd).k
    pred, tru = models[TRANSFORMER].predict(sd, ks), true_outputs(sd, ks)
    fig_example_shot(sd, pred, tru, ks)
    tab_example_shot(sd, pred, tru, ks)
    fig_online(models, test)
    fig_closed_loop(test)


if __name__ == "__main__":
    main()
