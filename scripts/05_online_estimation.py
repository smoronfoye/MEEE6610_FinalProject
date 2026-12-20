"""Step 5 (testing pipeline): run the Lyapunov adaptive law open-loop on real MAST shots.

Author: om2425 (Oluwaseyi Moronfoye).

Usage:
    python scripts/05_online_estimation.py --split test

Arguments:
    --split  'val' or 'test' (the gains Gamma = 10, a_m = 200 /s were chosen on random-split val shots)

Inputs : models/forecast_<protocol>.pkl (Basic and Heating models), data/processed/*.npz.
Outputs (results/):
    online_<split>.csv             per-shot plasma-phase Ip NRMSE (25 ms) of the Heating model with
                                   fixed vs online-adapted parameters
    online_paired_<split>.csv      mean NRMSE, share of shots where adaptation helps, Wilcoxon p-value
    online_resistance_<split>.csv  per-shot median estimated resistance with NBI heating on vs off

Pseudo-code:
    (1) forecast value: for every shot, plasma-phase Task 2-1 windows:
            fixed    = Heating model with offline parameters
            adaptive = same model, parameters from the series-parallel observer at t_cut - dt
    (2) physical meaning: observer with an ohmic prior (Basic model, no heating term) adapting only
        the resistive coefficient; R_hat(t) = -(w_Ip + w_PIp p) L_p; compare medians with NBI on/off
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ipctrl.data.preprocess import ShotData  
from ipctrl.eval.metrics import NRMSEAccumulator  
from ipctrl.eval.windows import task21_windows  
from ipctrl.models.adaptive_forecast import AdaptiveA  
from ipctrl.models.circuit import PlasmaModelA  
from ipctrl.models.common import true_outputs, windows_inside_plasma  
from ipctrl.pipeline import HEATING, PROTOCOLS, RESULTS, load_models, load_shots  

GAMMA, A_M = [10.0] * 4, 200.0
BASIC = "A0: plasma circuit (constant L_p, R_p), measured V_loop"
ADAPTIVE = "A1 adaptive (Lyapunov observer), measured V_loop"


def ohmic_prior_observer(a0: PlasmaModelA) -> AdaptiveA:
    """Observer whose prior has NO heating dependence (Basic model: constant R_p).

    Only the resistive coefficient adapts (offset and NBI gains fixed: in the flat-top Ip and the
    offset regressor are nearly collinear), so any change of R_hat with NBI power is learned online.
    Output: AdaptiveA with base parameters [W0, W1, W2, 0, 0] and Gamma = [100, 0, 0, 0].
    """
    base = PlasmaModelA("A1")
    base.W = np.array([a0.W[0], a0.W[1], a0.W[2], 0.0, 0.0])
    return AdaptiveA(base, gamma=[100.0, 0.0, 0.0, 0.0], a_m=A_M)


def resistance(obs: AdaptiveA, sd: ShotData):
    """Estimated plasma resistance R_hat(t) [micro-ohm] along one shot.

    dIp/dt = 1e5 W0 V + (w0 + w3 p) Ip  =>  L = 1/(1e5 W0),  R = -(w0 + w3 p) L.
    Output: (R_hat (T,), parameter estimates (T, 4)).
    """
    w = obs.estimates(sd)
    L = 1.0 / (1e5 * obs.base.W[0])
    p = sd.power_nbi / 1e6
    return -(w[:, 0] + w[:, 3] * p) * L * 1e6, w


def heating_phases(sd: ShotData):
    """Masks of the analysed samples (plasma phase, first 30 ms skipped) and of NBI > 0.5 MW."""
    m = sd.mask_plasma & (sd.t > sd.t[sd.mask_plasma][0] + 0.03)
    return m, sd.power_nbi > 0.5e6


def main():
    """Entry point: parse the command-line arguments (see module docstring) and run the steps above."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    a = ap.parse_args()
    rows, paired, rrows = [], [], []
    for protocol in PROTOCOLS:
        models = load_models(protocol)
        a1 = models[HEATING]
        fixed, adapt = a1, AdaptiveA(a1, GAMMA, A_M)
        obs0 = ohmic_prior_observer(models[BASIC])
        acc = NRMSEAccumulator(protocol)
        for sd in load_shots(protocol, a.split):
            ks = task21_windows(sd).k
            ks = ks[windows_inside_plasma(sd, ks)]
            if ks.size:
                y = true_outputs(sd, ks)["ip"]
                for name, m in [(fixed.name, fixed), (adapt.name, adapt)]:
                    acc.add(name, "ip", sd.shot, y, m.predict(sd, ks)["ip"])
            R, _ = resistance(obs0, sd)
            m, nbi = heating_phases(sd)
            if (m & nbi).sum() > 200 and (m & ~nbi).sum() > 200:
                rrows.append(dict(protocol=protocol, shot=sd.shot, R_ohmic_uOhm=np.median(R[m & ~nbi]),
                                  R_nbi_uOhm=np.median(R[m & nbi])))
        df = acc.per_shot().assign(protocol=protocol)
        rows.append(df)
        t = df.pivot_table(index="shot", columns="model", values="nrmse")
        d = t[ADAPTIVE] - t[HEATING]
        paired.append(dict(protocol=protocol, nrmse_fixed=t[HEATING].mean(), nrmse_adaptive=t[ADAPTIVE].mean(),
                           frac_adaptive_better=np.mean(d < 0), wilcoxon_p=wilcoxon(d).pvalue))
    RESULTS.mkdir(exist_ok=True)
    pd.concat(rows).to_csv(RESULTS / f"online_{a.split}.csv", index=False)
    pr = pd.DataFrame(paired)
    pr.to_csv(RESULTS / f"online_paired_{a.split}.csv", index=False)
    print(pr.round(4).to_string(index=False))
    rr = pd.DataFrame(rrows)
    rr.to_csv(RESULTS / f"online_resistance_{a.split}.csv", index=False)
    d = rr.R_nbi_uOhm - rr.R_ohmic_uOhm
    print(f"estimated R_p lower with NBI in {np.mean(d < 0):.0%} of {len(rr)} shots "
          f"(Wilcoxon p={wilcoxon(d).pvalue:.2g})")


if __name__ == "__main__":
    main()
