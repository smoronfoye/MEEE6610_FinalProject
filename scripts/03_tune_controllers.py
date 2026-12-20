"""Step 3 (training pipeline): tune PID, fixed-parameter and adaptive controllers on training shots.

Author: om2425 (Oluwaseyi Moronfoye)

Usage:
    python scripts/03_tune_controllers.py [--n-tune 30] [--workers 4]

Arguments:
    --n-tune   number of random-split training shots used for tuning (default 30)
    --workers  parallel simulation processes

Inputs : models/forecast_random.pkl (Heating model = controller's model, Heating+Profile model =
         simulated plant), random-split training shots.
Outputs: results/closed_loop_tuning.csv   mean error / activity of every gain setting
         models/controller_gains.json     best gains per controller family and activity limit

Pseudo-code:
    nominal = controller form of the Heating model; plants = Heating+Profile model driven by
              30 training shots (nominal scenario, real model error as disturbance)
    for every gain setting of every family: simulate all 30 plants -> mean RMS error, mean activity
    for each activity limit b in (0.25, 0.5, 1) V/ms and each family:
        chosen gains = smallest mean error among settings with activity <= b
"""

from __future__ import annotations

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ipctrl.control.adaptive import CEController, NominalModel, PIDController  
from ipctrl.control.plant import make_plant, metrics, simulate  
from ipctrl.pipeline import HEATING, HEATING_PROFILE, RESULTS, load_models, load_shots, save_gains  

U_MAX = 10.0                                    # supply limit +-10 V
THETA_BOX = (np.array([-5.0, -2.0, -5.0, -5.0]), np.array([5.0, 2.0, 5.0, 5.0]))   # projection box
BUDGETS = [0.25, 0.5, 1.0]                      # actuator-activity limits [V/ms]
FAMILIES = ["PID", "Fixed-parameter", "Adaptive (Lyapunov)"]


def configs(nom: NominalModel):
    """Gain grids of the three controller families.  Output: list of (family, params dict).

    Gains are expressed relative to the closed-loop rate k [1/s]:
        PID: kp = k/g0, ki = {5..200} k/g0, kd = {0, 2e-3} k/g0
        fixed-parameter: k;   adaptive: k, Gamma in {2..2000}, sigma in {0, 0.5}
    """
    out = []
    for k, kp_mult, ki_ratio, kd in itertools.product([6, 12, 25, 50, 100, 200, 400, 800, 1600], [1.0],
                                                      [5, 20, 50, 100, 200], [0.0, 2e-3]):
        out.append(("PID", dict(kp=kp_mult * k / nom.g0, ki=ki_ratio * k / nom.g0, kd=kd * k / nom.g0)))
    for k in [6, 12, 25, 50, 100, 200, 400, 800, 1600]:
        out.append(("Fixed-parameter", dict(k=k)))
    for k, g, s in itertools.product([6, 12, 25, 50, 100, 200, 400, 800, 1600], [2, 5, 20, 100, 500, 2000], [0.0, 0.5]):
        out.append(("Adaptive (Lyapunov)", dict(k=k, gamma=g, sigma=s)))
    return out


def build(family, params, nom):
    """Controller object for a family name and its gains (shared with script 06)."""
    if family == "PID":
        return PIDController(u_max=U_MAX, **params)
    if family == "Fixed-parameter":
        return CEController(nom, k=params["k"], u_max=U_MAX)
    return CEController(nom, k=params["k"], gamma=np.full(4, params["gamma"]), sigma=params["sigma"],
                        u_max=U_MAX, theta_box=THETA_BOX)


def _run(args):
    """One closed-loop simulation (worker function): returns the metrics dict."""
    family, params, nom, plant = args
    ip, u = simulate(plant, build(family, params, nom))
    return metrics(plant, ip, u)


def evaluate(cfgs, plants, nom, workers=4) -> pd.DataFrame:
    """Simulate every (family, params) on every plant.  Output: one row per run."""
    jobs = [(f, p, nom, pl) for (f, p) in cfgs for pl in plants]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_run, jobs, chunksize=8))
    return pd.DataFrame([dict(family=f, params=str(p), shot=pl.shot, **m)
                         for (f, p, _, pl), m in zip(jobs, res)])


def nominal_and_plant_models():
    """Controller nominal model (from Heating) and plant model (Heating+Profile), random split."""
    models = load_models("random")
    return NominalModel.from_A1(models[HEATING].W), models[HEATING_PROFILE]


def main():
    """Entry point: parse the command-line arguments (see module docstring) and run the steps above."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-tune", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    nom, a2 = nominal_and_plant_models()
    train = load_shots("random", "train")
    rng = np.random.default_rng(0)
    tune_shots = [train[i] for i in rng.choice(len(train), a.n_tune, replace=False)]
    plants = [make_plant(sd, a2, "nominal") for sd in tune_shots]
    tun = evaluate(configs(nom), plants, nom, a.workers)
    agg = tun.groupby(["family", "params"])[["rms_err_kA", "rms_du_V_per_ms", "sat_frac"]].mean().reset_index()
    RESULTS.mkdir(exist_ok=True)
    agg.to_csv(RESULTS / "closed_loop_tuning.csv", index=False)
    gains = {}
    for b in BUDGETS:
        gains[b] = {}
        for fam, g in agg.groupby("family"):
            ok = g[g.rms_du_V_per_ms <= b]
            if not len(ok):
                raise RuntimeError(f"{fam}: no configuration meets the {b} V/ms limit; extend its grid")
            best = ok.nsmallest(1, "rms_err_kA").iloc[0]
            gains[b][fam] = eval(best.params, {"np": np})   # params stored as str(dict)
            print(f"limit {b:.2f} V/ms | {fam:20s} {best.params}: tuning error {best.rms_err_kA:.2f} kA, "
                  f"activity {best.rms_du_V_per_ms:.3f}")
    print("saved", save_gains(gains))


if __name__ == "__main__":
    main()
