"""Step 6 (testing pipeline): closed-loop comparison of PID, fixed-parameter and adaptive control.

Author: om2425 (Oluwaseyi Moronfoye).

Usage:
    python scripts/06_closed_loop_test.py [--workers 4]

Arguments:
    --workers  parallel simulation processes

Inputs : models/forecast_random.pkl, models/controller_gains.json (from script 03), the 100
         random-split test shots.
Outputs (results/):
    closed_loop_test.csv          one row per (activity limit, scenario, controller, shot)
    closed_loop_test_summary.csv  mean metrics per limit / scenario / controller   (tables/tab_closed_loop.csv)
    closed_loop_test_paired.csv   adaptive vs each other controller: mean difference, share of shots
                                  where adaptive is better, Wilcoxon p-value

Pseudo-code:
    for scenario in (nominal, drift, step): one simulated plasma per test shot
    for each activity limit: simulate the three tuned controllers on every plant; collect metrics
    paired comparison per shot
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ipctrl.control.plant import make_plant  
from ipctrl.pipeline import RESULTS, load_gains, load_shots  

SCENARIOS = ["nominal", "drift", "step"]


def tuning_module():
    """Import scripts/03_tune_controllers.py (controller factory, simulation helpers)."""
    spec = importlib.util.spec_from_file_location("tune", ROOT / "scripts" / "03_tune_controllers.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tune"] = mod          # so worker processes can unpickle its functions
    spec.loader.exec_module(mod)
    return mod


def main():
    """Entry point: parse the command-line arguments (see module docstring) and run the steps above."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    T = tuning_module()
    nom, a2 = T.nominal_and_plant_models()
    gains = load_gains()
    test = load_shots("random", "test")
    plants = {sc: [make_plant(sd, a2, sc) for sd in test] for sc in SCENARIOS}
    rows = []
    for b, chosen in gains.items():
        for sc in SCENARIOS:
            df = T.evaluate(list(chosen.items()), plants[sc], nom, a.workers)
            rows.append(df.assign(scenario=sc, budget=b))
    res = pd.concat(rows)
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "closed_loop_test.csv", index=False)
    summ = res.groupby(["budget", "scenario", "family"])[["rms_err_kA", "rms_err_flat_kA", "max_err_kA",
                                                           "rms_du_V_per_ms", "sat_frac"]].mean()
    summ.to_csv(RESULTS / "closed_loop_test_summary.csv")
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string())
    stats = []
    for (b, sc), g0 in res.groupby(["budget", "scenario"]):
        g = g0.pivot_table(index="shot", columns="family", values="rms_err_kA")
        for other in ["PID", "Fixed-parameter"]:
            d = g["Adaptive (Lyapunov)"] - g[other]
            stats.append(dict(budget=b, scenario=sc, versus=other, mean_diff_kA=d.mean(),
                              frac_adaptive_better=np.mean(d < 0), wilcoxon_p=wilcoxon(d).pvalue))
    st = pd.DataFrame(stats)
    st.to_csv(RESULTS / "closed_loop_test_paired.csv", index=False)
    print(st.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
