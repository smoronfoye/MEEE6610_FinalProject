"""Step 4 (testing pipeline): TokaMark Task 2-1 evaluation of the trained forecasting models.

Author: om2425 (Oluwaseyi Moronfoye).

Usage:
    python scripts/04_evaluate_forecasts.py --split test [--protocol both]

Arguments:
    --split     'val' (model development) or 'test' (held-out shots)
    --protocol  random | temporal | both (default)

Inputs : models/forecast_<protocol>.pkl, data/processed/*.npz.
Outputs (results/):
    nrmse_<protocol>_<split>.csv                  mean NRMSE per model, scope ('plasma', 'all') x signal
    nrmse_per_shot_<protocol>_<split>_<scope>.csv per-shot NRMSE (for confidence intervals, paired tests)
    coil_rmse_<protocol>_<split>.csv              per-coil RMS error [kA] in the plasma phase, per shot
    quench_share_<protocol>_<split>.csv           share of each model's squared Ip error from quench windows

Pseudo-code:
    for protocol: load models; for each evaluation shot:
        ks = Task 2-1 windows; inside = windows whose forecast lies in the plasma phase
        for each model: forecasts = model.predict(shot, ks)
            add per-shot RMSE to the 'all' scope (all ks) and 'plasma' scope (inside ks)
            accumulate per-coil squared errors (inside) and Ip squared errors (inside / quench)
    write the tables
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ipctrl.eval.metrics import NRMSEAccumulator  
from ipctrl.eval.windows import task21_windows  
from ipctrl.models.common import true_outputs, windows_inside_plasma  
from ipctrl.pipeline import PROTOCOLS, RESULTS, load_models, load_shots  

CURRENTS = ["ip", "sol_current", "coil_current"]


def run(protocol: str, split: str):
    """Evaluate all models of one protocol on one split and write the result files."""
    t0 = time.time()
    models = load_models(protocol)
    shots = load_shots(protocol, split)
    accs = {"all": NRMSEAccumulator(protocol), "plasma": NRMSEAccumulator(protocol)}
    coil_rows, sse = [], {}
    for sd in shots:
        ks = task21_windows(sd).k
        if not ks.size:
            continue
        inside = windows_inside_plasma(sd, ks)
        truth = true_outputs(sd, ks)
        for name, m in models.items():
            pred = m.predict(sd, ks)
            for sig in CURRENTS:
                if sig not in pred:
                    continue
                accs["all"].add(name, sig, sd.shot, truth[sig], pred[sig])
                if inside.any():
                    accs["plasma"].add(name, sig, sd.shot, truth[sig][inside], pred[sig][inside])
            # where does the Ip error come from? plasma-phase windows vs quench windows
            e2 = np.nansum((pred["ip"] - truth["ip"]) ** 2, axis=1)
            s = sse.setdefault(name, [0.0, 0.0])
            s[0] += e2[inside].sum()
            s[1] += e2[~inside].sum()
            if "coil_current" in pred and inside.any():
                err = pred["coil_current"][inside] - truth["coil_current"][inside]   # (n, 100, 10)
                rms = np.sqrt(np.nanmean(err ** 2, axis=(0, 1))) / 1e3
                coil_rows += [dict(model=name, shot=sd.shot, coil=c, rmse_kA=v)
                              for c, v in zip(sd.coil_names, rms)]
    RESULTS.mkdir(exist_ok=True)
    tabs = []
    for scope, acc in accs.items():
        tab = acc.summary()[CURRENTS].reindex(list(models))
        tab.columns = pd.MultiIndex.from_product([[scope], tab.columns])
        tabs.append(tab)
        acc.per_shot().assign(scope=scope).to_csv(RESULTS / f"nrmse_per_shot_{protocol}_{split}_{scope}.csv",
                                                  index=False)
    tab = pd.concat(tabs, axis=1)
    tab.to_csv(RESULTS / f"nrmse_{protocol}_{split}.csv")
    pd.DataFrame(coil_rows).to_csv(RESULTS / f"coil_rmse_{protocol}_{split}.csv", index=False)
    pd.DataFrame([dict(model=k, sse_plasma=v[0], sse_quench=v[1], quench_share=v[1] / (v[0] + v[1]))
                  for k, v in sse.items()]).to_csv(RESULTS / f"quench_share_{protocol}_{split}.csv", index=False)
    show = tab.copy()
    show.index = [i[:34] for i in show.index]
    print(f"[{protocol}/{split}] {len(shots)} shots, {time.time() - t0:.0f}s")
    print(show.round(4).to_string())


def main():
    """Entry point: parse the command-line arguments (see module docstring) and run the steps above."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--protocol", default="both", choices=["random", "temporal", "both"])
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    for p in (PROTOCOLS if a.protocol == "both" else [a.protocol]):
        run(p, a.split)


if __name__ == "__main__":
    main()
