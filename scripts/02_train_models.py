"""Step 2 (training pipeline): fit every forecasting model on the training shots and save it.

Author: om2425 (Oluwaseyi Moronfoye)

Usage:
    python scripts/02_train_models.py [--protocol random|temporal|both]

Arguments:
    --protocol  which TokaMark protocol(s) to train for (default: both)

Inputs : data/processed/*.npz, data/selection.csv (300 training shots per protocol).
Outputs: models/forecast_<protocol>.pkl      dict model name -> fitted model
         results/model_params_<protocol>.json identified physical parameters (L_p, R_p, ...)

Models (display name / code name):
    Mean                  MeanModel (published TokaMark training means)
    Persistence           PersistenceModel
    ARX                   ARXModel (ridge)
    Coil-circuit          CircuitModelB(use_nbi=False)
    Transformer           TransformerModelAB(use_nbi=True)
    Basic / Heating / Heating+Profile   PlasmaModelA("A0" / "A1" / "A2")

Pseudo-code:
    for protocol: shots = training shots; windows = Task 2-1 windows of each shot
                  for each model: model.fit(shots, windows)
                  pickle all models; write physical parameters
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ipctrl.eval.windows import task21_windows  
from ipctrl.models.baselines import ARXModel, MeanModel, PersistenceModel  
from ipctrl.models.circuit import CircuitModelB, PlasmaModelA, TransformerModelAB  
from ipctrl.pipeline import PROTOCOLS, RESULTS, load_shots, save_models, to_builtin  


def make_models(protocol: str) -> list:
    """Untrained instances of every model compared."""
    return [MeanModel(protocol), PersistenceModel(), ARXModel(), CircuitModelB(use_nbi=False),
            TransformerModelAB(use_nbi=True), PlasmaModelA("A0"), PlasmaModelA("A1"), PlasmaModelA("A2")]


def physical_params(models: dict) -> dict:
    """Interpretable parameters of the fitted physics models"""
    out = {}
    for name, m in models.items():
        if isinstance(m, PlasmaModelA):
            out[name] = m.physical_params()
        elif isinstance(m, TransformerModelAB):
            out[name] = {"m_solenoid": float(m.m[0]), "m_coils": [round(float(v), 4) for v in m.m[1:]],
                         "r_per_s": float(-m.r), "beta_nbi": [float(v) for v in m.th]}
        elif isinstance(m, CircuitModelB):
            ev = m.eig.real
            out[name] = {"n_train_rows": [int(v) for v in m.n_train],
                         "slowest_tau_ms": float(1e3 / np.min(np.abs(ev[ev < 0]))) if (ev < 0).any() else None,
                         "fastest_tau_ms": float(1e3 / np.max(np.abs(ev)))}
    return to_builtin(out)


def main():
    """Entry point: parse the command-line arguments (see module docstring) and run the steps above."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", default="both", choices=["random", "temporal", "both"])
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    for protocol in (PROTOCOLS if a.protocol == "both" else [a.protocol]):
        train = load_shots(protocol, "train")
        windows = [task21_windows(sd).k for sd in train]
        print(f"[{protocol}] {len(train)} training shots, {sum(w.size for w in windows)} windows")
        models = {}
        for m in make_models(protocol):
            t0 = time.time()
            models[m.name] = m.fit(train, windows)
            print(f"  fitted {m.name:72s} {time.time() - t0:5.1f}s")
        print("  saved", save_models(models, protocol))
        params = physical_params(models)
        (RESULTS / f"model_params_{protocol}.json").write_text(json.dumps(params, indent=2))


if __name__ == "__main__":
    main()
