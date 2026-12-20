"""Paths and helpers shared by the scripts in scripts/ (loading shots, saving trained models).

Author: om2425 (Oluwaseyi Moronfoye).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ipctrl.data.preprocess import load_processed

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PROC = DATA / "processed"          # one preprocessed .npz file per shot
MODELS = ROOT / "models"           # trained models (pickles) and tuned controller gains
RESULTS = ROOT / "results"         # CSV results of the testing scripts
FIGURES = ROOT / "figures"         # result figures (PNG)
TABLES = ROOT / "tables"           # result tables (CSV)
PROTOCOLS = ("random", "temporal")

# Short display names (used in figures/tables) for the internal model names
DISPLAY_NAME = {
    "Mean": "Mean", "Persistence": "Persistence", "ARX (ridge)": "ARX",
    "B: linear circuit": "Coil-circuit", "A+B: transformer circuit + NBI": "Transformer",
    "A0: plasma circuit (constant L_p, R_p), measured V_loop": "Basic",
    "A1: plasma circuit (+ NBI-dependent resistance), measured V_loop": "Heating",
    "A2: plasma circuit (+ NBI + l_i-dependent inductance), measured V_loop": "Heating+Profile",
}
TRANSFORMER = "A+B: transformer circuit + NBI"
HEATING = "A1: plasma circuit (+ NBI-dependent resistance), measured V_loop"
HEATING_PROFILE = "A2: plasma circuit (+ NBI + l_i-dependent inductance), measured V_loop"


def selection() -> pd.DataFrame:
    """The shot selection used in all experiments (data/selection.csv: shot_id, protocol, split)."""
    return pd.read_csv(DATA / "selection.csv")


def load_shots(protocol: str, split: str, sel: pd.DataFrame | None = None) -> list:
    """Load the processed shots of one protocol/split.

    Input : protocol 'random'|'temporal', split 'train'|'val'|'test'.   Output: list of ShotData.
    """
    sel = selection() if sel is None else sel
    ids = sel.loc[(sel.protocol == protocol) & (sel.split == split), "shot_id"]
    return [load_processed(PROC / f"{s}.npz") for s in ids]


def save_models(models: dict, protocol: str) -> Path:
    """Pickle a dict name -> fitted model to models/forecast_<protocol>.pkl."""
    MODELS.mkdir(exist_ok=True)
    path = MODELS / f"forecast_{protocol}.pkl"
    with open(path, "wb") as f:
        pickle.dump(models, f)
    return path


def load_models(protocol: str) -> dict:
    """Load the fitted models written by scripts/02_train_models.py (dict name -> model)."""
    path = MODELS / f"forecast_{protocol}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/run_training.sh (or 02_train_models.py) first")
    with open(path, "rb") as f:
        return pickle.load(f)


def save_gains(gains: dict) -> Path:
    """Save tuned controller gains {budget: {family: params}} to models/controller_gains.json."""
    MODELS.mkdir(exist_ok=True)
    path = MODELS / "controller_gains.json"
    path.write_text(json.dumps({str(b): g for b, g in gains.items()}, indent=2))
    return path


def load_gains() -> dict:
    """Load the tuned controller gains: {budget (float): {family: params dict}}."""
    path = MODELS / "controller_gains.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/03_tune_controllers.py first")
    return {float(b): g for b, g in json.loads(path.read_text()).items()}


def to_builtin(x):
    """Convert numpy scalars/arrays inside nested containers to plain Python (for JSON)."""
    if isinstance(x, dict):
        return {k: to_builtin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_builtin(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x
