"""TokaMark train/val/test splits, signal availability and NRMSE normalisation constants.

The official TokaMark shot-level splits are reused so the numbers are comparable with the
published Task 2-1 baselines. The metadata files (CSV/YAML) come from the open-source TokaMark
repository (https://github.com/UKAEA-IBM-STFC-Fusion-FMs/tokamark) and are cached in
data/metadata/ (included in the submission).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
META_DIR = ROOT / "data" / "metadata"
RAW = "https://raw.githubusercontent.com/UKAEA-IBM-STFC-Fusion-FMs/tokamark/main/src"
FILES = {
    "random": f"{RAW}/tokamark/metadata/TokaMark_data_splits.csv",
    "temporal": f"{RAW}/tokamark/metadata/TokaMark_temporal_data_splits.csv",
    "availability": f"{RAW}/MAST_tools/metadata/signal_availability.csv",
    "stats_random": f"{RAW}/tokamark/metadata/random_split_signals_stats.yaml",
    "stats_temporal": f"{RAW}/tokamark/metadata/temporal_split_signals_stats.yaml",
}

# TokaMark signal names this project needs in every selected shot.
REQUIRED_SIGNALS = [
    "summary-ip", "pulse_schedule-i_plasma", "pf_active-coil_current",
    "pf_active-solenoid_current", "pf_active-coil_voltage", "magnetics-flux_loop_flux",
    "equilibrium-li",
]


def fetch(name: str) -> Path:
    """Local path of a TokaMark metadata file, downloading it once if absent.

    Input : key of FILES.   Output: path under data/metadata/.
    """
    META_DIR.mkdir(parents=True, exist_ok=True)
    url = FILES[name]
    path = META_DIR / url.rsplit("/", 1)[1]
    if not path.exists():
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def load_split(protocol: str = "random") -> pd.DataFrame:
    """Official TokaMark split.  Input: 'random' | 'temporal'.  Output: DataFrame shot_id, split."""
    df = pd.read_csv(fetch(protocol))
    df["split"] = np.select([df.train, df.val, df.test], ["train", "val", "test"], default="none")
    return df[["shot_id", "split"]]


def campaigns() -> pd.DataFrame:
    """MAST campaign (M5..M9) of every shot.  Output: DataFrame shot_id, campaign."""
    return pd.read_csv(fetch("temporal"))[["shot_id", "campaign"]]


def signal_std(signal: str, protocol: str = "random") -> float:
    """TokaMark global standard deviation sigma_s used to turn RMSE into NRMSE.

    Input : TokaMark signal name (e.g. 'summary-ip'), protocol.   Output: float sigma_s.
    """
    import yaml

    stats = yaml.safe_load(fetch(f"stats_{protocol}").read_text())
    return float(stats[signal]["std"])


def select_shots(n_per_split: dict, seed: int = 0) -> pd.DataFrame:
    """Randomly sample shots for both protocols among shots that have all required signals.

    Input : {'train': n, 'val': n, 'test': n}, random seed.
    Output: long DataFrame shot_id, protocol, split (written to data/selection.csv).
    Pseudo-code:
        ok = shots whose availability row has every REQUIRED_SIGNALS entry
        for protocol in (random, temporal): for split: pick n shots of that split from ok
    """
    avail = pd.read_csv(fetch("availability"))
    ok = avail.loc[avail[REQUIRED_SIGNALS].all(axis=1), "shot_id"]
    rng = np.random.default_rng(seed)
    rows = []
    for protocol in ("random", "temporal"):
        sp = load_split(protocol)
        sp = sp[sp.shot_id.isin(ok)]
        for split, n in n_per_split.items():
            pool = sp.loc[sp.split == split, "shot_id"].to_numpy()
            pick = rng.choice(pool, size=min(n, pool.size), replace=False)
            rows += [(int(s), protocol, split) for s in np.sort(pick)]
    return pd.DataFrame(rows, columns=["shot_id", "protocol", "split"])
