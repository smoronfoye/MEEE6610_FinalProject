"""Step 1 (training pipeline): select shots, download the needed signals, align them and save.

Author: om2425 (Oluwaseyi Moronfoye)

Usage:
    python scripts/01_build_dataset.py [--train 300] [--val 50] [--test 100] [--workers 8] [--seed 0]

Arguments:
    --train/--val/--test  number of shots drawn per split from each TokaMark protocol (only used
                          if data/selection.csv does not exist; the committed selection is reused)
    --workers             parallel download threads
    --seed                random seed of the shot selection

Inputs : TokaMark metadata (data/metadata/, downloaded once from GitHub) and the FAIR-MAST/TokaMark
         zarr stores at https://s3.echo.stfc.ac.uk/mast/tokamark/v1/<shot>.zarr (cached in data/cache/).
Outputs: data/selection.csv        shot_id, protocol, split
         data/processed/<shot>.npz  aligned 4 kHz signals + derived quantities (one file per shot)
         data/shot_quality.csv      per-shot quality metrics and the keep/drop decision
         data/dataset_summary.csv   shot counts per protocol/split and l_i statistics

Pseudo-code:
    selection = read data/selection.csv, or sample it from the TokaMark splits
    for every selected shot (in parallel): if no processed file, download -> build_shot -> save
    quality report per shot; keep = no error, plasma phase >= 80 ms, peak Ip >= 200 kA, NaN <= 5 %
    write the summary table (counts, l_i 10/50/90 % over plasma-phase samples)
"""

from __future__ import annotations

import argparse
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ipctrl.data.fairmast import load_shot  
from ipctrl.data.preprocess import build_shot, load_processed, quality_report  
from ipctrl.data.splits import select_shots  
from ipctrl.pipeline import DATA, PROC  

# Quality thresholds for keeping a shot.
MIN_PLASMA_S = 0.08
MIN_IP_KA = 200.0
MAX_NAN_FRAC = 0.05


def process(shot: int) -> dict:
    """Build (or reload) one processed shot and return its quality report.

    Input : shot number.   Output: quality dict, or {'shot', 'error'} if it failed.
    """
    out = PROC / f"{shot}.npz"
    try:
        if out.exists():
            sd = load_processed(out)
        else:
            sd = build_shot(load_shot(shot))
            if sd is None:
                return {"shot": shot, "error": "missing required signal"}
            np.savez_compressed(out, **sd.to_npz_dict())
        return quality_report(sd)
    except Exception as e:  # keep going; record the failure
        return {"shot": shot, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc(limit=2)}


def summary(sel: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    """Shot counts per protocol/split and l_i 10/50/90 percentiles over plasma-phase samples
    (10-90 % range: about 0.63-1.42)."""
    m = sel.merge(q[["shot", "keep", "nbi"]], left_on="shot_id", right_on="shot", how="left")
    tab = m.groupby(["protocol", "split"]).agg(selected=("shot_id", "size"), kept=("keep", "sum"),
                                               with_nbi=("nbi", "sum")).reset_index()
    li = []
    for s in sorted(sel.shot_id.unique()):
        sd = load_processed(PROC / f"{s}.npz")
        v = sd.eq.get("li", np.array([]))[sd.mask_plasma]
        li.append(v[np.isfinite(v)])
    li = np.concatenate(li)
    p10, p50, p90 = np.percentile(li, [10, 50, 90])
    tab["distinct_shots"] = sel.shot_id.nunique()
    tab["li_p10"], tab["li_median"], tab["li_p90"] = p10, p50, p90
    return tab


def main():
    """Entry point: parse the command-line arguments (see module docstring) and run the steps above."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=int, default=300)
    ap.add_argument("--val", type=int, default=50)
    ap.add_argument("--test", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    PROC.mkdir(parents=True, exist_ok=True)
    sel_path = DATA / "selection.csv"
    if sel_path.exists():
        sel = pd.read_csv(sel_path)
    else:
        sel = select_shots({"train": args.train, "val": args.val, "test": args.test}, seed=args.seed)
        sel.to_csv(sel_path, index=False)
    shots = sorted(sel.shot_id.unique())
    print(f"{len(shots)} unique shots selected")

    reports = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(process, int(s)): s for s in shots}
        for i, f in enumerate(as_completed(futs), 1):
            reports.append(f.result())
            if i % 100 == 0 or i == len(shots):
                n_err = sum("error" in r for r in reports)
                print(f"  {i}/{len(shots)} done ({n_err} errors)", flush=True)

    q = pd.DataFrame(reports)
    if "error" not in q:
        q["error"] = np.nan
    q["keep"] = (
        q["error"].isna()
        & (q["plasma_duration_s"] >= MIN_PLASMA_S)
        & (q["ip_max_kA"] >= MIN_IP_KA)
        & (q["nan_frac"] <= MAX_NAN_FRAC)
    )
    q = q.drop(columns=[c for c in ["tb"] if c in q]).sort_values("shot")
    q.to_csv(DATA / "shot_quality.csv", index=False)
    tab = summary(sel, q)
    tab.to_csv(DATA / "dataset_summary.csv", index=False)
    print(tab.round(3).to_string(index=False))
    errs = q[q["error"].notna()]
    if len(errs):
        print(f"\n{len(errs)} shots failed, e.g.:\n", errs[["shot", "error"]].head())


if __name__ == "__main__":
    main()
