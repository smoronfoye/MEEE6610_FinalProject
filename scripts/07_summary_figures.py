"""Step 7 (testing pipeline): summary figures, result tables and summary statistics.

Author: om2425 (Oluwaseyi Moronfoye).

Usage:
    python scripts/07_summary_figures.py            (no arguments; reads only results/*.csv)

Inputs : results of scripts 01 and 04-06 (val and test).
Outputs:
    figures/fig_ip_test.png                  Ip NRMSE on the test shots, 95 % bootstrap CIs
    figures/fig_campaign.png                 plasma-phase Ip NRMSE by MAST campaign
    tables/tab_currents.csv                  Ip and solenoid NRMSE of all models
    tables/tab_closed_loop.csv               closed-loop tracking error
    results/summary_numbers.csv              summary statistics with bootstrap CIs and their source

Pseudo-code:
    boot(x): mean of x and the 2.5/97.5 % percentiles of 5000 bootstrap means over shots
    figures: bars = boot(per-shot NRMSE) per model and scope; published CNN/CNN-LSTM as lines
    tables : read the summary CSVs and write one tidy CSV per table
    numbers: compute each summary statistic from the per-shot CSVs and record it
"""

from __future__ import annotations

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
from ipctrl.data.splits import campaigns  
from ipctrl.pipeline import (DATA, FIGURES, HEATING, HEATING_PROFILE, DISPLAY_NAME, RESULTS, TABLES,  
                             PROTOCOLS, TRANSFORMER)

S.apply()
C = S.C
TABLES.mkdir(parents=True, exist_ok=True)
ARX = "ARX (ridge)"
PUB = {  # TokaMark paper (arXiv:2602.10132v3), Task 2-1, all windows; persistence not reported for 2-1
    "random": {"ip": {"Mean": 0.979, "CNN": 0.282, "CNN+LSTM": 0.143},
               "sol_current": {"Mean": 0.854, "CNN": 0.125, "CNN+LSTM": 0.088}},
    "temporal": {"ip": {"Mean": 0.773, "CNN": 1.293, "CNN+LSTM": 0.235},
                 "sol_current": {"Mean": 0.853, "CNN": 1.045, "CNN+LSTM": 0.200}},
}
RNG = np.random.default_rng(0)
numbers: list[dict] = []


def boot(x, n=5000):
    """Mean and 95 % percentile-bootstrap CI over shots.  Input: per-shot values.  Output: (m, lo, hi)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    m = RNG.choice(x, (n, x.size)).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def per_shot(protocol, scope, split="test"):
    """Per-shot NRMSE table written by script 04."""
    return pd.read_csv(RESULTS / f"nrmse_per_shot_{protocol}_{split}_{scope}.csv")


def record(quantity, value, lo=np.nan, hi=np.nan, source=""):
    """Add one summary statistic to results/summary_numbers.csv."""
    numbers.append(dict(quantity=quantity, value=value, ci_lo=lo, ci_hi=hi, source=source))


# ---------------------------------------------------------------- figures
def fig_ip_test():
    """Figure fig_ip_test: Ip NRMSE of four forecasters, both splits, plasma phase and all windows."""
    models = ["Persistence", ARX, TRANSFORMER, HEATING_PROFILE]
    labels = ["Pers.", "ARX", "Transf.", "Heat.+\nProf.*"]
    fig, axes = plt.subplots(1, 2, figsize=(S.COL1, 2.3), sharey=True)
    for ax, protocol in zip(axes, ["random", "temporal"]):
        x = np.arange(len(models))
        for j, (scope, col, name) in enumerate([("plasma", C["blue"], "plasma phase"),
                                                 ("all", C["orange"], "all windows")]):
            d = per_shot(protocol, scope)
            d = d[d.signal == "ip"]
            st = [boot(d[d.model == m].nrmse) for m in models]
            for m, s in zip(models, st):
                record(f"Ip NRMSE {DISPLAY_NAME[m]} ({protocol}, {scope})", *s, source="nrmse_per_shot (test)")
            mean = np.array([s[0] for s in st])
            err = np.array([[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]])
            ax.bar(x + (j - 0.5) * 0.4, mean, 0.38, color=col, label=name,
                   yerr=err, error_kw=dict(lw=0.8, capsize=1.5, ecolor=C["text"]))
        for k, ls in [("CNN+LSTM", "--"), ("CNN", ":")]:
            v = PUB[protocol]["ip"][k]
            if v < 0.4:
                ax.axhline(v, color=C["violet"], ls=ls, lw=1)
                ax.text(-0.45, v + 0.004, f"{k}", color=C["text"], fontsize=6, ha="left", va="bottom")
        ax.set_xticks(x, labels, fontsize=6)
        ax.set_title(f"{protocol} split, test")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("$I_p$ NRMSE")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="lower center", frameon=False)
    fig.tight_layout(pad=0.3, rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURES / "fig_ip_test.png")
    plt.close(fig)


def fig_campaign():
    """Figure fig_campaign: plasma-phase Ip NRMSE per campaign (ARX, Transformer, Heating+Profile)."""
    camp = campaigns()
    p = pd.concat([per_shot(prot, "plasma").assign(protocol=prot) for prot in ["random", "temporal"]])
    p = p[p.signal == "ip"].merge(camp, left_on="shot", right_on="shot_id")
    models = [(ARX, "ARX", C["orange"]), (TRANSFORMER, "Transformer", C["blue"]),
              (HEATING_PROFILE, "Heating+Profile*", C["aqua"])]
    groups = [("random", c) for c in ["M5", "M6", "M7", "M8", "M9"]] + [("temporal", c) for c in ["M8", "M9"]]
    fig, ax = plt.subplots(figsize=(S.COL1, 2.1))
    x = np.arange(len(groups)) + np.array([0] * 5 + [0.6] * 2)
    for j, (m, lab, col) in enumerate(models):
        st = []
        for prot, cp in groups:
            st.append(boot(p[(p.model == m) & (p.protocol == prot) & (p.campaign == cp)].nrmse))
            record(f"Ip NRMSE {lab.rstrip('*')} ({prot}, plasma, {cp})", *st[-1], source="nrmse_per_shot (test)")
        mean = np.array([s[0] for s in st])
        err = np.array([[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]])
        ax.bar(x + (j - 1) * 0.27, mean, 0.25, color=col, label=lab, yerr=err,
               error_kw=dict(lw=0.6, capsize=1, ecolor=C["text"]))
    n = [p[(p.protocol == a) & (p.campaign == b)].shot.nunique() for a, b in groups]
    ax.set_xticks(x, [f"{b}\n{'rand.' if a == 'random' else 'temp.'}\nn={k}" for (a, b), k in zip(groups, n)],
                  fontsize=6)
    ax.axvline(4.8, color=C["grey"], lw=0.8)
    ax.set_ylabel("$I_p$ NRMSE (plasma phase)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=6)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGURES / "fig_campaign.png")
    plt.close(fig)


# ------------------------------------------------------------------- result tables (CSV)
def tab_currents():
    """Table tables/tab_currents.csv: Ip / solenoid NRMSE on the test shots.

    Output columns: signal, model, source, random_plasma, random_all, temporal_plasma, temporal_all
    Pseudo-code:
        for signal in (ip, sol_current):
            for each of my models: read mean NRMSE from results/nrmse_<protocol>_test.csv
                                   (plasma-phase and all-window scope, both protocols)
            add the published TokaMark baselines (Mean, CNN, CNN-LSTM; all windows only)
    """
    rows = ["Mean", "Persistence", ARX, "B: linear circuit", TRANSFORMER, HEATING_PROFILE]
    data = {p: pd.read_csv(RESULTS / f"nrmse_{p}_test.csv", header=[0, 1], index_col=0) for p in PROTOCOLS}
    out = []
    for sig in ["ip", "sol_current"]:
        for r in rows:
            rec = dict(signal=sig, model=DISPLAY_NAME[r], source="this work")
            for p in PROTOCOLS:
                for scope in ["plasma", "all"]:
                    rec[f"{p}_{scope}"] = data[p][(scope, sig)].get(r, np.nan)
            if any(np.isfinite(rec[f"{p}_{sc}"]) for p in PROTOCOLS for sc in ["plasma", "all"]):
                out.append(rec)
        for k in ["Mean", "CNN", "CNN+LSTM"]:
            out.append(dict(signal=sig, model=k, source="TokaMark (published)",
                            random_plasma=np.nan, random_all=PUB["random"][sig][k],
                            temporal_plasma=np.nan, temporal_all=PUB["temporal"][sig][k]))
    pd.DataFrame(out).round(4).to_csv(TABLES / "tab_currents.csv", index=False)


def tab_closed_loop():
    """Table tables/tab_closed_loop.csv: closed-loop RMS tracking error on the test shots.

    Output columns: budget_V_per_ms, controller, then for each scenario (nominal, drift, step):
        <scenario>_rms_err_kA          mean RMS tracking error over the 100 test shots
        <scenario>_pct_adaptive_better share of shots where the adaptive controller beats this one
                                       (empty for the adaptive controller itself)
    """
    s = pd.read_csv(RESULTS / "closed_loop_test_summary.csv")
    pr = pd.read_csv(RESULTS / "closed_loop_test_paired.csv")
    fam = [("Adaptive (Lyapunov)", "Adaptive"), ("Fixed-parameter", "Fixed-parameter"), ("PID", "PID")]
    out = []
    for b in [0.25, 0.5, 1.0]:
        for f, lab in fam:
            rec = dict(budget_V_per_ms=b, controller=lab)
            for scn in ["nominal", "drift", "step"]:
                r = s[(s.budget == b) & (s.scenario == scn) & (s.family == f)]
                rec[f"{scn}_rms_err_kA"] = round(float(r.rms_err_kA.iloc[0]), 3)
                q = pr[(pr.budget == b) & (pr.scenario == scn) & (pr.versus == f)]
                rec[f"{scn}_pct_adaptive_better"] = round(100 * float(q.frac_adaptive_better.iloc[0])) \
                    if len(q) else np.nan
            out.append(rec)
    df = pd.DataFrame(out)
    pct = [c for c in df if c.endswith("pct_adaptive_better")]
    df[pct] = df[pct].astype("Int64")                      # whole percentages; empty for Adaptive
    df.to_csv(TABLES / "tab_closed_loop.csv", index=False)


# ------------------------------------------------------------ numbers quoted in the text
def text_numbers():
    """Summary statistics that are not read directly off a table/figure."""
    ds = pd.read_csv(DATA / "dataset_summary.csv").iloc[0]
    record("distinct shots", ds.distinct_shots, source="dataset_summary.csv")
    record("l_i median (10th-90th percentile range)", ds.li_median, ds.li_p10, ds.li_p90, source="dataset_summary.csv")
    # Transformer better than ARX (plasma phase, random test)
    for prot in ["random", "temporal"]:
        t = per_shot(prot, "plasma")
        t = t[t.signal == "ip"].pivot_table(index="shot", columns="model", values="nrmse")
        record(f"share of shots Transformer < ARX, Ip plasma ({prot})", np.mean(t[TRANSFORMER] < t[ARX]),
               source="nrmse_per_shot (test)")
    # quench windows: share of squared Ip error (validation shots)
    for prot in ["random", "temporal"]:
        q = pd.read_csv(RESULTS / f"quench_share_{prot}_val.csv").set_index("model").quench_share
        sub = q[["Persistence", ARX, TRANSFORMER, HEATING]]
        record(f"quench share of squared Ip error, min-max over models ({prot}, val)", sub.median(),
               sub.min(), sub.max(), source="quench_share_*_val.csv")
    # coil circuits on the later campaigns: per-coil RMS error, temporal split, val vs test
    for split in ["val", "test"]:
        c = pd.read_csv(RESULTS / f"coil_rmse_temporal_{split}.csv")
        g = c.groupby(["model", "coil"]).rmse_kA.mean().unstack()
        for coil in ["P4U", "P4L", "P5U", "P5L"]:
            for m in [TRANSFORMER, ARX]:
                record(f"coil RMS error [kA] {coil} {DISPLAY_NAME[m]} (temporal, {split})", g.loc[m, coil],
                       source=f"coil_rmse_temporal_{split}.csv")
    # online adaptation and resistance estimate
    for split in ["test", "val"]:
        o = pd.read_csv(RESULTS / f"online_paired_{split}.csv")
        for _, r in o.iterrows():
            record(f"online: Heating NRMSE fixed -> adaptive ({r.protocol}, {split})", r.nrmse_adaptive,
                   r.nrmse_fixed, r.nrmse_adaptive, source=f"online_paired_{split}.csv")
            record(f"online: share of shots improved ({r.protocol}, {split})", r.frac_adaptive_better,
                   source=f"online_paired_{split}.csv")
        rr = pd.read_csv(RESULTS / f"online_resistance_{split}.csv")
        record(f"share of shots with lower R_hat when heated ({split})",
               np.mean(rr.R_nbi_uOhm < rr.R_ohmic_uOhm), source=f"online_resistance_{split}.csv")


if __name__ == "__main__":
    fig_ip_test()
    fig_campaign()
    tab_currents()
    tab_closed_loop()
    text_numbers()
    out = pd.DataFrame(numbers)
    out.to_csv(RESULTS / "summary_numbers.csv", index=False)
    pd.set_option("display.width", 200, "display.max_colwidth", 80, "display.max_rows", 500)
    print(out.round(4).to_string(index=False))
