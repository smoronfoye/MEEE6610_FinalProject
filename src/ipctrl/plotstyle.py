"""Shared figure style (two-column figure widths, categorical palette).

Author: om2425 (Oluwaseyi Moronfoye). 
"""

import matplotlib.pyplot as plt

C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
     "violet": "#6a4ce2", "grey": "#8c8c8c", "text": "#191919", "shade": "#ececec"}
# Colour follows the entity in every figure.
CTRL = {"PID": C["orange"], "Fixed-parameter": C["grey"], "Adaptive (Lyapunov)": C["blue"]}
COL1, COL2 = 3.5, 7.16   # IEEE column / page width [in]


def apply():
    """Set matplotlib rcParams used by every figure (serif font, 300 dpi, light grid)."""
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": True, "grid.alpha": 0.25,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
        "savefig.dpi": 300, "font.family": "serif", "mathtext.fontset": "dejavuserif",
    })
