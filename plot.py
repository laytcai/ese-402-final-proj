# Figures: CV RMSE by model under the three schemes, and the sealed test set against the CV estimates.
# Run after analysis.py, and after analysis.py --test for the second figure.

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
MODELS = {"ridge": "Ridge", "knn": "kNN", "boosting": "Boosting"}
SCHEMES = {"random": "Random folds", "grouped": "Grouped by material", "element": "Grouped by element set"}
COLORS = {"random": "#2a78d6", "grouped": "#eb6834", "element": "#1baf7a"}
SURFACE, INK, SOFT_INK, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": SOFT_INK,
        "xtick.color": SOFT_INK,
        "ytick.color": SOFT_INK,
    }
)
summary = pd.read_csv(OUT / "summary.csv").set_index(["scheme", "model"])
paired = pd.read_csv(OUT / "paired.csv").set_index(["a", "b"])
positions = np.arange(len(MODELS))


def style(ax, grid_axis):
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


# figure 1: CV RMSE per model and scheme, and how much grouping adds over random folds
fig, (left, right) = plt.subplots(1, 2, figsize=(8.2, 4.1), dpi=200, width_ratios=[1.6, 1], facecolor=SURFACE)
for ax in (left, right):
    style(ax, "y")
    ax.set_xticks(positions, MODELS.values())

width = 0.27
for i, scheme in enumerate(SCHEMES):
    rows = summary.loc[scheme].loc[list(MODELS)]
    x = positions + (i - 1) * (width + 0.015)
    left.bar(x, rows.rmse_mean, width, color=COLORS[scheme], label=SCHEMES[scheme])
    left.errorbar(
        x,
        rows.rmse_mean,
        yerr=[rows.rmse_mean - rows.ci_low, rows.ci_high - rows.rmse_mean],
        fmt="none",
        ecolor=INK,
        elinewidth=1,
        capsize=2.5,
    )
left.set_ylabel("5-fold CV RMSE (K)")
left.set_title("CV RMSE by model", loc="left", fontsize=11)
left.legend(frameon=False, loc="upper right", fontsize=9)
left.set_ylim(0, summary.loc[(slice(None), list(MODELS)), "ci_high"].max() * 1.25)

for scheme, shift in (("grouped", -0.12), ("element", 0.12)):
    gaps = paired.loc[[(f"{scheme} {m}", f"random {m}") for m in MODELS]]
    x = positions + shift
    right.vlines(x, gaps.ci_low, gaps.ci_high, color=COLORS[scheme], linewidth=2)
    right.scatter(x, gaps.diff_mean, s=40, color=COLORS[scheme], edgecolor=SURFACE, linewidth=1.5, zorder=3)
right.axhline(0, color=AXIS, linewidth=1)
right.set_xlim(-0.5, len(MODELS) - 0.5)
right.set_ylabel("Extra RMSE over random folds (K)")
right.set_title("Cost of grouping", loc="left", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "cv_rmse.png", facecolor=SURFACE)
plt.close(fig)

# figure 2: the sealed test set, split by seen and unseen element sets, next to the CV estimates
test_path = OUT / "test.csv"
if test_path.exists():
    test = pd.read_csv(test_path)
    fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=200, facecolor=SURFACE)
    style(ax, "x")
    ax.spines["left"].set_visible(False)
    for i, model in enumerate(MODELS):
        y = len(MODELS) - 1 - i
        for scheme in SCHEMES:
            ax.scatter(
                summary.loc[(scheme, model), "rmse_mean"],
                y + 0.22,
                s=45,
                color=COLORS[scheme],
                edgecolor=SURFACE,
                linewidth=1.5,
                zorder=3,
                label=f"CV, {SCHEMES[scheme].lower()}" if i == 0 else None,
            )
        row = test[(test.model == model) & (test.chosen_by == "grouped")].iloc[0]
        for subset, face, name, shift in (
            ("seen", INK, "Test, element set seen in training", 0.0),
            ("unseen", SURFACE, "Test, element set unseen", -0.22),
        ):
            mean = row[f"{subset}_rmse"]
            ax.errorbar(
                mean,
                y + shift,
                xerr=[[mean - row[f"{subset}_ci_low"]], [row[f"{subset}_ci_high"] - mean]],
                fmt="D",
                markersize=6,
                color=INK,
                markerfacecolor=face,
                elinewidth=1,
                capsize=2.5,
                label=name if i == 0 else None,
            )
    ax.set_yticks(range(len(MODELS)), list(MODELS.values())[::-1])
    ax.set_ylim(-0.55, len(MODELS) - 0.5)
    ax.set_xlabel("RMSE (K)")
    ax.set_title("Sealed test set against the CV estimates", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(OUT / "test_rmse.png", facecolor=SURFACE)
    plt.close(fig)
