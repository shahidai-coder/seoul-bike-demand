"""Static figures for the README, drawn in the app's style: graphite surfaces, one green accent.

Run on its own to redraw them from the saved results (no retraining):  python -m src.figures
`src/evaluate.py` calls `save_all` at the end of every evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from src.config import RESULTS_DIR  # noqa: E402

FIGURES_DIR = RESULTS_DIR / "figures"
FONTS = Path(__file__).resolve().parent / "fonts"

# The app's dark palette (app/components.py)
PAPER, CARD, GRID, RULE = "#121315", "#17181B", "#232428", "#2C2E32"
INK, INK_SOFT, MUTED = "#ECEDEF", "#A6A9B0", "#868A92"
ACCENT, NEUTRAL, NEUTRAL_SOFT = "#3FBF7F", "#6B6F77", "#3A3D42"

LABELS = {"hist_gradient_boosting": "HistGradientBoosting", "random_forest": "Random Forest", "ridge": "Ridge",
          "naive_hour_mean": "Naive hour-of-day mean", "dummy_mean": "Dummy (mean)"}
FEATURES = {"date": "Date (month, weekday)", "hour": "Hour", "temperature": "Temperature", "humidity": "Humidity",
            "wind_speed": "Wind speed", "visibility": "Visibility", "dew_point_temperature": "Dew point",
            "solar_radiation": "Solar radiation", "rainfall": "Rainfall", "snowfall": "Snowfall", "holiday": "Holiday"}


def _style():
    body, mono = "DejaVu Sans", "DejaVu Sans Mono"
    for f in FONTS.glob("*.ttf"):
        font_manager.fontManager.addfont(str(f))
    names = {font_manager.FontProperties(fname=str(f)).get_name() for f in FONTS.glob("*.ttf")}
    body = next((n for n in sorted(names) if n.startswith("Public Sans")), body)
    mono = next((n for n in sorted(names) if n.startswith("IBM Plex Mono")), mono)
    plt.rcParams.update({
        "figure.facecolor": CARD, "axes.facecolor": CARD, "savefig.facecolor": CARD,
        "font.family": body, "font.size": 10, "text.color": INK_SOFT,
        "axes.edgecolor": RULE, "axes.labelcolor": MUTED, "axes.labelsize": 9.5,
        "axes.titlesize": 12, "axes.titlecolor": INK, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "axes.titlepad": 14, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.spines.bottom": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": INK_SOFT,
    })
    return mono


def _mono_ticks(ax, mono, axis="both"):
    targets = {"x": ax.get_xticklabels(), "y": ax.get_yticklabels()}
    for a, labels in targets.items():
        if axis in (a, "both"):
            for t in labels:
                t.set_fontfamily(mono)


def save_all(out: pd.DataFrame, comp: pd.DataFrame, imp: pd.DataFrame, best_name: str, test_mae: float):
    """out: datetime, actual, predicted. comp: model_comparison. imp: permutation importance."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    mono = _style()
    label = LABELS.get(best_name, best_name)

    # 1. the test period, hour by hour
    full = out.set_index("datetime")[["actual", "predicted"]]
    full = full.reindex(pd.date_range(full.index.min(), full.index.max(), freq="h"))
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.plot(full.index, full.actual, lw=0.7, color=NEUTRAL, label="actual")
    ax.plot(full.index, full.predicted, lw=0.8, color=ACCENT, label="forecast")
    ax.set_title(f"Test period, hour by hour: {label}, average error {test_mae:.0f} bikes an hour")
    ax.set_ylabel("bikes per hour")
    ax.legend(loc="upper right", ncols=2)
    ax.grid(axis="x", visible=False)
    _mono_ticks(ax, mono)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "test_actual_vs_pred.png", dpi=150)
    plt.close(fig)

    # 2. forecast against what happened
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    lim = [0, float(max(out.actual.max(), out.predicted.max())) * 1.03]
    ax.plot(lim, lim, ls=(0, (3, 3)), lw=1, color=NEUTRAL)
    ax.scatter(out.actual, out.predicted, s=5, alpha=0.35, color=ACCENT, linewidths=0)
    ax.text(lim[1] * 0.97, lim[1] * 0.9, "perfect forecast", ha="right", color=MUTED, fontsize=9, rotation=45,
            rotation_mode="anchor")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("actual bikes per hour")
    ax.set_ylabel("forecast")
    ax.set_title("Forecast against what happened (test)")
    _mono_ticks(ax, mono)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pred_vs_actual.png", dpi=150)
    plt.close(fig)

    # 3. model comparison: the chosen model in green, tuned models grey, baselines darker
    c = comp.sort_values("cv_mae_mean", ascending=False)
    colors = [ACCENT if s else (NEUTRAL if k == "tuned" else NEUTRAL_SOFT) for s, k in zip(c.selected, c.kind)]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.barh([LABELS.get(m, m) for m in c.model], c.cv_mae_mean, height=0.6, color=colors,
            xerr=c.cv_mae_std, error_kw=dict(ecolor=MUTED, elinewidth=1, capsize=3))
    ax.set_xlabel("cross-validated average error, bikes per hour (± spread)")
    ax.set_title("Choosing the model")
    ax.grid(axis="y", visible=False)
    for t in ax.get_yticklabels():
        t.set_color(INK_SOFT)
    _mono_ticks(ax, mono, "x")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 4. permutation importance: the top input in green
    i2 = imp.sort_values("importance_mean")
    top = i2.importance_mean.max()
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.barh([FEATURES.get(f, f) for f in i2.feature], i2.importance_mean, height=0.6,
            color=[ACCENT if v == top else NEUTRAL for v in i2.importance_mean],
            xerr=i2.importance_std, error_kw=dict(ecolor=MUTED, elinewidth=1, capsize=2))
    ax.set_xlabel("how much worse the forecast gets when the input is scrambled (bikes per hour)")
    ax.set_title("What the model relies on")
    ax.grid(axis="y", visible=False)
    for t in ax.get_yticklabels():
        t.set_color(INK_SOFT)
    _mono_ticks(ax, mono, "x")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "permutation_importance.png", dpi=150)
    plt.close(fig)


def main():
    out = pd.read_csv(RESULTS_DIR / "test_predictions.csv", parse_dates=["datetime"])
    comp = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    imp = pd.read_csv(RESULTS_DIR / "importance.csv")
    m = json.loads((RESULTS_DIR / "metrics.json").read_text())
    save_all(out, comp, imp, m["model_name"], m["test"]["mae"])
    print(f"Saved 4 figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
