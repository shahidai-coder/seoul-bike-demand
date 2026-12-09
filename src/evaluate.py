"""Phase 6 - the ONE evaluation on the held-out test set, plus app artifacts.

Run after src.train:  python -m src.evaluate

Model selection already happened in train.py using CV only. Here the test set
is used exactly once to report final performance. Other models' test scores
are reported for context, but they cannot change the (already saved) choice.
"""
from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.cleaning import load_clean
from src.config import (FIGURES_DIR, META_PATH, MODEL_PATH, RANDOM_STATE, RAW_FEATURES,
                        RESULTS_DIR, TARGET, TUNED_DIR, WEATHER_COLS)
from src.pipeline import HourMeanBaseline
from src.train import chronological_split


def metrics(y, p):
    return {"mae": float(mean_absolute_error(y, p)),
            "rmse": float(root_mean_squared_error(y, p)),
            "r2": float(r2_score(y, p))}


def main():
    df = load_clean()
    train, test = chronological_split(df)
    X_tr, y_tr, X_te, y_te = train[RAW_FEATURES], train[TARGET], test[RAW_FEATURES], test[TARGET]
    comp = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    best_name = json.loads((RESULTS_DIR / "selection.json").read_text())["best_model"]
    pipe = joblib.load(MODEL_PATH)

    # ---------------- the single test evaluation of the selected model
    pred = np.clip(pipe.predict(X_te), 0, None)  # counts cannot be negative
    best_test = metrics(y_te, pred)

    # Context: baselines (fit on train) + other tuned candidates, same test set.
    test_rows = {best_name: best_test}
    for name, est in [("dummy_mean", DummyRegressor(strategy="mean")),
                      ("naive_hour_mean", HourMeanBaseline())]:
        test_rows[name] = metrics(y_te, est.fit(X_tr, y_tr).predict(X_te))
    for name in ["ridge", "random_forest", "hist_gradient_boosting"]:
        if name != best_name:
            other = joblib.load(TUNED_DIR / f"{name}.joblib").best_estimator_
            test_rows[name] = metrics(y_te, np.clip(other.predict(X_te), 0, None))
    for k in ["mae", "rmse", "r2"]:
        comp[f"test_{k}"] = comp["model"].map(lambda m: test_rows[m][k])
    comp["selected"] = comp["model"] == best_name
    comp.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    naive = test_rows["naive_hour_mean"]["mae"]
    improvement = 100 * (naive - best_test["mae"]) / naive
    cv_best = comp.set_index("model").loc[best_name]

    print("=" * 66)
    print(f"CROSS-VALIDATION (train only, TimeSeriesSplit x5) - {best_name}")
    print(f"  MAE {cv_best.cv_mae_mean:.1f} ± {cv_best.cv_mae_std:.1f} | RMSE {cv_best.cv_rmse_mean:.1f}")
    print(f"HELD-OUT TEST ({test.date.min().date()} -> {test.date.max().date()}, touched once)")
    print(f"  MAE {best_test['mae']:.1f} | RMSE {best_test['rmse']:.1f} | R² {best_test['r2']:.3f}")
    print(f"  Improvement in MAE over naive hour-of-day baseline: {improvement:.1f}%")
    print("=" * 66)
    with pd.option_context("display.width", 200):
        print(comp[["model", "cv_mae_mean", "cv_mae_std", "test_mae", "test_rmse", "test_r2", "selected"]]
              .round(3).to_string(index=False))

    # ---------------- data files for the web app
    out = pd.DataFrame({"datetime": test["date"] + pd.to_timedelta(test["hour"], unit="h"),
                        "hour": test["hour"], "actual": y_te, "predicted": pred.round(1)})
    out["residual"] = out["actual"] - out["predicted"]
    out.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    by_hour = out.groupby("hour").agg(mean_residual=("residual", "mean"),
                                      mae=("residual", lambda r: r.abs().mean())).reset_index()
    by_hour.to_csv(RESULTS_DIR / "residuals_by_hour.csv", index=False)
    by_month = (out.assign(month=out.datetime.dt.to_period("M").astype(str))
                .groupby("month").agg(mae=("residual", lambda r: r.abs().mean()),
                                      mean_actual=("actual", "mean"), n=("actual", "size")).reset_index())
    by_month.to_csv(RESULTS_DIR / "mae_by_month.csv", index=False)

    # Permutation importance on TEST, at the level of RAW inputs: shuffling
    # `date` scrambles month/day_of_week/is_weekend together - which is how a
    # user of the app thinks about it.
    pi = permutation_importance(pipe, X_te, y_te, n_repeats=10, random_state=RANDOM_STATE,
                                scoring="neg_mean_absolute_error", n_jobs=-1)
    imp = (pd.DataFrame({"feature": RAW_FEATURES, "importance_mean": pi.importances_mean,
                         "importance_std": pi.importances_std})
           .sort_values("importance_mean", ascending=False))
    imp.to_csv(RESULTS_DIR / "importance.csv", index=False)
    print("\nPermutation importance (increase in test MAE, bikes/hour):")
    print(imp.round(1).to_string(index=False))

    # Training-data aggregates for app charts (train only - no test info).
    tr = train.assign(month=train.date.dt.month, is_weekend=(train.date.dt.dayofweek >= 5).astype(int))
    tr.pivot_table(index="hour", columns="month", values=TARGET, aggfunc="mean").round(1) \
      .to_csv(RESULTS_DIR / "train_hour_month.csv")
    typical = tr.groupby(["is_weekend", "hour"])[TARGET].mean().round(1)

    q = y_tr.quantile([0.25, 0.5, 0.75])
    split = json.loads((RESULTS_DIR / "split_info.json").read_text())
    feat_stats = {c: {"min": float(train[c].min()), "max": float(train[c].max()),
                      "median": float(train[c].median())} for c in ["hour", *WEATHER_COLS]}
    meta = {
        "model_name": best_name,
        "best_params": json.loads(cv_best.best_params),
        "sklearn_version": sklearn.__version__,
        "split": split,
        "cv": {"mae": cv_best.cv_mae_mean, "mae_std": cv_best.cv_mae_std, "rmse": cv_best.cv_rmse_mean},
        "test": best_test,
        "baselines_test": {k: test_rows[k] for k in ["dummy_mean", "naive_hour_mean"]},
        "improvement_vs_naive_pct": improvement,
        "rows_modelled": int(len(df)),
        "feature_stats_train": feat_stats,
        "holiday_values": sorted(train["holiday"].unique().tolist()),
        # Months present in TRAIN: the app warns when a chosen date falls outside them.
        "train_months": sorted(int(m) for m in train["date"].dt.month.unique()),
        "target_max_train": float(y_tr.max()),
        "demand_level_thresholds": {"q25": float(q[0.25]), "q50": float(q[0.5]), "q75": float(q[0.75])},
        "typical_by_hour": {"weekday": typical.loc[0].tolist(), "weekend": typical.loc[1].tolist()},
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(
        {k: meta[k] for k in ["model_name", "cv", "test", "baselines_test",
                              "improvement_vs_naive_pct", "rows_modelled", "split"]}, indent=2))

    # ---------------- static figures for the README
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    teal, amber = "#0B7A53", "#C98300"  # app palette: Seoul bike green, amber
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(out.datetime, out.actual, lw=.7, color="#2C64A6", label="actual")
    ax.plot(out.datetime, out.predicted, lw=.7, color=teal, label="predicted")
    ax.set_title(f"Test period: actual vs predicted ({best_name}, MAE {best_test['mae']:.0f})")
    ax.legend(); fig.tight_layout(); fig.savefig(FIGURES_DIR / "test_actual_vs_pred.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(out.actual, out.predicted, s=4, alpha=.35, color=teal)
    lim = [0, max(out.actual.max(), out.predicted.max())]
    ax.plot(lim, lim, "--", color=amber); ax.set_xlabel("actual"); ax.set_ylabel("predicted")
    ax.set_title("Predicted vs actual (test)"); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pred_vs_actual.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    c = comp.sort_values("cv_mae_mean", ascending=False)
    ax.barh(c.model, c.cv_mae_mean, xerr=c.cv_mae_std, color=[teal if s else "#B5C3BB" for s in c.selected])
    ax.set_xlabel("CV MAE (bikes/hour) ± std"); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    i2 = imp.iloc[::-1]
    ax.barh(i2.feature, i2.importance_mean, xerr=i2.importance_std, color=teal)
    ax.set_xlabel("increase in test MAE when shuffled"); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "permutation_importance.png", dpi=120); plt.close(fig)
    print("\nSaved results/*.csv, metrics.json, model_meta.json, figures/*.png")


if __name__ == "__main__":
    main()
