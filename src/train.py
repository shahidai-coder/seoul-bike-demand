"""Split the data, run the baselines and tune the models.

python -m src.train          uses saved searches if they exist
python -m src.train --force  runs every search again

The test set is not used in this file, only its dates are saved.
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_validate

from src.cleaning import load_clean
from src.config import (CV_SPLITS, MODEL_PATH, MODELS_DIR, N_ITER, RANDOM_STATE, RAW_FEATURES,
                        RESULTS_DIR, SPLIT_PATH, TARGET, TEST_FRACTION, TUNED_DIR)
from src.pipeline import HourMeanBaseline, build_pipeline

# MAE picks the model, RMSE is there to show the big misses
SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}


def chronological_split(df: pd.DataFrame, test_fraction: float = TEST_FRACTION):
    """Last 20% of the rows are the test set, without shuffling.

    The cut moves to the next midnight so one day is never in both parts.
    """
    df = df.sort_values(["date", "hour"], kind="mergesort").reset_index(drop=True)
    cut_date = df.loc[int(len(df) * (1 - test_fraction)), "date"].normalize()
    if df.loc[int(len(df) * (1 - test_fraction)), "hour"] != 0:
        cut_date = cut_date + pd.Timedelta(days=1)
    train, test = df[df["date"] < cut_date], df[df["date"] >= cut_date]
    assert train["date"].max() < test["date"].min()
    return train.reset_index(drop=True), test.reset_index(drop=True)


def model_specs():
    """Models to try and their search ranges."""
    p = "regressor__model__"
    return {
        "ridge": (Ridge(), {p + "alpha": loguniform(1e-3, 1e3)}),
        "random_forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            {p + "n_estimators": randint(200, 501),
             p + "max_depth": [None, 10, 20, 30],
             p + "min_samples_leaf": randint(1, 11),
             p + "max_features": ["sqrt", 0.5, 1.0]},
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            {p + "learning_rate": loguniform(0.01, 0.3),
             p + "max_leaf_nodes": randint(15, 64),
             p + "min_samples_leaf": randint(10, 101),
             p + "l2_regularization": uniform(0, 1),
             p + "max_iter": randint(200, 601)},
        ),
    }


def summarise(name, kind, mae_te, mae_tr, rmse_te, fit_time, params=None):
    return {
        "model": name, "kind": kind,
        "cv_mae_mean": float(np.mean(mae_te)), "cv_mae_std": float(np.std(mae_te)),
        "cv_rmse_mean": float(np.mean(rmse_te)), "cv_rmse_std": float(np.std(rmse_te)),
        "train_mae_mean": float(np.mean(mae_tr)),
        # a big gap means overfitting
        "overfit_gap": float(np.mean(mae_te) - np.mean(mae_tr)),
        "mean_fit_time_s": float(fit_time),
        "best_params": json.dumps(params) if params else "",
    }


def main(force: bool = False):
    df = load_clean(verbose=True)
    train, test = chronological_split(df)
    X_train, y_train = train[RAW_FEATURES], train[TARGET]
    print(f"\nTRAIN: {len(train)} rows | {train.date.min().date()} -> {train.date.max().date()}")
    print(f"TEST : {len(test)} rows | {test.date.min().date()} -> {test.date.max().date()} "
          f"({len(test) / len(df):.1%} of rows)")

    RESULTS_DIR.mkdir(exist_ok=True); TUNED_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps({
        "train_start": str(train.date.min().date()), "train_end": str(train.date.max().date()),
        "test_start": str(test.date.min().date()), "test_end": str(test.date.max().date()),
        "n_train": len(train), "n_test": len(test),
    }, indent=2))

    # each fold trains on the past and validates on the block after it
    cv = TimeSeriesSplit(n_splits=CV_SPLITS)
    folds = []
    for i, (tr, va) in enumerate(cv.split(X_train)):
        print(f"  fold {i}: train {train.date[tr[0]].date()}..{train.date[tr[-1]].date()} "
              f"({len(tr)}) | val {train.date[va[0]].date()}..{train.date[va[-1]].date()} ({len(va)})")
        folds.append({"train_start": str(train.date[tr[0]].date()), "train_end": str(train.date[tr[-1]].date()),
                      "val_start": str(train.date[va[0]].date()), "val_end": str(train.date[va[-1]].date()),
                      "n_train": len(tr), "n_val": len(va)})
    split_info = json.loads(SPLIT_PATH.read_text())
    split_info["cv_folds"] = folds  # used by the app's fold animation
    SPLIT_PATH.write_text(json.dumps(split_info, indent=2))

    rows = []
    # baselines, no tuning
    for name, est in [("dummy_mean", DummyRegressor(strategy="mean")),
                      ("naive_hour_mean", HourMeanBaseline())]:
        r = cross_validate(est, X_train, y_train, cv=cv, scoring=SCORING, return_train_score=True)
        rows.append(summarise(name, "baseline", -r["test_mae"], -r["train_mae"],
                              -r["test_rmse"], r["fit_time"].mean()))
        print(f"[baseline] {name:24s} CV MAE {rows[-1]['cv_mae_mean']:.1f} ± {rows[-1]['cv_mae_std']:.1f}")

    # tuned models
    for name, (model, space) in model_specs().items():
        cache = TUNED_DIR / f"{name}.joblib"
        if cache.exists() and not force:
            search = joblib.load(cache)
            print(f"[cached]   {name}")
        else:
            t0 = time.time()
            search = RandomizedSearchCV(
                build_pipeline(model), space, n_iter=N_ITER, cv=cv, scoring=SCORING,
                refit="mae", random_state=RANDOM_STATE, n_jobs=-1, return_train_score=True,
            )
            search.fit(X_train, y_train)
            search.total_search_time_ = time.time() - t0
            joblib.dump(search, cache, compress=3)
        pd.DataFrame(search.cv_results_).to_csv(RESULTS_DIR / f"cv_results_{name}.csv", index=False)

        i = search.best_index_
        cvr = search.cv_results_
        folds = range(CV_SPLITS)
        rows.append(summarise(
            name, "tuned",
            [-cvr[f"split{k}_test_mae"][i] for k in folds],
            [-cvr[f"split{k}_train_mae"][i] for k in folds],
            [-cvr[f"split{k}_test_rmse"][i] for k in folds],
            cvr["mean_fit_time"][i],
            {k.replace("regressor__model__", ""): (v if not isinstance(v, (np.floating, np.integer)) else v.item())
             for k, v in search.best_params_.items()},
        ))
        print(f"[tuned]    {name:24s} CV MAE {rows[-1]['cv_mae_mean']:.1f} ± {rows[-1]['cv_mae_std']:.1f} "
              f"| search {getattr(search, 'total_search_time_', float('nan')):.0f}s")

    table = pd.DataFrame(rows).sort_values("cv_mae_mean").reset_index(drop=True)
    table.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\n", table.drop(columns=["best_params"]).round(1).to_string(index=False))

    # lowest CV MAE wins
    best = table[table.kind == "tuned"].iloc[0]
    search = joblib.load(TUNED_DIR / f"{best.model}.joblib")
    pipe = search.best_estimator_  # refit on the full TRAIN set by RandomizedSearchCV
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH, compress=3)
    size_mb = MODEL_PATH.stat().st_size / 1e6
    print(f"\nSelected: {best.model} (CV MAE {best.cv_mae_mean:.1f}) | saved {MODEL_PATH.name}: {size_mb:.1f} MB")
    (RESULTS_DIR / "selection.json").write_text(json.dumps(
        {"best_model": best.model, "model_size_mb": round(size_mb, 2)}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
