# Forecasting hourly bike rentals in Seoul

How many of Seoul's public bikes will be rented in a given hour? This project answers that with a scikit-learn pipeline that takes the date, the hour and the weather, tunes itself with time-aware cross-validation, and is tested once on three months it never saw. A small web app lets you try it.

- **Live app:** https://seoul-bike-demand-p4ai.streamlit.app
- **GitHub:** https://github.com/shahidai-coder/seoul-bike-demand
- **Team:** Neural Avengers

> Free Streamlit apps fall asleep when nobody visits. If the page shows a wake-up button, press it and give it a minute.

![Home page](results/figures/app_home.png)

---

## Team

**Neural Avengers:** Shahid Ali, Muhammad Azeem and Muhammad Abdullah. This is a university group project.
Most commits were made from Shahid's account.

## 1. Problem

Predict `Rented Bike Count` — the number of public bikes rented in Seoul in a given hour — from the **date, the hour, the weather and whether it is a holiday**. This is a regression task. Every input is something a planner knows in advance (a weather *forecast*), so the model could be used to position bikes ahead of demand.

## 2. Data

**Seoul Bike Sharing Demand**, UCI Machine Learning Repository (ID 560), licensed **CC BY 4.0**.
> Seoul Bike Sharing Demand [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5F62R

8,760 hourly rows (1 Dec 2017 – 30 Nov 2018), 14 columns, no missing values. After dropping non-functioning hours, **8,465 rows** are modelled. See [`data/README.md`](data/README.md).

## 3. Seven data traps and how each was handled

| # | Trap | What was done |
|---|---|---|
| 1 | **Wrong target in UCI metadata** — `ucimlrepo` lists *Functioning Day* as the target | Load the raw CSV directly and set `Rented Bike Count` as the target explicitly ([`src/cleaning.py`](src/cleaning.py)). |
| 2 | **File encoding** — header has a Latin-1 `°` (byte `0xB0`), invalid UTF-8 | Read with `encoding="latin-1"`; rename all columns to snake_case. |
| 3 | **Day-first dates** (`01/12/2017` = 1 Dec) | Parse with explicit `format="%d/%m/%Y"`; verified min/max = 2017-12-01 / 2018-11-30. |
| 4 | **Non-functioning hours** | 295 rows with `Functioning Day = No`, **all** with 0 rentals. Dropped (they describe outages, not demand), then the column is dropped. |
| 5 | **Time-series leakage** — lag-1 autocorrelation of the target is **0.90** | Chronological hold-out (never shuffled) + `TimeSeriesSplit` for CV. |
| 6 | **No target lag features** | Previous hours' rentals are never used: an app user won't know them. Inputs are date, hour, weather, holiday only. |
| 7 | **Collinearity** — dew point vs temperature r = 0.91; Seasons is a function of month | Dew point kept (harmless for trees, handled by the L2 penalty in Ridge). **Seasons dropped**, month kept (as a cyclical feature — see §4). |

## 4. Pipeline

```
raw DataFrame (date, hour, 8 weather columns, holiday)
        │
TransformedTargetRegressor(func=log1p, inverse_func=expm1)
  └── Pipeline
        ├── features : FunctionTransformer(add_time_features)
        │               date → month_sin, month_cos, day_of_week, is_weekend  (date dropped)
        ├── prep     : ColumnTransformer
        │     ├── num : SimpleImputer(median) → StandardScaler
        │     │         weather (8) + month_sin + month_cos + is_weekend
        │     └── cat : SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown="ignore")
        │               hour, day_of_week, holiday
        └── model    : HistGradientBoostingRegressor (selected by CV)
        │
prediction in bikes/hour (clipped at 0 in the app)
```

Design decisions (and where they differ from a "default" design):

- **Leakage:** every learned statistic (imputer medians, scaler means/stds, one-hot categories, the model) lives **inside** the Pipeline. `RandomizedSearchCV` refits the whole pipeline on each CV *training fold only*.
- **Hour → one-hot**, not sin/cos: weekday demand has **two** peaks (08:00 and 18:00); one sin/cos pair can only describe one smooth wave for a linear model. All 24 hours occur in training.
- **Month → cyclical (sin/cos)**, not one-hot: the chronological split means **October and November never occur in training**. One-hot would turn them into all-zero rows; on the circle, November sits next to December, which is in training.
- **Imputers:** the data has **no** missing values, so during training they do nothing. They exist only so that a missing value sent by the web app is filled instead of crashing.
- **log1p target:** the target is right-skewed (skew 1.14) and errors grow with demand. log1p over-corrects slightly (skew −0.77) because of many quiet night hours, but stabilises the error scale. **All reported metrics are in original bike units** (TransformedTargetRegressor inverts automatically).
- `add_time_features` is a top-level function in [`src/features.py`](src/features.py), so `joblib` can unpickle the model inside the app.

## 5. Split and cross-validation

| | Rows | Dates |
|---|---|---|
| Train | 6,792 | 2017-12-01 → 2018-09-11 |
| **Test (touched once)** | 1,673 (19.8%) | 2018-09-12 → 2018-11-30 |

The 80% cut point is snapped to midnight so no day is split. Inside training, `TimeSeriesSplit(n_splits=5)` uses expanding windows: each fold trains on everything up to a point and validates on the **next** ~47 days, so every CV score is a genuine forecast of the future. A shuffled split would place 08:00 in validation with 07:00 and 09:00 in training — near-duplicates — and report a falsely good score.

**Limitation:** one year of data means the autumn test months have no earlier autumn in training. Temperature and solar radiation carry part of the seasonal signal, but not all of it (see §7).

## 6. Models and results

`RandomizedSearchCV(n_iter=35, cv=TimeSeriesSplit(5), scoring=neg MAE (refit) + neg RMSE, random_state=42)` on the training set only. Search spaces: Ridge `alpha ~ loguniform(1e-3, 1e3)`; RandomForest `n_estimators 200–500, max_depth {None,10,20,30}, min_samples_leaf 1–10, max_features {sqrt, 0.5, 1.0}`; HistGradientBoosting `learning_rate ~ loguniform(0.01, 0.3), max_leaf_nodes 15–63, min_samples_leaf 10–100, l2_regularization 0–1, max_iter 200–600`. Full results per candidate: `results/cv_results_<model>.csv`.

| Model | Type | CV MAE ± std | CV RMSE | Train MAE | CV−train gap | Fit time (s) | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|---|---|---|---|
| **HistGradientBoosting** (selected) | tuned | 243.8 ± 118.7 | 353.2 | 30.6 | 213.3 | 0.55 | **280.2** | **366.8** | **0.619** |
| Random Forest | tuned | 244.1 ± 115.2 | 350.6 | 40.5 | 203.6 | 5.09 | 295.1 | 406.7 | 0.531 |
| Ridge | tuned | 408.4 ± 182.1 | 562.3 | 160.3 | 248.0 | 0.03 | 521.8 | 680.5 | −0.312 |
| Naive hour-of-day mean | baseline | 459.6 ± 225.3 | 592.1 | 233.1 | 226.5 | 0.00 | 337.0 | 459.2 | 0.402 |
| Dummy (mean) | baseline | 512.0 ± 227.0 | 678.5 | 283.1 | 229.0 | 0.01 | 486.5 | 626.5 | −0.112 |

MAE/RMSE in bikes/hour. Baselines are untuned and evaluated identically. Test scores of non-selected models are shown for context; they played no role in selection.

**Selection (CV only):** HistGradientBoosting has the lowest CV MAE. Its lead over Random Forest (0.3 bikes) is **well inside the noise** (std ≈ 115), so this is effectively a tie; HGB was kept because it is also smaller (0.5 MB saved) and ~9× faster to fit. Best params: `learning_rate=0.0788, max_iter=240, max_leaf_nodes=43, min_samples_leaf=24, l2_regularization=0.965`.

**Cross-validation vs test:** CV MAE 243.8 ± 118.7 → test MAE **280.2**, R² 0.62, **16.9% lower MAE than the naive hour-of-day baseline** (337.0).

- The large CV std is mostly **seasonal**: fold 1 validates on quiet Jan–Mar weeks (MAE 56), fold 3 on late Apr–early Jun with a model that has only seen Dec–Apr (MAE 416).
- The CV−train gap reflects **both** real overfitting (train MAE ≈ 31) and extrapolation to unseen seasons.
- Ridge is worse than the naive baseline on test: without interaction terms it cannot represent "weekday commute peak vs weekend afternoon".

![Model comparison](results/figures/model_comparison.png)
![Test actual vs predicted](results/figures/test_actual_vs_pred.png)

| ![Predicted vs actual](results/figures/pred_vs_actual.png) | ![Permutation importance](results/figures/permutation_importance.png) |
|---|---|

**Permutation importance** (test set, 10 repeats, increase in MAE when shuffled): hour 192.5 · temperature 77.9 · humidity 34.7 · date (month/weekday) 32.6 · solar radiation 30.1 · dew point 28.5 · rainfall 27.4 · holiday 9.4 · visibility 8.3 · snowfall 1.3 · wind speed 0.4. *When* people ride dominates; temperature is the main weather driver. Correlated inputs (temperature/dew point/humidity) share credit, so each looks smaller alone than the group.

## 7. Limitations (read this)

- **Systematic under-prediction in Oct–Nov.** Mean residual (actual − predicted) is **+290 bikes/hour in October and +292 in November** (−46 in September). Neither month exists in training, and autumn riders are more numerous at a given temperature than the winter riders the model learned from. Most of the test MAE is this bias. It cannot be fixed with one year of data without using the test set, so it is reported rather than hidden; the app warns when a chosen date falls in an unseen month.
- **One year of data** — no year-over-year trend can be learned.
- **No lag features** — a deliberate choice for an advance-planning tool; recent counts would improve accuracy.
- **Weather is assumed known** — in real use a forecast's own error adds to the model's.
- **Extrapolation** — tree models predict flat beyond the training range; the app warns when inputs leave it.

## 8. Web app

Built with Streamlit and Plotly, with **dark and light themes** (dark by default; switch with the button at the top right). The interface follows one direction: exact, civic, outdoors. Surfaces stay neutral ink grey, and the one colour is the green of the Ddareungi bikes, used only where something matters: the forecast hour, the selected model, the leading series in a chart. Hours are set as small mono stamps like `18:00`, as on a transit board. Text is Public Sans and figures and meta use IBM Plex Mono, both self-hosted in `app/static/fonts` (SIL Open Font License). Motion is limited to one short entrance and is turned off if your system asks for reduced motion. The interface was redesigned with [unslop](https://github.com/heydamir/unslop) by Damir Sokolovsky (CC BY 4.0).

- **Overview**: the results in plain numbers; the daily rhythm on weekdays and weekends; how rain, snow, holidays and temperature change demand (computed live from the training data); the busiest hour of the year; the hour-by-month pattern; four forecasts made live by the model; and the six steps from input to forecast.
- **Forecast**: pick a date, hour and weather (or start from one of four examples) and the forecast updates as you go. It says how busy that hour is compared with a usual day, shows the whole day, and warns when an input is outside the training data or the month was never seen.
- **What if**: move one input across its whole range and watch the forecast respond, or compare two days side by side.
- **How well it works**: cross-validation and the final test kept visibly separate, every model side by side, the test period hour by hour, and the October to November weakness stated openly.
- **How it works**: the seven data problems, an animation of the time-series cross-validation, and why the pipeline keeps the test data clean.
- **About**: data source, licence and limitations.

The app loads `models/best_pipeline.joblib` and passes it **raw** inputs with the training column names, so there is no copy of the preprocessing in the app. Its one helper works out dew point from temperature and humidity so slider combinations stay physically sensible; that fills in an input, it doesn't transform features.

| ![Forecast page](results/figures/app_predictor.png) | ![Results page](results/figures/app_report.png) |
|---|---|

## 9. Run locally

Requires Python 3.13–3.15 (trained on 3.13; tested on 3.15).

```bash
git clone https://github.com/shahidai-coder/seoul-bike-demand.git
cd seoul-bike-demand
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.train        # ~5 min: baselines + 3 randomized searches (TRAIN only)
python -m src.evaluate     # one test evaluation, saves results/ and models/model_meta.json
streamlit run app/streamlit_app.py
pytest                     # 15 tests
```

The trained model and results are committed, so `streamlit run` works without retraining. To re-run the EDA notebook: `pip install jupyter` then open `notebooks/01_eda.ipynb`.

## 10. Repository structure

```
.streamlit/config.toml     dark base theme (light mode lives in app/components.py)
data/                      SeoulBikeData.csv + source/licence
notebooks/01_eda.ipynb     exploration only
src/                       config, cleaning, features, pipeline, train, evaluate
models/                    best_pipeline.joblib (0.5 MB), model_meta.json
results/                   cv_results_*.csv, model_comparison.csv, metrics.json, test_predictions.csv,
                           importance.csv, residuals_by_hour.csv, mae_by_month.csv, figures/
app/                       streamlit_app.py, views/, components.py, charts.py, utils.py,
                           assets/style.css, static/fonts/
tests/                     test_pipeline.py (split, model, presets), test_cleaning.py, test_inputs.py
```

## Citation

Seoul Bike Sharing Demand [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5F62R — CC BY 4.0.
Sathishkumar V E, Jangwoo Park, Yongyun Cho (2020). *Using data mining techniques for bike sharing demand prediction in metropolitan city.* Computer Communications 153, 353–366.
