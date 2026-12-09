"""Central configuration: paths, constants, and column lists.

Every path is built from this file's location (pathlib), never from the
current working directory, so the code works the same whether it is run
from the repo root, from `app/`, or on Streamlit Community Cloud.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "SeoulBikeData.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODEL_PATH = MODELS_DIR / "best_pipeline.joblib"
META_PATH = MODELS_DIR / "model_meta.json"
SPLIT_PATH = RESULTS_DIR / "split_info.json"
TUNED_DIR = MODELS_DIR / "_tuned"  # intermediate per-model fits (git-ignored)

# ---------------------------------------------------------------- constants
RANDOM_STATE = 42
TEST_FRACTION = 0.20   # last 20% of rows (chronological) = held-out test set
CV_SPLITS = 5          # TimeSeriesSplit folds
N_ITER = 35            # RandomizedSearchCV candidates per model

# ---------------------------------------------------------------- columns
# Raw CSV header -> clean snake_case. Header uses a Latin-1 degree sign (0xB0),
# which is why the file is read with encoding="latin-1" in cleaning.py.
RENAME_MAP = {
    "Date": "date",
    "Rented Bike Count": "rented_bike_count",
    "Hour": "hour",
    "Temperature(°C)": "temperature",
    "Humidity(%)": "humidity",
    "Wind speed (m/s)": "wind_speed",
    "Visibility (10m)": "visibility",
    "Dew point temperature(°C)": "dew_point_temperature",
    "Solar Radiation (MJ/m2)": "solar_radiation",
    "Rainfall(mm)": "rainfall",
    "Snowfall (cm)": "snowfall",
    "Seasons": "seasons",
    "Holiday": "holiday",
    "Functioning Day": "functioning_day",
}

TARGET = "rented_bike_count"

# Raw inputs the pipeline (and therefore the web app) receives.
# `seasons` is NOT here: it is a deterministic function of month, which the
# pipeline derives from `date` (see features.py) - keeping both is redundant.
WEATHER_COLS = [
    "temperature", "humidity", "wind_speed", "visibility",
    "dew_point_temperature", "solar_radiation", "rainfall", "snowfall",
]
RAW_FEATURES = ["date", "hour", *WEATHER_COLS, "holiday"]

# Columns AFTER add_time_features (what the ColumnTransformer sees).
NUMERIC_COLS = [*WEATHER_COLS, "month_sin", "month_cos", "is_weekend"]
CATEGORICAL_COLS = ["hour", "day_of_week", "holiday"]
