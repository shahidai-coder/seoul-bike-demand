"""Checks for the row-level cleaning step in src/cleaning.py."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cleaning import clean, load_raw  # noqa: E402
from src.config import RAW_FEATURES, TARGET  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    return load_raw()


def test_only_functioning_hours_are_kept(raw):
    out = clean(raw)
    assert len(raw) == 8760
    assert len(out) == 8465 == (raw["Functioning Day"] == "Yes").sum()


def test_dates_are_read_day_first(raw):
    dates = clean(raw)["date"]
    assert dates.min() == pd.Timestamp(2017, 12, 1)
    assert dates.max() == pd.Timestamp(2018, 11, 30)


def test_shuffled_rows_come_back_in_time_order(raw):
    out = clean(raw.sample(frac=1, random_state=0))
    pd.testing.assert_frame_equal(out, clean(raw))
    assert list(out.columns) == [*RAW_FEATURES, TARGET]


def test_missing_column_is_reported(raw):
    with pytest.raises(ValueError, match="humidity"):
        clean(raw.drop(columns=["Humidity(%)"]))
