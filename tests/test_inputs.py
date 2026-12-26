"""Checks for the input helpers in app/utils.py."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import utils  # noqa: E402

PRESET = utils.PRESETS["Sunny summer evening"]


def test_dew_point_equals_temperature_in_saturated_air():
    assert utils.dew_point(20, 100) == pytest.approx(20)
    assert utils.dew_point(20, 40) < 20


def test_out_of_range_names_the_offending_input():
    stats = utils.load_meta()["feature_stats_train"]
    assert utils.out_of_range(PRESET, stats) == []
    messages = utils.out_of_range({**PRESET, "temperature": 60.0}, stats)
    assert len(messages) == 1 and messages[0].startswith("Temperature of 60")


@pytest.mark.parametrize("pred, level", [(5, "Low"), (10, "Moderate"), (20, "High"), (30, "Very High")])
def test_demand_level_boundaries(pred, level):
    assert utils.demand_level(pred, {"q25": 10, "q50": 20, "q75": 30})[0] == level
