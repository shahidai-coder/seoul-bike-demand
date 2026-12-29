"""Load and clean the CSV.

Nothing is fitted here, so it is safe to run before the train/test split.
"""
from __future__ import annotations

import pandas as pd

from src.config import RAW_CSV, RENAME_MAP, TARGET, RAW_FEATURES


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    """Read the raw UCI file.

    The header has a degree sign saved as latin-1, so the default utf-8 fails.
    We don't use ucimlrepo because it lists "Functioning Day" as the target.
    """
    return pd.read_csv(path, encoding="latin-1")


def clean(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Cleaned rows in time order, raw features plus target."""
    df = df.rename(columns=RENAME_MAP)
    missing = set(RENAME_MAP.values()) - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected CSV header, missing columns: {missing}")

    # dates are day first: 01/12/2017 is 1 December
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")

    # rentals are always 0 when the system was closed, so drop those hours
    n_off = int((df["functioning_day"] == "No").sum())
    off_zero = bool((df.loc[df["functioning_day"] == "No", TARGET] == 0).all())
    df = df[df["functioning_day"] == "Yes"].drop(columns=["functioning_day"])

    # season follows from the month
    df = df.drop(columns=["seasons"])

    # the split needs time order
    df = df.sort_values(["date", "hour"], kind="mergesort").reset_index(drop=True)

    if verbose:
        print(f"Dropped {n_off} non-functioning rows (all had 0 rentals: {off_zero})")
        print(f"Rows kept: {len(df)} | date range {df['date'].min().date()} "
              f"-> {df['date'].max().date()}")
    return df[RAW_FEATURES + [TARGET]]


def load_clean(verbose: bool = False) -> pd.DataFrame:
    return clean(load_raw(), verbose=verbose)


if __name__ == "__main__":
    out = load_clean(verbose=True)
    print(out.head())
    print(out.dtypes)
