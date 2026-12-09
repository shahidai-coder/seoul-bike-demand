"""Phase 2 - stateless, row-level cleaning.

Nothing here learns a statistic from the data (no means, no scalers, no
encoders), so it is safe to run on the full dataset BEFORE the train/test
split. Everything that *is* learned lives inside the sklearn Pipeline.
"""
from __future__ import annotations

import pandas as pd

from src.config import RAW_CSV, RENAME_MAP, TARGET, RAW_FEATURES


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    """Read the original UCI CSV.

    Trap 1: `ucimlrepo` metadata marks "Functioning Day" as the target. It is
    not - it is an operational flag. We therefore read the raw CSV ourselves
    and set the target (`Rented Bike Count`) explicitly.

    Trap 2: the header contains a Latin-1 degree sign (byte 0xB0) in
    "Temperature(°C)", which is invalid UTF-8 and makes the default
    read_csv crash. Latin-1 maps every byte to a character, so it always
    decodes, and 0xB0 becomes the correct '°'.
    """
    return pd.read_csv(path, encoding="latin-1")


def clean(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Return a chronologically sorted frame of RAW features + target."""
    df = df.rename(columns=RENAME_MAP)
    missing = set(RENAME_MAP.values()) - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected CSV header, missing columns: {missing}")

    # Trap 3: dates are day-first ("01/12/2017" = 1 Dec 2017). An explicit
    # format makes a wrong guess impossible - pandas would raise instead.
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")

    # Trap 4: on non-functioning days the system was down and rentals are 0
    # by definition. Those rows describe outages, not demand, so we drop them
    # (and the column, which is then constant "Yes").
    n_off = int((df["functioning_day"] == "No").sum())
    off_zero = bool((df.loc[df["functioning_day"] == "No", TARGET] == 0).all())
    df = df[df["functioning_day"] == "Yes"].drop(columns=["functioning_day"])

    # `seasons` is a deterministic function of month (Trap 7) -> drop it.
    df = df.drop(columns=["seasons"])

    # Sort by timestamp: required for the chronological split (Trap 5).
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
