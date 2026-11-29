"""Check that a factor uses only past data, by seeing whether history changes when the future is removed.

``factor.py`` is run on the data, and again on copies cut off at a date. A value dated on or before the cut
must be the same in both. Only factor values are compared, never returns or backtest results.

Two things that are not look-ahead are kept apart:

* Rounding. Values that differ only in the last digits count as equal.
* Randomness. The factor is first run twice with different random seeds. Randomness seeded inside the code
  gives the same result both times and is checked like any other factor. If the two runs differ, the effect
  of the future cannot be told apart from chance, and the coder is asked to fix the seed.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

RUN_SEEDED = (
    "import random, runpy, sys; import numpy as np; seed = int(sys.argv[1]); random.seed(seed); "
    "np.random.seed(seed); runpy.run_path('factor.py', run_name='__main__')"
)
RELATIVE_TOLERANCE = 1e-4
CUT_POSITIONS = (0.55, 0.8)  # share of the trading days kept
PERIOD_MARGIN = 5  # trading days a cut stays away from a month boundary


def cut_dates(data: pd.DataFrame) -> list[pd.Timestamp]:
    """Dates inside a month, so that anything computed over a whole month or quarter is still incomplete."""
    days = pd.DatetimeIndex(sorted(data.index.get_level_values("datetime").unique()))
    month = days.to_period("M")
    position = pd.Series(1, index=days).groupby(month).cumcount()
    remaining = pd.Series(1, index=days).groupby(month).cumcount(ascending=False)
    inside = days[(position.to_numpy() >= PERIOD_MARGIN) & (remaining.to_numpy() >= PERIOD_MARGIN)]
    if len(inside) == 0:
        inside = days[:-1]
    cuts = [inside[inside.searchsorted(days[int(share * (len(days) - 1))], side="left").clip(0, len(inside) - 1)]
            for share in CUT_POSITIONS]
    return sorted(set(cuts))


def _run(code: str, data: pd.DataFrame, seed: int, python_bin: str, timeout: int) -> pd.DataFrame:
    folder = Path(tempfile.mkdtemp(prefix="past_data_"))
    try:
        data.to_hdf(folder / "daily_pv.h5", key="data")
        (folder / "factor.py").write_text(code)
        done = subprocess.run(
            [python_bin, "-c", RUN_SEEDED, str(seed)], cwd=folder, capture_output=True, text=True, timeout=timeout
        )
        if done.returncode != 0 or not (folder / "result.h5").exists():
            raise RuntimeError(done.stderr[-1500:] or "no result.h5 was written")
        result = pd.read_hdf(folder / "result.h5")
        result = result.to_frame() if isinstance(result, pd.Series) else result
        return result.apply(pd.to_numeric, errors="coerce").sort_index()
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def differences(reference: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Rows where the two results disagree: a different value, or a value present in only one of them."""
    columns = reference.columns[:1]
    a = reference[columns[0]]
    b = other[other.columns[0]]
    index = a.index.union(b.index)
    a, b = a.reindex(index), b.reindex(index)
    typical = np.nanmedian(np.abs(a.replace([np.inf, -np.inf], np.nan))) if a.notna().any() else 0.0
    equal = np.isclose(a, b, rtol=RELATIVE_TOLERANCE, atol=RELATIVE_TOLERANCE * np.nan_to_num(typical), equal_nan=True)
    return pd.DataFrame({"with_all_data": a[~equal], "other": b[~equal]})


def find_look_ahead(code: str, data: pd.DataFrame, python_bin: str = "python", timeout: int = 900) -> str | None:
    """Return a description of the problem for the coder, or None if the factor passes."""
    data = data.sort_index()
    dates = data.index.get_level_values("datetime")
    full = _run(code, data, 0, python_bin, timeout)
    repeat = _run(code, data, 1, python_bin, timeout)
    if len(differences(full, repeat)):
        return (
            "The factor is not reproducible: two runs on the same data give different values, so it cannot be "
            "checked for use of future data. Remove the randomness, or seed it inside factor.py "
            "(for example np.random.default_rng(0), or random_state=0 for a model)."
        )
    for cut in cut_dates(data):
        try:
            short = _run(code, data[dates <= cut], 0, python_bin, timeout)
        except RuntimeError as error:
            return (
                f"The code fails when the data ends on {cut.date()}, so it cannot be checked for use of future "
                f"data. It must work on any length of history.\n{error}"
            )
        past = full[full.index.get_level_values("datetime") <= cut]
        changed = differences(past, short)
        if len(changed):
            first = changed.index.get_level_values("datetime").min()
            return (
                f"The factor uses future data. When all data after {cut.date()} is removed, {len(changed)} values "
                f"dated on or before it change (the earliest on {pd.Timestamp(first).date()}). The value for a day "
                "may only use data up to that day: use trailing windows, never negative shifts, statistics over the "
                "whole sample, or over a month or quarter that has not finished. For the position in the month or "
                "quarter use the columns $days_since_month_start, $days_to_month_end and $days_to_quarter_end "
                "instead of deriving it from the dates in the data."
            )
    return None
