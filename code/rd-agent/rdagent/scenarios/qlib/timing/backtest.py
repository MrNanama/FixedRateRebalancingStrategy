"""The fixed backtest and code rules for a stock-bond timing rule. The model writes positions; it cannot change this file.

A position w_t is decided with information up to the close of day t. It is long SPY and short IEF by the same
amount when positive and is limited to +-1.5. It earns w_t * (SPY return - IEF return) from the close of t to the
close of t+1, after COST_BP per unit traded per side on each fund. Borrowing costs are not included.
"""

import ast
import re

import numpy as np
import pandas as pd

START = "2003-08-01"  # the first year of data is warm-up
CAP = 1.5
COST_BP = 1.0
BLOCK = 20
DRAWS = 2000
REQUIRED_SHARE = 0.8  # share of bootstrap resamples that must agree for "improves"


def market_frame(data: pd.DataFrame) -> pd.DataFrame:
    """One row per day with both funds' prices and returns, from data indexed by (datetime, instrument)."""
    wide = data.sort_index()[["$open", "$close", "$days_to_month_end", "$days_since_month_start", "$days_to_quarter_end"]]
    spy, ief = (wide.xs(name, level="instrument").astype(float) for name in ("SPY", "IEF"))
    days = spy["$close"].dropna().index.intersection(ief["$close"].dropna().index)
    spy, ief = spy.loc[days], ief.loc[days]
    frame = pd.DataFrame(index=days)
    frame["spy_return"] = spy["$close"].pct_change()
    frame["ief_return"] = ief["$close"].pct_change()
    frame["gap"] = frame.spy_return - frame.ief_return
    frame["day_gap"] = (spy["$close"] / spy["$open"] - 1) - (ief["$close"] / ief["$open"] - 1)
    frame["to_end"] = spy["$days_to_month_end"]
    frame["since_start"] = spy["$days_since_month_start"]
    frame["to_quarter_end"] = spy["$days_to_quarter_end"]
    for name in ("to_end", "since_start", "to_quarter_end"):
        # only the calendar's unfinished last month or quarter may be empty
        if frame[name].iloc[: -70].isna().any() or not (frame[name] == 0).any():
            raise ValueError(f"The calendar column behind {name} is missing or incomplete")
    return frame.iloc[1:]


def positions_from_result(result: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    """Turn a factor result into one position per day; raise ValueError if it is not a market-wide position."""
    if result.shape[1] != 1:
        raise ValueError(f"result.h5 must hold exactly one column, found {list(result.columns)}")
    if not isinstance(result.index, pd.MultiIndex) or list(result.index.names) != ["datetime", "instrument"]:
        raise ValueError("result.h5 must be indexed by (datetime, instrument)")
    values = result.iloc[:, 0].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    wide = values.unstack("instrument")
    if ((wide.max(axis=1) - wide.min(axis=1)).fillna(0) > 1e-9).any():
        raise ValueError("The position is market-wide: every instrument must carry the same value on a given day")
    position = wide.max(axis=1).reindex(days)
    if position.notna().mean() < 0.5:
        raise ValueError(f"The position is missing on {position.isna().mean():.0%} of days")
    return position.fillna(0.0).clip(-CAP, CAP)


def daily_returns(position: pd.Series, market: pd.DataFrame, cost_bp: float = COST_BP, next_open: bool = False) -> pd.DataFrame:
    """Daily gross and net returns. next_open: enter at the next open and leave at its close instead."""
    held = position.reindex(market.index).shift(1)
    gross = held * (market.day_gap if next_open else market.gap)
    traded = 4 * held.abs() if next_open else 2 * held.diff().abs()
    out = pd.DataFrame({"gross": gross, "net": gross - cost_bp * 1e-4 * traded, "held": held})
    return out.loc[START:].dropna()


def sharpe(returns: pd.Series) -> float:
    deviation = returns.std()
    return float(returns.mean() / deviation * np.sqrt(252)) if deviation > 0 else 0.0


def metrics(position: pd.Series, market: pd.DataFrame) -> dict:
    close = daily_returns(position, market)
    total = close.net.cumsum()
    years = len(close) / 252
    return {
        "sharpe": round(sharpe(close.net), 3),
        "sharpe_before_costs": round(sharpe(close.gross), 3),
        "sharpe_if_traded_next_open_to_close": round(sharpe(daily_returns(position, market, next_open=True).net), 3),
        "return_per_year": round(float(close.net.mean() * 252), 4),
        "volatility_per_year": round(float(close.net.std() * np.sqrt(252)), 4),
        "max_drawdown": round(float((total - total.cummax().clip(lower=0)).min()), 4),
        "position_traded_per_year": round(float(close.held.diff().abs().sum() / years), 1),
        "average_absolute_position": round(float(close.held.abs().mean()), 3),
        "share_of_days_with_a_position": round(float((close.held.abs() > 1e-9).mean()), 3),
    }


def block_indices(n: int, draws: int = DRAWS, block: int = BLOCK, seed: int = 0) -> np.ndarray:
    starts = np.random.default_rng(seed).integers(0, n, size=(draws, n // block + 1))
    return (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n] % n


def improvement(new: pd.Series, best: pd.Series, market: pd.DataFrame) -> dict:
    """Is the new rule's Sharpe ratio after costs higher than the current best's: reliably over the whole sample
    (paired bootstrap), and also in each half of it taken separately?"""
    both = pd.concat([daily_returns(new, market).net, daily_returns(best, market).net], axis=1, join="inner")
    a, b = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
    index = block_indices(len(both))

    def ratios(x):
        sample = x[index]
        deviation = sample.std(axis=1, ddof=1)
        return np.divide(sample.mean(axis=1), deviation, out=np.zeros(len(sample)), where=deviation > 0) * np.sqrt(252)

    difference = sharpe(both.iloc[:, 0]) - sharpe(both.iloc[:, 1])
    share = float(np.mean(ratios(a) - ratios(b) > 0))
    middle = len(both) // 2
    first, second = (sharpe(part.iloc[:, 0]) - sharpe(part.iloc[:, 1]) for part in (both.iloc[:middle], both.iloc[middle:]))
    return {"sharpe_difference": round(difference, 3), "share_of_resamples_better": round(share, 3),
            "sharpe_difference_first_half": round(first, 3), "sharpe_difference_second_half": round(second, 3),
            "improves": bool(difference > 0 and share >= REQUIRED_SHARE and first > 0 and second > 0)}


def random_tweaks(baseline: dict, market: pd.DataFrame, count: int = 200, seed: int = 0) -> list[float]:
    """Sharpe ratios of the starting rule with its constants drawn at random: what tuning alone can reach."""
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(count):
        position = baseline["position"](
            market.spy_return, market.ief_return, market.to_end,
            target=rng.uniform(0.5, 0.7), deltas=np.linspace(0, rng.uniform(0.01, 0.05), 11),
            scale=rng.uniform(0.0075, 0.03), window=int(rng.integers(2, 10)), threshold_share=rng.uniform(0.2, 0.8),
        ).clip(-CAP, CAP)
        result.append(sharpe(daily_returns(position, market).net))
    return result


def code_problem(code: str) -> str | None:
    """Why the code breaks the rules for a position rule, or None. Rules: numpy/pandas only, reads daily_pv.h5,
    writes result.h5, and no calendar dates or years written into it (a rule must not single out episodes)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return f"The code does not parse: {error}"
    banned_names = {"open", "eval", "exec", "compile", "__import__", "globals", "getattr", "input"}
    banned_attributes = {"load", "loadtxt", "genfromtxt", "fromfile", "memmap", "save", "savez", "savetxt", "tofile",
                         "to_csv", "to_pickle", "to_parquet", "to_json", "to_excel", "to_sql", "to_feather"}
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body
                  and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                if name.split(".")[0] not in {"numpy", "pandas", "math", "__future__"}:
                    return f"Only numpy, pandas and math may be imported, not {name}"
        if isinstance(node, ast.Name) and node.id in banned_names:
            return f"{node.id} may not be used"
        if isinstance(node, ast.Attribute) and (node.attr in banned_attributes or node.attr.startswith("__")):
            return f".{node.attr} may not be used"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            kind = node.func.attr
            if kind.startswith("read_") or kind == "to_hdf":
                wanted = "daily_pv.h5" if kind.startswith("read_") else "result.h5"
                first = node.args[0] if node.args else None
                if kind not in ("read_hdf", "to_hdf") or not (isinstance(first, ast.Constant) and first.value == wanted):
                    return f"{kind} may only be used as read_hdf('daily_pv.h5') or to_hdf('result.h5')"
        if isinstance(node, ast.Constant) and id(node) not in docstrings:
            value = node.value
            if isinstance(value, str) and re.search(r"(19|20)\d\d", value):
                return f"Dates may not be written into the code: {value!r}"
            if type(value) is int and 1990 <= value <= 2040:
                return f"The number {value} looks like a year; rules may not single out periods of history"
    return None
