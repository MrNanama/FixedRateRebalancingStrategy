"""Build ~/.qlib/qlib_data/multiasset_data: Qlib's us_data plus daily FX rates, with a "multiasset" pool.

Runs inside the Qlib Docker image. Stocks and bond ETFs already ship with us_data, so only the FX
series are ingested (CSV -> Qlib binary with Qlib's dump_bin). Source: FRED, public, no API key.

NASDAQ100 membership rows that use a retired ticker are pointed at the ticker under which us_data
holds that security's history (RENAMES), which removes part of the survivorship bias.
"""

import io
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path("~/.qlib/qlib_data").expanduser()
SOURCE, TARGET = DATA / "us_data", DATA / "multiasset_data"
DUMP_BIN = "/workspace/qlib/scripts/dump_bin.py"

EQUITY_ETFS = ["SPY"]  # S&P 500 fund; not part of the NASDAQ100 benchmark basket
BONDS = ["SHV", "SHY", "IEI", "IEF", "TLH", "TLT", "AGG", "BND", "LQD", "HYG", "JNK", "TIP", "MBB", "MUB", "EMB", "BWX"]

# Retired ticker in the membership file -> ticker holding the same security's history in us_data.
# Only renames checked against company/SEC/exchange notices, with an unbroken price series across the date.
# Deliberately left out: mergers into a different company (e.g. BRCM->AVGO, GMCR->KDP, VIAB->VIAC),
# ambiguous histories (IACI->IAC), other share classes (CMCSK) and short-lived temporary tickers.
RENAMES = {
    "ERTS": "EA",  # Electronic Arts, 2011-12-20
    "RIMM": "BB",  # Research In Motion -> BlackBerry, 2013-02-04
    "HANS": "MNST",  # Hansen Natural -> Monster Beverage, 2012-01-09
    "SYMC": "NLOK",  # Symantec -> NortonLifeLock, 2019-11-05
    "KFT": "MDLZ",  # Kraft Foods Inc -> Mondelez, 2012-10-02
    "CTRP": "TCOM",  # Ctrip -> Trip.com, 2019-11-05
    "PCLN": "BKNG",  # Priceline -> Booking Holdings, 2018-02-27
    "LINTA": "QRTEA",  # Liberty Interactive (-> QVCA 2014-10-07) -> Qurate Retail, 2018
    "QVCA": "QRTEA",
    "UAUA": "UAL",  # UAL Corp -> United Continental, 2010-10-01
    "LVNTA": "GLIBA",  # Liberty Ventures shares exchanged 1:1 for GCI Liberty class A, 2018-03-12
}

# symbol: (FRED series, invert). Inverted series are quoted per US dollar at source;
# after inversion every currency pair is "US dollars per one unit of foreign currency".
FX = {
    "FX_EURUSD": ("DEXUSEU", False),
    "FX_GBPUSD": ("DEXUSUK", False),
    "FX_AUDUSD": ("DEXUSAL", False),
    "FX_NZDUSD": ("DEXUSNZ", False),
    "FX_JPYUSD": ("DEXJPUS", True),
    "FX_CHFUSD": ("DEXSZUS", True),
    "FX_CADUSD": ("DEXCAUS", True),
    "FX_SEKUSD": ("DEXSDUS", True),
    "FX_NOKUSD": ("DEXNOUS", True),
    "FX_USDBROAD": ("DTWEXBGS", False),  # broad dollar index, starts 2006
}


def fred(series: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
    for attempt in range(4):
        try:
            raw = urllib.request.urlopen(url, timeout=60).read()
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    df = pd.read_csv(io.BytesIO(raw), na_values=".")
    if list(df.columns) != ["observation_date", series]:
        raise ValueError(f"Unexpected columns from FRED for {series}: {list(df.columns)}")
    return df.set_index(pd.to_datetime(df["observation_date"]))[series].astype(float).dropna()


def remap_membership(rows: list[str], available: set[str]) -> tuple[list[str], int]:
    """Apply RENAMES to "symbol<TAB>start<TAB>end" rows and merge each symbol's overlapping periods."""
    spans: dict[str, list[tuple[str, str]]] = {}
    renamed = 0
    for row in rows:
        symbol, start, end = row.split("\t")
        if RENAMES.get(symbol) in available:
            symbol = RENAMES[symbol]
            renamed += 1
        spans.setdefault(symbol, []).append((start, end))
    merged = []
    for symbol, periods in sorted(spans.items()):
        current: list[list[str]] = []
        for start, end in sorted(periods):
            if current and start <= current[-1][1]:  # ISO dates compare correctly as text
                current[-1][1] = max(current[-1][1], end)
            else:
                current.append([start, end])
        merged += [f"{symbol}\t{start}\t{end}" for start, end in current]
    return merged, renamed


def main() -> None:
    if TARGET.exists():
        print(f"{TARGET} already exists; delete it to rebuild.")
        return
    calendar = pd.DatetimeIndex(pd.read_csv(SOURCE / "calendars" / "day.txt", header=None)[0])
    series = {symbol: fred(code) for symbol, (code, _) in FX.items()}  # fetch everything before writing anything

    work = TARGET.with_name(TARGET.name + ".building")
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(SOURCE, work, ignore=shutil.ignore_patterns("*.zip"))  # the download archive is not data
    with tempfile.TemporaryDirectory() as csv_dir:
        for symbol, close in series.items():
            if FX[symbol][1]:
                close = 1.0 / close
            # keep only US trading days that have a published rate
            close = close[close.index.isin(calendar)]
            frame = pd.DataFrame({"date": close.index.strftime("%Y-%m-%d"), "symbol": symbol, "close": close.values})
            for column in ("open", "high", "low", "volume"):
                frame[column] = float("nan")  # not published; left empty rather than made up
            frame["factor"] = 1.0
            frame["change"] = frame["close"].pct_change()
            frame.to_csv(Path(csv_dir) / f"{symbol.lower()}.csv", index=False)
        subprocess.run(
            [sys.executable, DUMP_BIN, "dump_fix", "--data_path", csv_dir, "--qlib_dir", str(work),
             "--include_fields", "open,high,low,close,volume,factor,change", "--max_workers", "4"],
            check=True,
        )

    # The pool: NASDAQ100 with its point-in-time membership dates, plus every bond ETF and FX series.
    listed = {line.split("\t")[0]: line for line in (work / "instruments" / "all.txt").read_text().splitlines()}
    nasdaq = work / "instruments" / "nasdaq100.txt"
    rows, renamed = remap_membership([r for r in nasdaq.read_text().splitlines() if r], set(listed))
    nasdaq.write_text("\n".join(rows) + "\n")  # also the stock list for the equal-weight benchmark
    missing = [s for s in EQUITY_ETFS + BONDS + list(FX) if s not in listed]
    if missing:
        raise ValueError(f"Not found in the dataset: {missing}")
    rows += [listed[s] for s in EQUITY_ETFS + BONDS + list(FX)]
    (work / "instruments" / "multiasset.txt").write_text("\n".join(rows) + "\n")
    work.rename(TARGET)
    print(f"Built {TARGET}: {len(rows)} pool rows, {len(EQUITY_ETFS)} equity ETF, {len(BONDS)} bond ETFs, {len(FX)} FX series, {renamed} renamed memberships.")


if __name__ == "__main__":
    main()
