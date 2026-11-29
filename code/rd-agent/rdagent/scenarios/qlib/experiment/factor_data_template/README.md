# How to read files.
For example, if you want to read `filename.h5`
```Python
import pandas as pd
df = pd.read_hdf("filename.h5", key="data")
```
NOTE: **key is always "data" for all hdf5 files **.

# Here is a short description about the data

| Filename       | Description                                                      |
| -------------- | -----------------------------------------------------------------|
| "daily_pv.h5"  | Daily data for US stocks, bond ETFs and FX rates, plus calendar. |


# For different data, We have some basic knowledge for them

## Daily price and volume data
$open: open price of the stock on that day.
$close: close price of the stock on that day.
$high: high price of the stock on that day.
$low: low price of the stock on that day.
$volume: volume of the stock on that day.
$factor: factor value of the stock on that day.

## Calendar position (same value for every instrument on a given day)
$days_since_month_start: trading days since the first trading day of the month (0 on that day).
$days_to_month_end: trading days left until the last trading day of the month (0 on that day).
$days_to_quarter_end: trading days left until the last trading day of the quarter (0 on that day).
The data is daily only: there are no intraday or clock-time fields.

## Instruments (US trading calendar, data ends 2020-11-10)
- Stocks: NASDAQ100 members (tickers; some renamed companies appear under their later ticker), and SPY (S&P 500 fund).
- Bond ETFs (adjusted prices): SHY, IEI, IEF, TLH, TLT (US Treasuries); SHV; AGG, BND (broad); LQD (investment grade);
  HYG, JNK (high yield); TIP (inflation linked); MBB; MUB; EMB, BWX (non-US).
- FX rates, prefixed "FX_": FX_EURUSD, FX_GBPUSD, FX_JPYUSD, FX_CHFUSD, FX_CADUSD, FX_AUDUSD, FX_NZDUSD, FX_SEKUSD,
  FX_NOKUSD are the US-dollar price of one unit of the foreign currency (a rise means it appreciated).
  FX_USDBROAD is the broad US dollar index (a rise means the dollar appreciated).
  FX rows have only $close (New York noon rate) and $factor; $open, $high, $low and $volume are empty,
  and a few US bank holidays are missing. Handle empty values without failing.
