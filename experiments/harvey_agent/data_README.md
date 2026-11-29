daily_pv.h5, read with pd.read_hdf("daily_pv.h5", key="data"): daily data indexed by (datetime, instrument) with
exactly two instruments, SPY (US large-cap stocks) and IEF (7-10 year US Treasury bonds). Columns:
$open, $high, $low, $close (adjusted for splits and dividends), $volume, $factor,
$days_since_month_start (trading days since the month began), $days_to_month_end (trading days left in the month,
0 on the last one), $days_to_quarter_end (the same for the calendar quarter).
No other data exists. The calendar columns are known in advance; use them to find how far a day is from the start
or end of its month or quarter, and never count this from the rows of the data.