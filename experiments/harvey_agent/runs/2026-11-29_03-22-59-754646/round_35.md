# Round 35: rejected

**Change:** Keep the incumbent and add a one-session SPY options-expiry pinning trade. At the Thursday close before the standard monthly expiry Friday, tilt SPY against IEF toward the nearest $5 SPY option strike if that strike is within half a typical daily range.

**Reason:** The rejected order-splitting signal inferred unfinished demand from how SPY traded. This tests a different source of demand: hedges tied to a fixed strike and an expiration deadline. It can point in either direction regardless of the day's return, and it adds at most one entry and exit per month before netting with the incumbent.

**Learned from earlier rounds:** The equity-skew overlay raised net Sharpe to 0.845 and improved both sample halves. The subsequent tests of stop-loss reversal, delayed borrowing-cost effects, and persistent equity order flow did not clear the bar. In particular, repeated heavy-volume closes near one end of the range did not predict profitable continuation in either half.

**Economic mechanism:** The new return source is price pressure from equity-option hedging and position unwinds near expiration. When positions are concentrated at a nearby strike, hedgers with net positive gamma sell SPY as it rises and buy as it falls. That can help keep it near the strike, while expiration-related unwinds can also concentrate trading there. If these flows pull SPY toward the strike over the expiry session, the spread can capture the move without requiring a corresponding Treasury move. The nearest $5 strike is a proxy for concentrated positioning, not an observation of open interest or dealer gamma. Net short gamma can produce the opposite effect. The rest of the rule retains its rebalancing, intraday liquidity, Treasury benchmark, and equity tail-risk signals.

**Justification:** This is a new directional forecast, not a resizing of the intraday fade. Two otherwise similar SPY sessions can produce opposite tilts because SPY finishes on opposite sides of the strike. Unlike the rejected break-and-reclaim trade, the reference level is a nominal option strike, not a recent price low, and the trade is active only ahead of standard monthly expiration.

**Formula:** Let B_t be the supplied current-best score before its final clip: threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay + month_end_overlay + tail_risk_overlay(stock_returns), with every term computed exactly as supplied. On the incumbent's sorted paired-close index, set H_t = 0 unless t is Thursday and the next calendar day has day of month in {15,16,17,18,19,20,21}. On a qualifying date, reconstruct SPY's unadjusted close p_t = $close_t / $factor_t, using adjusted close = unadjusted close times factor. Set K_t = 5 * floor(p_t/5 + 0.5). Let A_t be the median of log(SPY $high / SPY $low) over the 21 paired-close observations strictly before t. Define x_t = log(K_t/p_t)/A_t. Set H_t = 0.20 * sign(x_t) * max(0, 1 - abs(4*abs(x_t) - 1)). The close-t position is clip(B_t + H_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.832, "sharpe_before_costs": 0.933, "sharpe_if_traded_next_open_to_close": 0.642, "return_per_year": 0.092, "volatility_per_year": 0.1106, "max_drawdown": -0.152, "position_traded_per_year": 56.5, "average_absolute_position": 0.27, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a bounded equity tail-risk premium overlay. Go long SPY against IEF when recent SPY returns have a substantially heavier downside than upside tail, and take the opposite tilt when the upside tail is heavier.: {"sharpe_difference": -0.013, "share_of_resamples_better": 0.029, "sharpe_difference_first_half": -0.013, "sharpe_difference_second_half": -0.015, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 2%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "Positions still mainly reflect estimated stock\u2013bond rebalancing flows, with the existing intraday reversal and equity skew overlays plus a small tilt toward the nearest nominal $5 SPY strike ahead of the third Friday.",
 "change_type": "new idea",
 "concerns": "The third-Friday check does not account for holiday-shifted expiries, so the trade may miss the actual expiry session. The $5 grid does not verify listed strikes, open-interest concentration, or dealer gamma, and the nominal price reconstruction assumes the stated $factor convention.",
 "reasons": "The code preserves the incumbent signals and adds a tilt of at most 0.20 whose direction follows the gap to the proxy strike and whose size depends on that gap relative to the prior 21-session median range. Expiry-related hedging makes this a plausible directional hypothesis, although positive gamma can damp moves without necessarily pulling SPY toward the strike."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The code preserves the incumbent signals and adds a tilt of at most 0.20 whose direction follows the gap to the proxy strike and whose size depends on that gap relative to the prior 21-session median range. Expiry-related hedging makes this a plausible directional hypothesis, although positive gamma can damp moves without necessarily pulling SPY toward the strike.

## Code change

```diff
--- previous best
+++ new
@@ -50,8 +50,31 @@
     return (j + j.shift(1, fill_value=0.0) + j.shift(2, fill_value=0.0) +
             j.shift(3, fill_value=0.0) + j.shift(4, fill_value=0.0)) / 5.0
 
+def expiry_pinning_overlay(spy: pd.DataFrame, paired_close: pd.Series) -> pd.Series:
+    index = paired_close.index
+    bars = spy.reindex(index)
+    high = bars['$high'].astype(float)
+    low = bars['$low'].astype(float)
+    valid_bar = np.isfinite(high) & np.isfinite(low) & (high >= low) & (low > 0.0)
+    log_range = np.log(high.where(valid_bar) / low.where(valid_bar))
+    # Shift on the paired-close index, before aligning to the return dates.
+    typical_range = log_range.shift(1).rolling(21, min_periods=21).median()
+
+    next_day = index + pd.Timedelta(days=1)
+    expiry_eve = (index.dayofweek == 3) & (next_day.day >= 15) & (next_day.day <= 21)
+    factor = bars['$factor'].astype(float)
+    valid_price = (np.isfinite(paired_close) & (paired_close > 0.0) &
+                   np.isfinite(factor) & (factor > 0.0))
+    active = expiry_eve & valid_price & (typical_range > 0.0)
+    price = paired_close[active] / factor[active]
+    strike = 5.0 * np.floor(price / 5.0 + 0.5)
+    strike = strike.where(strike > 0.0)
+    x = np.log(strike / price) / typical_range[active]
+    overlay = 0.20 * np.sign(x) * (1.0 - (4.0 * x.abs() - 1.0).abs()).clip(lower=0.0)
+    return overlay.reindex(index).fillna(0.0)
+
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             pinning_overlay, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -70,7 +93,8 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay + tail_risk_overlay(stock_returns)).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + tail_risk_overlay(stock_returns) +
+            pinning_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -79,15 +103,17 @@
         close = data['$close'].unstack('instrument').reindex(columns=['SPY', 'IEF']).sort_index().astype(float).dropna()
         returns = close.pct_change(fill_method=None).dropna()
         if not returns.empty:
-            spy = data.xs('SPY', level='instrument').reindex(returns.index)
+            spy_bars = data.xs('SPY', level='instrument')
+            spy = spy_bars.reindex(returns.index)
             # Use the adjusted OHLC open directly, without applying $factor a second time.
             opens = data['$open'].unstack('instrument').reindex(index=returns.index, columns=close.columns).astype(float)
             log_moves = np.log(close.reindex(returns.index) / opens.where(opens > 0.0))
             intraday_spread = log_moves['SPY'] - log_moves['IEF']
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
+            pinning_overlay = expiry_pinning_overlay(spy_bars, close['SPY']).reindex(returns.index)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, pinning_overlay)
             values = values.where(np.isfinite(returns).all(axis=1), 0.0)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
```
