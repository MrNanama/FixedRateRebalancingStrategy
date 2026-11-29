# Round 33: rejected

**Change:** Keep the incumbent and add a bounded short-SPY, long-IEF tilt after a sustained Treasury selloff has leveled off. Test whether equities continue to absorb the effect of higher corporate financing costs after the initial bond repricing has paused.

**Reason:** The incumbent responds to allocation drift, temporary flows, and realized equity tail risk, but it does not distinguish a fresh rate move from a higher-rate environment that has persisted. Requiring a quiet month in IEF after the selloff keeps the overlay from simply buying into an ongoing bond decline.

**Learned from earlier rounds:** The equity skewness overlay improved net Sharpe to 0.845 and cleared the resampling and split-sample tests. The subsequent break-and-reclaim trade reduced net Sharpe to 0.822, with the deterioration concentrated in the second half. A visible intraday recovery was not enough to identify a price concession that would still be profitable to trade at the close.

**Economic mechanism:** The new return source is delayed equity cash-flow repricing as higher borrowing costs work through debt refinancing and capital spending. Treasury prices can adjust immediately to higher yields, while the effect on companies depends on when they refinance, which projects they cancel, and when investors revise earnings expectations. If Treasury prices stabilize at a lower level but investors continue to mark down equity cash flows, SPY can underperform IEF. IEF prices are an imperfect proxy for corporate borrowing costs: stronger growth, changing credit spreads, or another rise in yields can offset the expected payoff.

**Justification:** This is a one-sided directional forecast, not a sizing change. The rejected Treasury-led catch-up trade used a fresh intraday IEF move and looked for an immediate equity discount-rate response. This trade requires the Treasury decline to be at least 21 sessions old and tests a slower cash-flow channel, without requiring SPY to have been flat. It does not assume that a Treasury rally produces an equally fast improvement in corporate cash flows.

**Formula:** Let B_t be the supplied current-best score before its final clip: threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay + month_end_overlay + tail_risk_overlay(stock_returns), with all terms computed exactly as supplied. On the incumbent's sorted paired adjusted-close series, let P_t be the IEF close. Define D_t = log(P_{t-21}/P_{t-84}) and S_t = log(P_t/P_{t-21}). Set H_t = -0.25 * clip((-D_t - 0.025)/0.035, 0, 1) * clip(1 - abs(S_t)/0.015, 0, 1). The position decided at close t is clip(B_t + H_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.843, "sharpe_before_costs": 0.944, "sharpe_if_traded_next_open_to_close": 0.656, "return_per_year": 0.0936, "volatility_per_year": 0.111, "max_drawdown": -0.152, "position_traded_per_year": 56.5, "average_absolute_position": 0.271, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a bounded equity tail-risk premium overlay. Go long SPY against IEF when recent SPY returns have a substantially heavier downside than upside tail, and take the opposite tilt when the upside tail is heavier.: {"sharpe_difference": -0.002, "share_of_resamples_better": 0.362, "sharpe_difference_first_half": 0.005, "sharpe_difference_second_half": -0.013, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 5%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains its rebalancing and existing overlays and adds a bounded tilt toward IEF and away from SPY after an earlier IEF decline followed by a small recent net move, aiming to capture delayed equity repricing from higher financing costs.",
 "change_type": "new idea",
 "concerns": "The code matches the stated formula, but a small 21-observation net move does not establish that Treasury prices were stable throughout, and IEF adjusted-close returns do not directly measure corporate borrowing costs.",
 "reasons": "The added tilt is at most 0.25 and is driven by an observable bond selloff and subsequent pause. Treasury prices can reprice faster than corporate cash-flow expectations, making the directional forecast economically plausible without displacing the incumbent rebalancing signals."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The added tilt is at most 0.25 and is driven by an observable bond selloff and subsequent pause. Treasury prices can reprice faster than corporate cash-flow expectations, making the directional forecast economically plausible without displacing the incumbent rebalancing signals.

## Code change

```diff
--- previous best
+++ new
@@ -50,8 +50,19 @@
     return (j + j.shift(1, fill_value=0.0) + j.shift(2, fill_value=0.0) +
             j.shift(3, fill_value=0.0) + j.shift(4, fill_value=0.0)) / 5.0
 
+def treasury_selloff_overlay(bond_close: pd.Series) -> pd.Series:
+    # Mask invalid prices without removing observations from the lagged series.
+    price = bond_close.where(np.isfinite(bond_close) & (bond_close > 0.0))
+    price_21 = price.shift(21)
+    price_84 = price.shift(84)
+    decline = np.log(price_21 / price_84)
+    recent_move = np.log(price / price_21)
+    selloff = ((-decline - 0.025) / 0.035).clip(0.0, 1.0)
+    stabilization = (1.0 - recent_move.abs() / 0.015).clip(0.0, 1.0)
+    return (-0.25 * selloff * stabilization).fillna(0.0)
+
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             selloff_overlay, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -70,13 +81,15 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay + tail_risk_overlay(stock_returns)).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + tail_risk_overlay(stock_returns) +
+            selloff_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
     result = pd.DataFrame({'position': 0.0}, index=data.index)
     if not data.empty:
         close = data['$close'].unstack('instrument').reindex(columns=['SPY', 'IEF']).sort_index().astype(float).dropna()
+        selloff_overlay = treasury_selloff_overlay(close['IEF'])
         returns = close.pct_change(fill_method=None).dropna()
         if not returns.empty:
             spy = data.xs('SPY', level='instrument').reindex(returns.index)
@@ -87,7 +100,8 @@
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay,
+                              selloff_overlay.reindex(returns.index))
             values = values.where(np.isfinite(returns).all(axis=1), 0.0)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
```
