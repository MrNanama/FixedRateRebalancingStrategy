# Round 24: rejected

**Change:** Keep the incumbent and add a bounded equity disposition-effect overlay. Go long SPY against IEF when SPY closes well above a volume-weighted estimate of recent buyers' cost basis, and short the spread when it closes well below that estimate.

**Reason:** A start-to-end return does not tell us where investors actually had opportunities to buy. Two paths with the same return can leave recent buyers with very different gains or losses if most trading took place at different prices. This tests whether that difference predicts the spread, without restricting the trade to a calendar window.

**Learned from earlier rounds:** The year-end tax-loss trade did not improve net Sharpe, and the earlier 12-minus-1-month relative momentum overlay helped in one half but hurt in the other. The strongest additions so far have targeted specific trading pressures: intraday imbalances and month-end Treasury benchmark demand.

**Economic mechanism:** The new return source is delayed equity repricing caused by investors' reluctance to realize losses and eagerness to realize gains. After favorable news, selling by investors taking profits can slow an equity rally. After unfavorable news, underwater holders' reluctance to sell can slow the decline. If those reactions leave SPY underadjusted at the close and the same pressure is weaker in intermediate Treasuries, SPY can continue to reprice relative to IEF. The incumbent retains its allocation-drift, intraday liquidity, and benchmark-demand trades.

**Justification:** The overlay adds a directional forecast based on an estimated equity cost basis, not a multiplier on rebalancing or a revival of endpoint-to-endpoint relative momentum. It can change sign when the distribution of past trading volume changes even if current prices and lookback endpoint returns are identical. It also differs from the tax-loss test: that trade sought a rebound after investors sold losers at year-end, while this trade tests continued repricing when investors defer realizing losses throughout the year. ETF volume does not identify current holders, so the cost basis is a proxy.

**Formula:** Use the supplied current-best code unchanged through its raw score B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t - 0.25*1[$days_to_month_end == 1], where T_t is threshold_signal, M_t is m_calendar, and U_t is intraday_overlay. On the same sorted paired adjusted-close index, let P_t be the SPY adjusted close and V_t the SPY $volume. For k = 1,...,126, set w_k = V_{t-k} * 2^(-(k-1)/42). Compute the reference log cost C_t = sum_k(w_k * log(P_{t-k})) / sum_k(w_k), and the gain overhang G_t = log(P_t) - C_t. Set H_t = 0.20 * sign(G_t) * clip((abs(G_t) - 0.02)/0.08, 0, 1). The position decided at close t is clip(B_t + H_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.864, "sharpe_before_costs": 0.974, "sharpe_if_traded_next_open_to_close": 0.721, "return_per_year": 0.0852, "volatility_per_year": 0.0985, "max_drawdown": -0.0981, "position_traded_per_year": 54.3, "average_absolute_position": 0.243, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": 0.057, "share_of_resamples_better": 0.819, "sharpe_difference_first_half": 0.134, "sharpe_difference_second_half": -0.071, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 70%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains allocation-drift, calendar and intraday reversal signals and adds a bounded tilt toward SPY over IEF when SPY is well above its recent volume-weighted price reference, and away from SPY when it is well below.",
 "change_type": "new idea",
 "concerns": "The comment says today's price is excluded, but it is excluded only from the reference and is correctly used to compute the gain. ETF volume and dividend-adjusted closes do not reveal current holders' actual cost bases, and the overlay assumes rather than measures weaker disposition pressure in IEF.",
 "reasons": "The overlay implements the proposed lagged, decay- and volume-weighted reference and trades in the direction of continued repricing, as the disposition-effect hypothesis predicts. It adds at most 0.20 in either direction before the final cap and leaves the incumbent signals intact."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The overlay implements the proposed lagged, decay- and volume-weighted reference and trades in the direction of continued repricing, as the disposition-effect hypothesis predicts. It adds at most 0.20 in either direction before the final cap and leaves the incumbent signals intact.

## Code change

```diff
--- previous best
+++ new
@@ -33,8 +33,31 @@
         previous_was_last = bool(last)
     return pd.Series(signal, index=stock_returns.index)
 
+def disposition_overlay(spy_close: pd.Series, spy_volume: pd.Series) -> pd.Series:
+    prices = spy_close.to_numpy(dtype=float)
+    volumes = spy_volume.reindex(spy_close.index).astype(float).to_numpy()
+    valid_price = np.isfinite(prices) & (prices > 0.0)
+    valid_history = valid_price & np.isfinite(volumes) & (volumes > 0.0)
+    log_prices = np.full(len(prices), np.nan)
+    log_prices[valid_price] = np.log(prices[valid_price])
+    overlay = np.zeros(len(prices), dtype=float)
+    lookback = 126
+    decay = 2.0 ** (-np.arange(lookback) / 42.0)
+    for t in range(lookback, len(prices)):
+        start = t - lookback
+        if not valid_price[t] or not valid_history[start:t].all():
+            continue
+        # Newest prior date gets lag-one weight; today's price and volume are excluded.
+        past_volumes = volumes[start:t][::-1]
+        weights = (past_volumes / past_volumes.max()) * decay
+        reference = np.dot(weights, log_prices[start:t][::-1]) / weights.sum()
+        if np.isfinite(reference):
+            gain = log_prices[t] - reference
+            overlay[t] = 0.20 * np.sign(gain) * np.clip((abs(gain) - 0.02) / 0.08, 0.0, 1.0)
+    return pd.Series(overlay, index=spy_close.index)
+
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             equity_overlay, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -53,7 +76,7 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + equity_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -69,8 +92,10 @@
             intraday_spread = log_moves['SPY'] - log_moves['IEF']
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
+            spy_volume = data['$volume'].xs('SPY', level='instrument')
+            equity_overlay = disposition_overlay(close['SPY'], spy_volume).reindex(returns.index)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, equity_overlay)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
