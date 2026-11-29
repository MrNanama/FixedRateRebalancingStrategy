# Round 22: rejected

**Change:** Keep the incumbent and add a bounded long-IEF, short-SPY tilt when Treasury intraday ranges are elevated relative to their own history and have risen more than equity ranges. Test whether that state offers extra compensation for bearing duration risk.

**Reason:** The mortgage-hedging trade used the direction of a recent Treasury move to predict follow-on demand. This test asks a different question: whether sustained uncertainty about Treasury prices improves the prospective payoff to holding duration, even if IEF has not had a net rally or selloff. Averaging ranges over several weeks should limit turnover.

**Learned from earlier rounds:** The Friday overlay reduced net Sharpe in both halves. The quarter-end dealer and proxy auction trades also failed, while the month-end benchmark trade improved both halves. A calendar date is useful when it identifies a credible trading obligation, but it has not been a reliable proxy for a broader risk premium.

**Economic mechanism:** The new return source is a time-varying duration risk premium. When Treasury price uncertainty rises without a comparable increase in equity price uncertainty, investors with limited capacity to bear rate risk may demand a larger price discount to hold intermediate Treasuries. Investors taking the other side can earn that premium if it persists after the signal close and exceeds any concurrent increase in the expected equity premium. Intraday ranges proxy for uncertainty, not for the premium itself; persistent adverse rate news could overwhelm it. The incumbent retains its institutional rebalancing, intraday liquidity-provision, and month-end benchmark-demand trades.

**Justification:** This is a new directional forecast, not a volatility multiplier. It can buy IEF after either a rally or a selloff, and it can oppose the incumbent. Unlike the rejected risk-budget overlay, it does not forecast trades when modeled target weights change: it can stay long IEF while elevated Treasury uncertainty persists. Unlike the rejected equity-depth overlay, it does not use volume or predict continued selling after poor liquidity.

**Formula:** Run the supplied current-best code unchanged through its raw score B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t - 0.25*1[$days_to_month_end == 1], where T_t is threshold_signal, M_t is m_calendar, and U_t is intraday_overlay as implemented in that code. On the same sorted paired-close index, define R_i,t = log($high_i,t/$low_i,t) for each fund i. Let A_i,t be the mean of R_i over the 21 paired dates ending at t divided by its mean over the preceding 126 paired dates, t-146 through t-21 inclusive. Set H_t = -0.20 * clip((A_IEF,t - 1.15)/0.50, 0, 1) * clip((A_IEF,t - A_SPY,t)/0.50, 0, 1). If either ratio is unavailable, set H_t = 0. The position at close t is clip(B_t + H_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.797, "sharpe_before_costs": 0.899, "sharpe_if_traded_next_open_to_close": 0.648, "return_per_year": 0.0873, "volatility_per_year": 0.1095, "max_drawdown": -0.1271, "position_traded_per_year": 56.3, "average_absolute_position": 0.279, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": -0.011, "share_of_resamples_better": 0.16, "sharpe_difference_first_half": 0.008, "sharpe_difference_second_half": -0.043, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 11%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "Positions retain the incumbent rebalancing and reversal signals and add a bounded long-IEF, short-SPY tilt when Treasury intraday ranges rise relative to their own history by more than equity ranges do.",
 "change_type": "new idea",
 "concerns": "The code matches the proposed formula, but high-low ranges measure price variability, not a duration risk premium; persistent rate news could make the tilt lose money rather than earn compensation for bearing risk.",
 "reasons": "The new tilt adds a directional forecast rather than scaling the incumbent: it compares each fund's recent range with a separate historical baseline and applies a Treasury overweight of up to 0.20. The forecast has a plausible economic basis if higher Treasury uncertainty strains investors' capacity to bear duration risk and raises the compensation they require."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The new tilt adds a directional forecast rather than scaling the incumbent: it compares each fund's recent range with a separate historical baseline and applies a Treasury overweight of up to 0.20. The forecast has a plausible economic basis if higher Treasury uncertainty strains investors' capacity to bear duration risk and raises the compensation they require.

## Code change

```diff
--- previous best
+++ new
@@ -8,9 +8,11 @@
 THRESHOLD_SHARE = 0.5
 CALENDAR_SCALE = 0.005
 
+
 def drift(weight, stock_return, bond_return):
     grown = weight * (1.0 + stock_return)
     return grown / (grown + (1.0 - weight) * (1.0 + bond_return))
+
 
 def threshold_signal(stock_returns: pd.Series, bond_returns: pd.Series, target=TARGET, deltas=DELTAS) -> pd.Series:
     deltas = np.asarray(deltas, dtype=float)
@@ -23,6 +25,7 @@
         weights = np.where(np.abs(weights - target) >= deltas - 1e-12, target, drifted)
     return pd.Series(signal, index=stock_returns.index)
 
+
 def calendar_signal(stock_returns: pd.Series, bond_returns: pd.Series, last_day: pd.Series, target=TARGET) -> pd.Series:
     signal = np.empty(len(stock_returns))
     weight, previous_was_last = target, False
@@ -33,8 +36,24 @@
         previous_was_last = bool(last)
     return pd.Series(signal, index=stock_returns.index)
 
+
+def duration_overlay(data, close) -> pd.Series:
+    highs = data['$high'].unstack('instrument').reindex(index=close.index, columns=close.columns).astype(float)
+    lows = data['$low'].unstack('instrument').reindex(index=close.index, columns=close.columns).astype(float)
+    valid = np.isfinite(highs) & np.isfinite(lows) & (highs > 0.0) & (lows > 0.0) & (highs >= lows)
+    ranges = np.log(highs.where(valid) / lows.where(valid))
+    recent = ranges.rolling(21, min_periods=21).mean()
+    reference = ranges.shift(21).rolling(126, min_periods=126).mean()
+    ratios = recent / reference.where(reference > 0.0)
+    ratios = ratios.where(np.isfinite(ratios))
+    ief = ratios['IEF']
+    spy = ratios['SPY']
+    return (-0.20 * ((ief - 1.15) / 0.50).clip(0.0, 1.0) *
+            ((ief - spy) / 0.50).clip(0.0, 1.0)).fillna(0.0)
+
+
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             duration_tilt, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -53,7 +72,8 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + duration_tilt).clip(-1.5, 1.5)
+
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -69,10 +89,12 @@
             intraday_spread = log_moves['SPY'] - log_moves['IEF']
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
+            duration_tilt = duration_overlay(data, close).reindex(returns.index)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, duration_tilt)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
+
 if __name__ == '__main__':
     calculate_position()
```
