# Round 15: rejected

**Change:** Keep the incumbent and add a 0.35-unit short-SPY, long-IEF position from the quarter-end close to the next trading day's close. Test whether Treasury prices recover when quarter-end dealer balance-sheet constraints ease.

**Reason:** The incumbent Treasury overlay ends at the month-end close. This test targets the next session, when a different mechanism can operate: dealers can resume intermediating Treasury trades after the reporting snapshot. One entry and exit per quarter before netting limits incremental turnover.

**Learned from earlier rounds:** The final-session Treasury overlay raised net Sharpe from 0.765 to 0.808, improved both sample halves, and beat the prior rule in 96.3% of resamples. Earlier tests of return continuation did not clear the acceptance bar. A specific institutional deadline has worked better so far than using a recent price move to infer which trades are still to come.

**Economic mechanism:** The new return source is the reversal of a Treasury liquidity discount caused by quarter-end dealer balance-sheet constraints. Dealers that reduce repo financing or inventory around reporting dates may leave customers facing larger price concessions to sell cash Treasuries. If those concessions persist at the quarter-end close and fade when dealers resume normal intermediation, intermediate Treasuries can rebound relative to equities. The incumbent still trades allocation drift, its month-turn unwind, intraday liquidity provision, and pre-close demand from bond benchmark trackers.

**Justification:** This is a separate directional trade, not a quarter-end multiplier on the allocation-drift signal. The accepted overlay anticipates buying by benchmark trackers before the final close; this overlay anticipates a recovery after that close as dealer constraints ease. The calendar identifies the reporting boundary, not whether Treasuries are actually cheap. The test can fail if buyers absorb the selling before the close or if the rebound is no stronger in Treasuries than in equities.

**Formula:** Use the incumbent's sorted, paired adjusted closes and simple close-to-close returns. Compute T_t with the supplied threshold_signal unchanged, with target 0.60 and deltas 0, 0.001, ..., 0.025. Compute C_t with the supplied calendar_signal unchanged, with target 0.60 and last_day = ($days_to_month_end == 0). If $days_since_month_start == 0, set M_t to the sign of the previous calendar month's C on dates with $days_to_month_end == 3, taking the maximum C if multiple dates qualify and using zero if none qualify. Otherwise, set M_t = clip(-C_t/0.005, -1, 1) when 0 <= $days_to_month_end <= 4, and zero otherwise. With same-day adjusted opens and closes, let I_t = log(SPY close_t/SPY open_t) - log(IEF close_t/IEF open_t). Set U_t = -0.20*sign(I_t)*clip((abs(I_t)-0.005)/0.015, 0, 1), or zero if either open is missing or nonpositive. Keep F_t = -0.25 if $days_to_month_end == 1, and zero otherwise. Add Q_t = -0.35 if $days_to_quarter_end == 0, and zero otherwise. The position decided at close t is clip(-0.5*T_t/0.015 + 0.5*M_t + U_t + F_t + Q_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.758, "sharpe_before_costs": 0.86, "sharpe_if_traded_next_open_to_close": 0.597, "return_per_year": 0.0834, "volatility_per_year": 0.11, "max_drawdown": -0.1271, "position_traded_per_year": 56.1, "average_absolute_position": 0.276, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": -0.049, "share_of_resamples_better": 0.051, "sharpe_difference_first_half": -0.066, "sharpe_difference_second_half": -0.026, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 99%
Share of days on which the position differs: 2%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains its allocation-drift, month-turn, and intraday reversal signals and adds a long-IEF, short-SPY tilt at the quarter-end close to capture a possible Treasury rebound as dealer balance-sheet constraints ease.",
 "change_type": "new idea",
 "concerns": "The code uses quarter-end as a proxy; it does not observe dealer constraints or a Treasury discount, and any rebound may not be stronger in IEF than in SPY. The position cap can reduce the effective 0.35-unit tilt.",
 "reasons": "The code adds the tilt only when the supplied quarter-end counter is zero, matching the proposed close-to-next-close timing. Reporting-date pressure on dealer intermediation gives both the timing and the direction a plausible economic basis."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The code adds the tilt only when the supplied quarter-end counter is zero, matching the proposed close-to-next-close timing. Reporting-date pressure on dealer intermediation gives both the timing and the direction a plausible economic basis.

## Code change

```diff
--- previous best
+++ new
@@ -34,7 +34,7 @@
     return pd.Series(signal, index=stock_returns.index)
 
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             days_to_quarter_end, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -52,8 +52,9 @@
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
+    quarter_end_overlay = -0.35 * (days_to_quarter_end == 0).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + quarter_end_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -70,7 +71,7 @@
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, spy['$days_to_quarter_end'])
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
