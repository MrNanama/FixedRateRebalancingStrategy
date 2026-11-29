# Round 14: ACCEPTED

**Change:** Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.

**Reason:** The catch-up trade tried to infer future demand from a price move that had already happened. This test instead uses a known execution deadline. It adds only one entry and one exit per month before netting with incumbent trades, and it makes no bet on a post-month-end reversal.

**Learned from earlier rounds:** The intraday reversal improved net Sharpe in both halves and remains part of the incumbent. The Treasury-led equity catch-up trade added almost no gross Sharpe and slightly reduced net Sharpe, so a large Treasury move with a quiet equity session was not enough to forecast next-day relative returns.

**Economic mechanism:** The new return source is demand from bond portfolios that track benchmarks reconstituted at month-end. As short-maturity securities age out and longer issues enter, the new benchmark can require more duration than the old holdings provide. Funds seeking to minimize tracking error have a reason to buy duration near the effective date. If that demand reaches the intermediate Treasury sector, IEF can benefit relative to SPY during the final trading session. The overlay tests for positive average demand; it does not assume that every benchmark extends every month. The rest of the rule still trades institutional allocation drift and temporary intraday price pressure.

**Justification:** This is a new directional trade, not a multiplier on the existing calendar signal. It takes the Treasury side even if simulated allocation drift calls for selling Treasuries. It also differs from the rejected turn-of-month contribution trade: that trade favored equities across several sessions, while this one favors Treasuries only during the final session, when benchmark trackers have an execution deadline. The calendar identifies that deadline but does not measure the size or sign of any particular month's benchmark change.

**Formula:** Use the incumbent's sorted paired adjusted closes and simple close-to-close returns. Compute T_t with the supplied threshold_signal unchanged, using target 0.60 and deltas 0, 0.001, ..., 0.025. Compute C_t with the supplied calendar_signal unchanged, using target 0.60 and last_day = ($days_to_month_end == 0). If $days_since_month_start == 0, set M_t to the sign of the previous calendar month's C on dates with $days_to_month_end == 3, taking the maximum C if multiple dates qualify and using zero if none qualify. Otherwise set M_t = clip(-C_t/0.005, -1, 1) when 0 <= $days_to_month_end <= 4, and zero on other dates. With same-day adjusted opens and closes, set I_t = log(SPY close_t/SPY open_t) - log(IEF close_t/IEF open_t). Keep U_t = -0.20*sign(I_t)*clip((abs(I_t)-0.005)/0.015, 0, 1), or zero if either open is missing or nonpositive. Set the new overlay F_t = -0.25 if $days_to_month_end == 1, and zero otherwise. The position decided at close t is clip(-0.5*T_t/0.015 + 0.5*M_t + U_t + F_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.808, "sharpe_before_costs": 0.91, "sharpe_if_traded_next_open_to_close": 0.645, "return_per_year": 0.0882, "volatility_per_year": 0.1092, "max_drawdown": -0.1271, "position_traded_per_year": 56.2, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the accepted rebalancing rule and add a bounded reversal trade against large SPY-versus-IEF moves from the open to the close. Do not fade the overnight portion of the day's move.: {"sharpe_difference": 0.043, "share_of_resamples_better": 0.963, "sharpe_difference_first_half": 0.039, "sharpe_difference_second_half": 0.056, "improves": true}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 5%

## Checks

{
 "improves_after_costs": true,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule trades against simulated stock\u2013bond allocation drift and large intraday relative moves, retains a start-of-month reversal signal, and adds a Treasury tilt for the final trading session to capture potential benchmark-related demand for duration.",
 "change_type": "new idea",
 "concerns": "The code matches the proposal, but the fixed overlay uses only the calendar: it does not measure actual benchmark duration changes, whether demand reaches IEF, or whether funds trade before the final session.",
 "reasons": "The incumbent signals retain plausible rebalancing and price-pressure mechanisms. The new overlay subtracts 0.25 before clipping at the penultimate close, aligning the Treasury tilt with the final session, when benchmark trackers may need to adjust duration."
}

## Verdict

Accepted: all checks passed. Reviewer (new idea): The incumbent signals retain plausible rebalancing and price-pressure mechanisms. The new overlay subtracts 0.25 before clipping at the penultimate close, aligning the Treasury tilt with the final session, when benchmark trackers may need to adjust duration.

## Code change

```diff
--- previous best
+++ new
@@ -51,7 +51,9 @@
     reversal = pd.Series(reference.reindex(month[first_day.to_numpy()] - 1).to_numpy(),
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
-    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay).clip(-1.5, 1.5)
+    month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
+    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
+            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
```
