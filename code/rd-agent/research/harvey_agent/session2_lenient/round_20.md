# Round 20: rejected

**Change:** Keep the incumbent and add a 0.25-unit long-SPY, short-IEF overlay ahead of the likely monthly 10-year Treasury auction. Exit before the proxy auction session rather than betting on a post-auction rebound.

**Reason:** The auction cycle offers a testable reason for Treasury-specific selling that does not require inferring forced trades from recent losses or volume. A two-session window targets the pre-auction concession and limits incremental turnover.

**Learned from earlier rounds:** The joint-selloff and IEF-volume overlay reduced net Sharpe in both halves. Heavy trading during a selloff did not reliably identify a Treasury price concession worth buying. The accepted month-end overlay suggests that a specific institutional trading deadline can be a better starting point, though its success does not prove the benchmark-demand explanation.

**Economic mechanism:** The new return source is the price concession ahead of scheduled Treasury issuance. Dealers and other bidders may hedge prospective inventory or reduce existing duration exposure before taking down new 10-year notes. That can put temporary pressure on intermediate Treasuries without a comparable reason for equities to sell. If the pressure builds during the holding window, short IEF can earn a return relative to SPY. The incumbent still trades balanced-portfolio rebalancing, temporary intraday price pressure, and month-end bond benchmark demand.

**Justification:** This adds a standalone directional forecast tied to primary-market supply, not a multiplier on rebalancing. Unlike the rejected quarter-end dealer trade, it shorts Treasuries ahead of an issuance event rather than buying them after a reporting deadline. The Wednesday nearest the 10th is a calendar proxy, not an observed auction date; schedule mismatches and concessions already priced by entry can erase the payoff.

**Formula:** Use the supplied current-best code unchanged through its raw score B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t - 0.25*1[$days_to_month_end == 1]. T_t is the supplied threshold_signal on paired adjusted close-to-close simple returns, with target 0.60 and deltas 0, 0.001, ..., 0.025. Compute C_t with the supplied calendar_signal on those same returns, using last_day = ($days_to_month_end == 0). On the first trading day ($days_since_month_start == 0), M_t is the sign of the previous calendar month's C on dates with $days_to_month_end == 3, using the maximum if multiple observations qualify and zero if none qualify. Otherwise M_t = clip(-C_t/0.005, -1, 1) when 0 <= $days_to_month_end <= 4, and zero otherwise. With I_t = log(SPY adjusted close_t / SPY adjusted open_t) - log(IEF adjusted close_t / IEF adjusted open_t), U_t = -0.20*sign(I_t)*clip((abs(I_t)-0.005)/0.015, 0, 1), or zero if either open is missing or nonpositive. For each calendar month let A be the Wednesday nearest that month's 10th, the unique Wednesday from the 7th through the 13th inclusive. Set Q_t = +0.25 if the calendar date of t is A minus five calendar days (Friday) or A minus two calendar days (Monday), and zero otherwise. The position decided at close t is clip(B_t + Q_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.761, "sharpe_before_costs": 0.865, "sharpe_if_traded_next_open_to_close": 0.582, "return_per_year": 0.0854, "volatility_per_year": 0.1123, "max_drawdown": -0.153, "position_traded_per_year": 58.9, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": -0.047, "share_of_resamples_better": 0.126, "sharpe_difference_first_half": -0.055, "sharpe_difference_second_half": -0.034, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 99%
Share of days on which the position differs: 9%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains its portfolio-rebalancing, intraday reversal, and month-end signals and adds a long-SPY, short-IEF tilt on the Friday and Monday before a proxy 10-year Treasury auction, aiming to capture pre-auction selling pressure in Treasuries.",
 "change_type": "new idea",
 "concerns": "The code matches the stated formula, but the Wednesday nearest the 10th is not an observed auction date and does not adjust for holidays or rescheduling. On a normal trading calendar, the overlay runs from Friday close to Tuesday close, so it misses any concession that occurs before entry or on Wednesday before the auction.",
 "reasons": "Dealers and bidders may hedge or shed duration ahead of new Treasury supply, plausibly putting pressure on IEF relative to SPY. The code expresses that hypothesis through a bounded overlay while leaving the incumbent rebalancing signals intact."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): Dealers and bidders may hedge or shed duration ahead of new Treasury supply, plausibly putting pressure on IEF relative to SPY. The code expresses that hypothesis through a bounded overlay while leaving the incumbent rebalancing signals intact.

## Code change

```diff
--- previous best
+++ new
@@ -52,8 +52,16 @@
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
+
+    dates = stock_returns.index
+    day = dates.day
+    weekday_of_tenth = (dates.dayofweek + 10 - day) % 7
+    # Wednesday is weekday 2; choose its offset from the 10th in [-3, 3].
+    auction_day = 10 + (2 - weekday_of_tenth + 3) % 7 - 3
+    auction_overlay = pd.Series(0.25 * ((day == auction_day - 5) | (day == auction_day - 2)),
+                                index=dates)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + auction_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
```
