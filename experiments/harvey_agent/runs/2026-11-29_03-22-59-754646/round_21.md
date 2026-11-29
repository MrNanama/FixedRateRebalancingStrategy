# Round 21: rejected

**Change:** Keep the incumbent and add a 0.20-unit long-SPY, short-IEF overlay at Friday closes. Test whether investors earn a relative equity premium for carrying exposure through the routine weekend market closure.

**Reason:** The auction trade depended on an inferred event date. This test uses an observable feature of the holding interval: a Friday close normally precedes two days when neither ETF can trade. The overlay requires no inference from recent returns and adds at most one entry and one exit per week before netting with the incumbent.

**Learned from earlier rounds:** The approximate Treasury auction window lowered net Sharpe in both halves, while the final-session Treasury benchmark trade improved it in both. A plausible trading motive is not enough if the rule cannot identify when the demand reaches the market. The incumbent's net Sharpe remains 0.808.

**Economic mechanism:** The new return source is compensation for bearing equity gap risk while markets are closed. Investors who cannot adjust their positions over the weekend may prefer to enter it with less equity exposure and more Treasury exposure. If that preference depresses SPY relative to IEF at the Friday close, investors willing to carry the opposite position may earn a premium by the next close. Treasuries also carry weekend news risk, so the hypothesis is about relative compensation, not a risk-free weekend effect. The rest of the rule retains its institutional rebalancing, intraday liquidity provision, and month-end benchmark demand signals.

**Justification:** This is a standalone directional forecast, not a multiplier on the incumbent. It can add equity exposure even when the rebalancing rule calls for selling stocks. Unlike the rejected Treasury hedge-value tilt, it does not estimate a persistent stock–bond correlation regime; it tests whether the premium is concentrated in a specific holding interval when investors cannot trade.

**Formula:** Use the supplied current-best code unchanged up to its final clip. On sorted paired adjusted closes, compute simple close-to-close returns and T_t with the supplied threshold_signal, using target 0.60 and deltas 0, 0.001, ..., 0.025. Compute C_t with the supplied calendar_signal and last_day = ($days_to_month_end == 0). On the first trading day ($days_since_month_start == 0), set M_t to the sign of the previous calendar month's C on dates with $days_to_month_end == 3, taking the maximum if multiple observations qualify and using zero if none qualify. On other days with 0 <= $days_to_month_end <= 4, set M_t = clip(-C_t/0.005, -1, 1); otherwise M_t = 0. Let I_t = log(SPY adjusted close_t / SPY adjusted open_t) - log(IEF adjusted close_t / IEF adjusted open_t). Set U_t = -0.20*sign(I_t)*clip((abs(I_t)-0.005)/0.015, 0, 1), using zero if either open is missing or nonpositive. Keep F_t = -0.25 when $days_to_month_end == 1 and zero otherwise. Set W_t = +0.20 if the date of t is Friday and zero otherwise. The position decided at close t is clip(-0.5*T_t/0.015 + 0.5*M_t + U_t + F_t + W_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.753, "sharpe_before_costs": 0.865, "sharpe_if_traded_next_open_to_close": 0.575, "return_per_year": 0.0864, "volatility_per_year": 0.1147, "max_drawdown": -0.139, "position_traded_per_year": 64.5, "average_absolute_position": 0.272, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": -0.055, "share_of_resamples_better": 0.149, "sharpe_difference_first_half": -0.059, "sharpe_difference_second_half": -0.051, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 99%
Share of days on which the position differs: 20%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "Positions combine modeled institutional rebalancing, intraday relative-return reversal, and a month-end tilt with a Friday equity overweight that seeks compensation for bearing weekend gap risk relative to Treasuries.",
 "change_type": "new idea",
 "concerns": "The overlay keys off Fridays, so it misses the last trading close before a Friday holiday; the next-close return also includes the reopening session, not just the closure.",
 "reasons": "The code preserves the incumbent signals and adds the stated 0.20 Friday tilt before clipping. Weekend closure limits investors\u2019 ability to adjust exposure, giving the tilt a plausible economic rationale without establishing that the premium exists."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The code preserves the incumbent signals and adds the stated 0.20 Friday tilt before clipping. Weekend closure limits investors’ ability to adjust exposure, giving the tilt a plausible economic rationale without establishing that the premium exists.

## Code change

```diff
--- previous best
+++ new
@@ -52,8 +52,9 @@
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
+    weekend_overlay = 0.20 * (stock_returns.index.dayofweek == 4)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + weekend_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
```
