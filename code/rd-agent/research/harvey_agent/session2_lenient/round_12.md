# Round 12: rejected

**Change:** Keep the incumbent and add a bounded trade in the direction of estimated risk-budget rebalancing. Short SPY against IEF when equity volatility has risen relative to Treasury volatility enough to lower the equity target weight of an inverse-volatility portfolio, and take the opposite position when that target rises.

**Reason:** The incumbent models investors whose target weights stay fixed. Risk-budget investors can change their target weights even when neither asset has outperformed. That gives the rule a distinct source of potential demand to anticipate, while a rolling signal and a dead zone limit turnover from small changes.

**Learned from earlier rounds:** The intraday reversal improved net Sharpe in both halves of the sample, but following opposite-signed opening gaps did not. The failed volatility-sizing and stock–bond correlation overlays also suggest that measuring risk is not enough: the next test should identify a specific trade that a change in risk could force.

**Economic mechanism:** The new return source is price pressure from investors who rebalance toward risk-based allocations. When stock volatility rises relative to Treasury volatility, an inverse-volatility allocator cuts its equity share and raises its Treasury share. Funds that execute in stages can leave some of that demand to reach the market after the signal close. The incumbent continues to trade fixed-weight rebalancing and temporary intraday order imbalances.

**Justification:** This is a signed forecast of trading demand, not a volatility multiplier or a bet that one asset will reverse a recent loss. The overlay follows the change in a modeled target, so it can be flat when volatility is high but stable and can call for equity selling after a volatile rally. The modeled weight is a proxy for the direction of aggregate trades, not a measure of actual fund flows.

**Formula:** Use the supplied incumbent code unchanged through its raw score B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t, before the final clip. T_t is the supplied threshold_signal with target 0.60 and deltas 0, 0.001, ..., 0.025. Compute C_t with the supplied calendar_signal and last_day = ($days_to_month_end == 0). On the first trading day of the month, M_t is the sign of the previous calendar month's C on its date with $days_to_month_end == 3, taking the maximum if multiple observations qualify and using zero if none qualify. On other days with $days_to_month_end from 0 through 4, M_t = clip(-C_t/0.005, -1, 1); otherwise M_t = 0. With I_t = log(SPY adjusted close / SPY adjusted open) - log(IEF adjusted close / IEF adjusted open), U_t = -0.20*sign(I_t)*clip((abs(I_t)-0.005)/0.015, 0, 1), or zero if either open is missing or nonpositive. For each fund i, use the incumbent's paired simple close-to-close returns r_i,t. Compute V_i,t as the exponentially weighted mean of r_i,t squared through t, with half-life 10 paired return observations, adjust=False, and min_periods=40. Set sigma_i,t = sqrt(V_i,t). The inverse-volatility equity target is W_t = sigma_IEF,t / (sigma_SPY,t + sigma_IEF,t); treat it as unavailable if either input is missing or the denominator is zero. Let d_t = W_t - W_{t-5}, with the lag measured in paired return observations. Set R_t = 0.20*sign(d_t)*clip((abs(d_t)-0.01)/0.04, 0, 1), or zero if d_t is unavailable. The position at close t is clip(B_t + R_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.783, "sharpe_before_costs": 0.884, "sharpe_if_traded_next_open_to_close": 0.626, "return_per_year": 0.0849, "volatility_per_year": 0.1084, "max_drawdown": -0.1158, "position_traded_per_year": 55.1, "average_absolute_position": 0.263, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the accepted rebalancing rule and add a bounded reversal trade against large SPY-versus-IEF moves from the open to the close. Do not fade the overnight portion of the day's move.: {"sharpe_difference": 0.019, "share_of_resamples_better": 0.686, "sharpe_difference_first_half": 0.082, "sharpe_difference_second_half": -0.1, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 65%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains fixed-weight rebalancing and intraday reversal signals and adds a bounded overlay that follows five-observation changes in a modeled inverse-volatility equity weight.",
 "change_type": "new idea",
 "concerns": "The code matches the proposed formula, but changes in the modeled weight are a proxy for demand, not observed flows; the effect on next-close returns depends on some rebalancing demand remaining after the signal close.",
 "reasons": "When estimated SPY volatility rises relative to IEF volatility, the modeled equity target falls and the overlay tilts the position short SPY and long IEF, consistent with the direction of risk-budget rebalancing."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): When estimated SPY volatility rises relative to IEF volatility, the modeled equity target falls and the overlay tilts the position short SPY and long IEF, consistent with the direction of risk-budget rebalancing.

## Code change

```diff
--- previous best
+++ new
@@ -51,7 +51,15 @@
     reversal = pd.Series(reference.reindex(month[first_day.to_numpy()] - 1).to_numpy(),
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
-    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay).clip(-1.5, 1.5)
+
+    returns = pd.DataFrame({'SPY': stock_returns, 'IEF': bond_returns})
+    variance = returns.pow(2).ewm(halflife=10, adjust=False, min_periods=40).mean()
+    sigma = np.sqrt(variance)
+    total_sigma = sigma['SPY'] + sigma['IEF']
+    equity_target = sigma['IEF'] / total_sigma.where(total_sigma != 0.0)
+    d = equity_target.diff(5)
+    risk_overlay = (0.20 * np.sign(d) * ((d.abs() - 0.01) / 0.04).clip(0.0, 1.0)).fillna(0.0)
+    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay + risk_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
```
