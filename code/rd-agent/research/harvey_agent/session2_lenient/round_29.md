# Round 29: rejected

**Change:** Keep the incumbent and add a one-session long-SPY, short-IEF overlay at the close of a confirmed SPY ex-dividend session. Test whether SPY rebounds relative to IEF after dividend-capture investors unwind their positions.

**Reason:** The supplied adjustment factor can identify an ex-dividend event once it has occurred. That lets the rule trade after the event without guessing the ex-date, forecasting payout growth, or mistaking the mechanical dividend adjustment for a loss.

**Learned from earlier rounds:** The employment-report proxy barely changed net Sharpe and hurt in the second half. The accepted month-end Treasury trade shows that a calendar deadline can be useful, but the failed auction and payroll proxies argue for testing an observable event rather than another inferred date.

**Economic mechanism:** The new return source is the reversal of temporary selling by investors who bought SPY to qualify for its distribution. Once SPY trades ex-dividend, those investors can sell without giving up the payment. If their exits depress SPY through the ex-date close, and the selling then subsides, SPY can recover relative to IEF by the next close. The trade seeks that recovery, not the dividend itself. The incumbent still trades portfolio rebalancing, intraday price pressure, and month-end Treasury benchmark demand.

**Justification:** This adds a directional forecast independent of the sign of recent returns. Unlike the rejected payout-growth and Treasury carry overlays, it does not use distributions to predict fundamentals or future income; it uses an observed event to time the potential unwind of a short-lived flow. A factor change identifies a likely distribution, not the presence of dividend-capture selling. If exits are too small or their price impact disappears before the ex-date close, there is no edge to trade.

**Formula:** Run the supplied current-best code unchanged through its raw, unclipped score B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t - 0.25*1[$days_to_month_end == 1], where T_t, M_t, and U_t are the supplied threshold_signal, m_calendar, and intraday_overlay. On the same sorted paired-close index, let f_t be SPY's $factor, under the supplied convention that adjusted close equals unadjusted close times factor. Using only the factor change effective by close t, compute a_t = 1 - f_{t-1}/f_t, where t-1 is the previous paired-close observation. Set H_t = +0.40 if 0.000001 < a_t <= 0.02, and zero otherwise. If either factor is missing, nonfinite, or nonpositive, set H_t = 0. The position decided at close t is clip(B_t + H_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.81, "sharpe_before_costs": 0.916, "sharpe_if_traded_next_open_to_close": 0.625, "return_per_year": 0.0893, "volatility_per_year": 0.1103, "max_drawdown": -0.1271, "position_traded_per_year": 58.8, "average_absolute_position": 0.277, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": 0.002, "share_of_resamples_better": 0.501, "sharpe_difference_first_half": -0.005, "sharpe_difference_second_half": 0.014, "improves": false}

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
 "economic_idea": "Positions still reflect modeled portfolio rebalancing, reversal after large intraday stock\u2013bond moves, and a month-end bond tilt, with a one-session tilt toward SPY after a likely ex-dividend event to capture a possible rebound from temporary selling.",
 "change_type": "new idea",
 "concerns": "The factor change flags a likely distribution, not a confirmed ex-dividend session or evidence of dividend-capture selling. If paired closes are missing, the change can span multiple sessions and flag the event late. Any selling pressure may also unwind before the position is entered at the close.",
 "reasons": "The incumbent signals are unchanged, and the code adds 0.40 before clipping only on a qualifying SPY factor increase. A rebound after temporary selling subsides is a plausible economic mechanism, even though neither the selling nor the rebound is verified."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The incumbent signals are unchanged, and the code adds 0.40 before clipping only on a qualifying SPY factor increase. A rebound after temporary selling subsides is a plausible economic mechanism, even though neither the selling nor the rebound is verified.

## Code change

```diff
--- previous best
+++ new
@@ -34,7 +34,7 @@
     return pd.Series(signal, index=stock_returns.index)
 
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             dividend_overlay, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -53,7 +53,7 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + dividend_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -62,7 +62,14 @@
         close = data['$close'].unstack('instrument').reindex(columns=['SPY', 'IEF']).sort_index().astype(float).dropna()
         returns = close.pct_change(fill_method=None).dropna()
         if not returns.empty:
-            spy = data.xs('SPY', level='instrument').reindex(returns.index)
+            spy_data = data.xs('SPY', level='instrument')
+            spy = spy_data.reindex(returns.index)
+            factor = spy_data['$factor'].reindex(close.index).astype(float)
+            factor = factor.where(np.isfinite(factor) & (factor > 0.0))
+            adjustment = 1.0 - factor.shift(1) / factor
+            ex_dividend = (adjustment > 0.000001) & (adjustment <= 0.02)
+            dividend_overlay = (0.40 * ex_dividend).reindex(returns.index)
+
             # Use the adjusted OHLC open directly, without applying $factor a second time.
             opens = data['$open'].unstack('instrument').reindex(index=returns.index, columns=close.columns).astype(float)
             log_moves = np.log(close.reindex(returns.index) / opens.where(opens > 0.0))
@@ -70,7 +77,7 @@
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, dividend_overlay)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
