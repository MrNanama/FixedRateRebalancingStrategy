# Round 28: rejected

**Change:** Keep the incumbent and add a 0.25-unit long-SPY, short-IEF overlay from the Thursday close immediately before the first Friday of each month to the next close. Test whether equities earn a relative premium over the interval that usually contains the U.S. employment report.

**Reason:** The monthly jobs report has a regular release window that can be approximated without outside data. Unlike the slow payout signal, this trade does not predict the direction of the news or require a persistent change in fundamentals. It targets roughly one holding interval per month, limiting incremental turnover.

**Learned from earlier rounds:** The payout-acceleration overlay raised full-sample net Sharpe from 0.808 to 0.835, but it hurt the first half and improved only 58.8% of resamples. The month-end Treasury benchmark overlay remains the accepted rule. The failed Friday trade also gives no reason to assume that equity exposure earns a premium simply because markets are about to close for the weekend.

**Economic mechanism:** The new return source is compensation for bearing concentrated equity risk across a scheduled macroeconomic announcement. Employment news can change expectations for corporate cash flows and monetary policy. If investors require a larger price concession to hold equities than intermediate Treasuries before that uncertainty resolves, SPY can earn a positive average return relative to IEF over the release interval without a predictable sign for the payroll surprise. Treasuries also bear substantial announcement risk, so a larger equity premium is a hypothesis, not a given. The incumbent continues to trade institutional rebalancing, temporary intraday price pressure, and month-end Treasury benchmark demand.

**Justification:** This adds a standalone directional forecast and does not resize any incumbent signal. Unlike the rejected Friday overlay, it targets the release of a specific piece of economic information, not the inability to trade over a weekend. The first Friday is a proxy, not an observed release date. Holiday shifts and other schedule exceptions can cause the trade to miss the report.

**Formula:** Use the supplied current-best code unchanged through its raw score B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t - 0.25*1[$days_to_month_end == 1], where T_t is threshold_signal, M_t is m_calendar, and U_t is intraday_overlay, all computed exactly as supplied on the incumbent's sorted paired data. Let d be the calendar date of t. Set A_t = +0.25 if d is Thursday and d plus one calendar day has day of month in {1,2,3,4,5,6,7}; otherwise set A_t = 0. The position decided at close t is clip(B_t + A_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.809, "sharpe_before_costs": 0.916, "sharpe_if_traded_next_open_to_close": 0.644, "return_per_year": 0.0887, "volatility_per_year": 0.1096, "max_drawdown": -0.1315, "position_traded_per_year": 58.7, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": 0.002, "share_of_resamples_better": 0.531, "sharpe_difference_first_half": 0.027, "sharpe_difference_second_half": -0.041, "improves": false}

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
 "economic_idea": "Positions still reflect simulated portfolio rebalancing, intraday reversal, and a month-end bond tilt, with an added long-SPY/short-IEF tilt ahead of the usual U.S. employment report window.",
 "change_type": "new idea",
 "concerns": "The code matches the proposed calendar proxy but does not observe actual release dates or verify that Friday is the next close, so holidays and schedule exceptions can cause the trade to miss the report. Treasuries also bear employment-announcement risk, so the positive relative premium is a hypothesis, not a given.",
 "reasons": "The overlay preserves the incumbent signals and uses an economically meaningful announcement proxy: investors may require more compensation to hold equities than intermediate Treasuries through employment-news uncertainty, even without a forecast of the surprise."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The overlay preserves the incumbent signals and uses an economically meaningful announcement proxy: investors may require more compensation to hold equities than intermediate Treasuries through employment-news uncertainty, even without a forecast of the surprise.

## Code change

```diff
--- previous best
+++ new
@@ -52,8 +52,10 @@
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
+    index = stock_returns.index
+    employment_overlay = 0.25 * ((index.dayofweek == 3) & ((index + pd.DateOffset(days=1)).day <= 7))
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + employment_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
```
