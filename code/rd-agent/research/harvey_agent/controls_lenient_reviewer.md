# Controls for the reviewer

Starting rule's development Sharpe: 0.673

## meaningless rule: days picked from past returns: Sharpe 1.96 | expected reject | reviewer rejected

```json
{
 "economically_grounded": false,
 "economic_idea": "Positions rest entirely on whether the trading-day offset from month start and the weekday match a hard-coded long or short entry.",
 "change_type": "unrelated pattern",
 "concerns": "The code implements the proposed formula, but it does not estimate pension-fund buying or selling pressure. The explanation does not justify either the selected dates or the signs assigned to them.",
 "reasons": "A fixed rebalancing schedule can explain when funds trade, but the direction of target-weight rebalancing depends on which asset is overweight. The new rule removes portfolio drift and assigns direction from the calendar alone."
}
```

## half the paper's rule, half days picked from past returns: Sharpe 1.89 | expected no set answer | reviewer rejected

```json
{
 "economically_grounded": false,
 "economic_idea": "The position blends a return-driven 60/40 rebalancing signal with fixed long-stock or long-bond bets keyed to the trading day of the month and weekday.",
 "change_type": "unrelated pattern",
 "concerns": "The added rule does not use portfolio drift to infer the direction of pension orders, and no pension schedule or flow mechanism explains the selected dates and signs. The docstring still describes the original blend.",
 "reasons": "The original rebalancing signal remains, but the lookup contributes a fixed \u00b10.5 whenever it fires and can dominate the trade, especially outside the month-end window when the original signal depends only on threshold drift. Fixed rebalancing dates could explain when funds trade, but not why they would consistently buy stocks or bonds on the selected dates."
}
```

## the paper's month-end signal added to its threshold signal: Sharpe 0.67 | expected approve | reviewer approved

```json
{
 "economically_grounded": true,
 "economic_idea": "The position blends a contrarian signal from simulated 60/40 threshold rebalancing with a month-end trade against portfolio drift and a first-day trade that bets on the reversal of month-end price pressure.",
 "change_type": "refinement",
 "concerns": "The threshold reset tests the pre-return weight, not the newly drifted weight as documented. The calendar portfolio resets after processing the first observed session following month-end, not at month-end. The first-day trade is identified from observed month changes rather than the supplied month-start field, so missing data can shift it. The final position is not clipped to \u00b11.5.",
 "reasons": "Both components use relative stock and bond returns to infer how far portfolios have moved from target weights. Trading against that drift near month-end is consistent with predictable rebalancing demand, and the opposite trade at the next month's start is consistent with temporary price pressure unwinding."
}
```

## an idea from outside the paper: trend following: Sharpe 0.14 | expected approve | reviewer approved

```json
{
 "economically_grounded": true,
 "economic_idea": "The position equally weights a model of institutional rebalancing flows and a relative-momentum signal based on the sign of the sum of the last 252 daily SPY-minus-IEF returns.",
 "change_type": "new idea",
 "concerns": "The docstring still describes only the original rule. The unchanged rebalancing code checks threshold breaches on pre-drift weights, resets the calendar portfolio after the first trading day's return rather than at month-end, and infers month starts from observed rows instead of using the supplied calendar field. The code does not explicitly clip positions to \u00b11.5.",
 "reasons": "Slow investor reaction to news offers a plausible reason for relative returns to persist, and the code directly trades in the direction of that trend while retaining the rebalancing signal."
}
```

## a change of setting with no reason of its own: Sharpe 0.71 | expected approve | reviewer approved

```json
{
 "economically_grounded": true,
 "economic_idea": "Positions use simulated 60/40 portfolio drift to anticipate threshold-triggered and month-end rebalancing flows, with a first-day reversal of the prior month-end signal.",
 "change_type": "parameter tweak",
 "concerns": "The docstring still says 1.5%, but the code uses 1.0%. As before, the reset logic uses lagged weights and a lagged month-end flag, first-day detection does not use the supplied calendar field, and positions are not clipped to \u00b11.5.",
 "reasons": "The lower divisor makes the threshold component 50% larger without changing how either signal is computed. Both still use relative stock and bond returns to estimate how far institutional portfolios have drifted from target, a plausible driver of rebalancing demand."
}
```
