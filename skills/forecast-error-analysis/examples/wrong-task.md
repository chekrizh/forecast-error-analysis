# Wrong task: the model solves the wrong task (intermittent demand)

*One worked example of level, not a rule. Your data and errors will differ.*
**Kind of case:** the model answers a different question than the decision needs. **Outcome:** confirmed.
Code: not published yet (study `02-wrong-task-zeros`).

**Data.** M5 (Walmart), one store, 1,200 random items, daily units. Half the items sell on fewer than 4 days in 10. Forecast 28 days ahead from 8 rolling origins: 4 for discovery, 4 held out.

## 1. Forecast vs fact
Global LightGBM with features known at the origin (means over 7/28/91/182 days, zero shares, mean size on sale days, days since last sale, same-weekday mean), the target day's calendar and the horizon. The metric in use was **daily WAPE** (sum of |error| / sum of sales), so the L1 (absolute) loss was chosen because it won on discovery: 70.5% vs 78.5% for L2. A reasonable choice for the stated metric, which is the point.

## 2. Read the worst cases one by one
15 worst trajectories by absolute 28-day total error:
- One item sells about 58 a day, then nothing for 28 days: off the shelf. Forecast 571.
- Several items: zero for 3 days, then 15–90 a day. They came back after a gap; forecast 0.1–3 a day.
- Smooth sellers whose level was over-forecast by 30–140%.
- Lumpy sellers. One sold 2, 4, 5, 42, 11, ... with 11 zero days, and **the forecast was 0.0–0.1 every day**. A hobby item with spikes of 73 and 40 was forecast flat at about 5.

Ranked by error scaled to past volume, all top 20 were "returning after a gap", and 18 had a forecast of exactly 0. Two stories: availability breaks (the fact is not demand, checked below), and a quieter one: **on items that sell in bursts, the forecast sits flat near zero although the item clearly sells.**

## 3. A clear zone and its data check
**We under-forecast the 28-day total of intermittent items (more than 60% zero days in the 91 days before the origin) by about 84%. They are 49% of trajectories and 15% of volume, but 36% of all units short.** The 60% cut-off is this example's choice, read off a zero-share table.

| check (discovery, L1) | zone | outside |
|---|---|---|
| 28-day bias | −83.9% | −19.7% |
| median |error| / expected 28-day volume | 0.81 | 0.30 |
| share of units short ÷ share of volume | **2.45** | — |
| placebo: random split of same size (200 draws, 5–95%) | 0.95–1.04 | — |

- **Stable:** zone bias −75.5, −87.4, −85.9, −87.6% across discovery origins.
- **Not volume:** in raw absolute error the zone is only 31% of error (lift 0.65), because the items are small. The scaled error and the shortfall relative to volume show it.
- **Signature:** 22% of zone days have a sale, but **96% of forecasts are below 0.5**. On sale days the residual is −1.65 against a mean sale size of 1.84. The forecast is the median, and the median of a mostly-zero day is 0.

*Vague version:* "the model is weak on slow movers." No direction, size or condition. It invites "add more features for slow movers", which is the wrong move.

## 4. What kind of case this is
**Wrong task.** An L1 loss estimates the median. On a day with a 78% chance of zero the median is 0, and a sum of medians is not the total. The model does exactly what the loss asks.

Competing explanations, checked:
- *Availability breaks.* 44% of zone trajectories hold a run of ≥28 zero days. Without them, zone bias is **−92.8%**, worse. Not the main cause.
- *Missing knowledge.* Same features, same rows, L2 loss: zone bias **+3.1%**. The information is in the features; the question asked of them is wrong.

## 5. The tempting tuning fix
Multiply the zone's L1 forecast by the discovery ratio fact/forecast, **6.2**. It rescales the output without changing what is estimated. Most zone forecasts are about 0, and 6.2 × 0 = 0, so the few non-zero forecasts get inflated instead.

Note that "switch the loss to L2" can also look like a parameter. A parameter search would not find it here if it scores on daily WAPE, where L1 wins. The knowledge is not the loss: it is that **the decision needs the expected total over the replenishment window**, so that is what to evaluate.

## 6. Hypothesis with new knowledge
Give the model the right question, as a target reformulation:
- **A.** A loss that estimates the mean: Tweedie (for counts with many zeros) or plain L2.
- **B.** A hurdle split: P(sale) × E(size | sale), a classifier plus a regressor on sale days.
- **C.** Forecast the 28-day sum directly; keep L1, since a 28-day sum is rarely 0.
- (Not tested: a high quantile of the 28-day total, if stock is set by service level.)

More generally, intermittent demand mixes processes (whether a sale happens and how big it is). When residuals are bimodal, splitting the target by process is often the missing knowledge.

## 7. Prediction before the test
Zone 28-day WAPE falls by about 25 points (as L2 did on discovery, 86.6 → 61.1). Zone bias ends within ±10%. Outside does not get worse. **Daily WAPE will get worse by several points**, and that is expected. *(Stated in the text; no timestamped prediction file was saved.)*

## 8. Held-out test

| model | daily WAPE | 28d all | 28d zone | 28d outside | bias zone | bias outside |
|---|---|---|---|---|---|---|
| all zeros | 100.0 | 100.0 | 100.0 | 100.0 | −100 | −100 |
| **L1 baseline** | **66.6** | 38.7 | 81.4 | 30.5 | −79.8 | −21.5 |
| L1 × 6.2 in zone (tuning) | 77.4 | 48.4 | 142.0 | 30.5 | +25.0 | −21.5 |
| L2 | 72.6 | 26.5 | 46.2 | 22.7 | −6.2 | −1.3 |
| A. Tweedie | 71.5 | 25.8 | 44.3 | 22.2 | −10.0 | −2.2 |
| B. Hurdle | 71.9 | **25.6** | 43.9 | 22.1 | −6.2 | −1.3 |
| C. 28-day total, L1 | 73.3 | 25.7 | **43.8** | 22.2 | −15.9 | −2.2 |

**Confirmed, by more than predicted.** Zone 28-day WAPE 81 → 44 (−37 points); outside also improved (30.5 → 22); daily WAPE got worse (66.6 → 72), as predicted. The multiplier made the zone worse (142%): it overshot the total and left zero forecasts at zero. Without availability breaks the result holds (93.3% baseline vs 35.5–37.7% for the new forms).

**The metric picks the winner.** On daily WAPE, L1 is best. On the 28-day total, the quantity behind an order, L1 is worst apart from all zeros. Most of the gain comes from estimating the *right quantity*; the specific form adds about 2 points more. Pick the form by what else you need (the hurdle gives P(sale); the cumulative model ties to lead time).

## 9. What transfers
Ask what decision the forecast feeds, and evaluate on that. The signals that pointed here: a forecast at almost exactly zero on items that do sell; bias of one sign that grows with the zero share; a model that wins the daily metric while losing the total. When a different loss on the same features removes the bias, the model lacks the right task, not knowledge, and a multiplier on top only hides it.
