# Polluted history, negative example: the pollution is real but not the limit (stockouts)

*One worked example of level, not a rule. Your data and errors will differ.*
**Kind of case:** the fact is not demand. **Outcome:** partly confirmed, much smaller than predicted.
Positive counterpart: `polluted-history-positive.md`. Lesson here: proving the history is polluted is not the end; the pollution was real and still not what limited the forecast.
Code: not published yet (study `01-polluted-history`).

**Data.** FreshRetailNet-50K: daily sales of fresh products, 4,000 random store-product series, 97 days. The data also marks the hours a product was out of stock. That mark is used **only to check** findings (shown as **[flag]**); every finding is first made from sales alone, because most data has no such mark.

## 1. Forecast vs fact
One global LightGBM model predicting each of the next 7 days. Inputs: last 7 days, same weekday two weeks back, 7/14/28-day means, 14-day median and spread, weekday, holiday, the planned discount and promotion, category. Origins 7 days apart: 4 for discovery (May), 4 held out (June).

| 8 origins, WAPE (sum of |errors| / sum of sales) | |
|---|---|
| seasonal naive | 0.419 |
| 7-day mean | 0.363 |
| **LightGBM baseline** | **0.329** |

## 2. Read the worst cases one by one
- Steady at about 20 a day; the first forecast day sells 1.1, then 22–34 again.
- Steady at about 20; day 4 sells 3.2, other days normal.
- History 3, 6, 3, then a jump to about 18. Forecast 14, actuals 12–25: the low days pulled the 28-day mean down.
- Level about 6, then five days at 0–0.9; forecast 5–7.
- Fourteen days of zeros, then 1.3–2.0 a day; forecast stays at 0.2–0.3.
- Level about 21 with one dip to 15 the week before; under-forecast by 31 over the week.

The same thing from two sides: a sudden collapse in the actual gives a large over-forecast that day, and a collapse in *recent history* is followed by an under-forecast once sales return. The collapses are in no column the model has.

## 3. A clear zone and its data check
A **dip day** is a day with sales below 0.3 × the series' own median over the previous 28 days (0.3 is this example's choice). Discovery origins, day level:

| target days | rows | share of error | WAPE | bias |
|---|---|---|---|---|
| target day itself is a dip | 6.5% | 12.6% | 7.8 | +777% |
| **zone: normal target, ≥1 dip in last 7 days** | 27.9% | 24.1% | 0.35 | **−7%** |
| normal target, clean last 7 days | 65.6% | 63.4% | 0.27 | −2% |

**Zone:** *we under-forecast normal days by about 7% (11% with two or more dips) when the last week of history holds a dip day: 28% of days, 24% of error, and over half of the net under-forecast on normal days.*

- **Lift / not volume.** Raw lift is below 1 because dips cluster in small series. Scaled error is 1.3× higher, and inside each volume quarter zone bias is −6% to −9% against 0% to −5%.
- **Stable.** At trajectory level, zone WAPE is 0.42–0.47 against 0.28–0.32 at every origin. *Hygiene note: this per-origin check included the held-out origins' baseline errors; the discovery origins alone show the same gap.*
- **Placebo.** A random 31% of trajectories: 0.326–0.339 vs 0.322–0.328, no gap. The real zone: 0.434 vs 0.295.
- **[flag]** 54% of dip days had ≥8 stockout hours, against 16% of all days. Dips catch only 24% of heavy-stockout days: most stockouts are partial and leave no visible dip.

*Vague version:* "low-volume series are forecast worse (WAPE 0.42 vs 0.32)". True, but with no direction and no mechanism it only suggests tuning for small series. The zone says which history misleads the model and which way.

## 4. What kind of case this is
The fact is not demand: sales were capped by the shelf, and the lags read the cap as low demand. On the target side, 7% of days are censored facts no demand forecast should hit. On the input side, poisoned lags cause the zone's under-forecast.

Competing explanations, checked:
- **The dips are real demand drops.** Then demand would stay low. Instead zone actuals come back to 1.20× the pre-dip median while the forecast reaches only 1.11×.
- **[flag]** Dips with stockouts are followed by −12.3% bias, dips without by +0.7%. The zone is a mix; only its stockout half is the problem.
- **A flag-free separation.** A dip is "early-stop" if its hourly sales end while at least 30% of the usual daily sales were still to come (30% is this example's choice). **[flag]** 62% of early-stop dips are heavy stockouts against 26% of others; bias after them is −8.8% vs −2.4%.

## 5. The tempting tuning fix
Multiply forecasts by 1.078 (fitted on the discovery zone) whenever the last 7 days contain a dip. It moves the level but tells the model nothing about *which* lags are false or what the true level was.

## 6. Hypothesis with new knowledge
The model does not know that some history days are censored. Forms:
- **A.** Repair dip days in history with the trailing 28-day median.
- **B.** A plus a dip view as inputs (dips in last 7 days, yesterday a dip, days since last dip).
- **C.** B with early-stop dips only (hourly shape, no flag).
- **D [flag].** Rebuild each day from the hours in stock, inputs only.
- **E [flag].** D for inputs **and** as the training target.

## 7. Prediction before the test
Zone bias moves from −7% toward −2%, zone WAPE drops by 0.02–0.03, nothing changes outside. *(Stated in the text; no timestamped prediction file was saved.)*

## 8. Held-out test
WAPE on held-out origins. The **[flag]** columns use only fully in-stock days, where sales equal demand: the honest check for a repair.

| model | all | zone | outside | zone, in stock [flag] | outside, in stock [flag] | zone bias |
|---|---|---|---|---|---|---|
| baseline | 0.3300 | 0.3546 | 0.2683 | 0.3561 | 0.2704 | −11.6% |
| tuning ×1.078 | 0.3313 | 0.3521 | 0.2683 | 0.3550 | 0.2704 | −4.7% |
| A repair | 0.3339 | 0.3515 | 0.2704 | 0.3535 | 0.2718 | −4.7% |
| B repair + dip view | 0.3296 | **0.3497** | 0.2684 | **0.3505** | 0.2700 | −9.9% |
| C early-stop + view | **0.3293** | 0.3503 | **0.2680** | 0.3514 | 0.2699 | −10.2% |
| D [flag] hourly, inputs | 0.3383 | 0.3426 | 0.2798 | 0.3383 | 0.2824 | −7.2% |
| E [flag] hourly, inputs + target | 0.4008 | 0.3832 | 0.3326 | 0.3688 | 0.3088 | +14.9% |

- **The prediction largely failed.** B and C beat the baseline in the zone at all 4 held-out origins (the tuning fix at 2 of 4), but the gain is 0.005 WAPE, not 0.02–0.03.
- **A and the tuning fix move bias, not accuracy.** They lift the whole mixed zone, including dips that needed no fix.
- **D trades error** between zone and outside. **E is rejected outright:** it forecasts 13% too high even on fully in-stock days, so the reconstruction overshoots demand.
- The input pollution is real but small; most likely the median and 28-day mean already absorb much of it (not tested). The larger censored part is the *target*, and it needs a different decision: score on clean days, or forecast stockout risk separately.

## 9. What transfers
- **The signal:** an over-forecast on a day of sudden collapse, mirrored by under-forecasts after collapses or zero runs in recent history. Check whether low days are followed by a rebound: a rebound means a capped fact, not a demand change.
- Shape alone mixes censored days with real lows; a second view (here, sales stopping early within the day) separates them.
- Judge any repair of the fact only on cases where the fact is known to be clean. A repair that looks fine against raw sales can still overshoot true demand.
