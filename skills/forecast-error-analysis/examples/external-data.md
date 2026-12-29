# External data: external data, and whether you would have it at forecast time

*One worked example of level, not a rule. Your data and errors will differ.*
**Kind of case:** missing external information; the question is what is available at forecast time. **Outcome:** confirmed under an assumed forecast skill.
Code: not published yet (study `06-external-data-availability`).

**Data.** Daily electricity load for France (mean of hourly values, GW), 2015–2019, from Open Power System Data, and the daily population-weighted temperature (reanalysis, same source). Forecast each of the next 1–14 days from each daily origin.

## 1. Forecast vs fact
LightGBM. Target: the target-day load divided by the mean load of the 7 days up to the origin. Features: last 7 daily loads (as ratios), 7/28-day trend, horizon, weekday, season (sine/cosine of day of year), public holidays, Christmas-week and mid-August flags. **No weather.** Retrained every quarter on rows whose target date falls before that quarter. 2016–2018 origins for discovery, 2019 held out.

| 2016–2019 origins | MAPE |
|---|---|
| seasonal naive | 7.06% |
| baseline | 5.56% (3.99% at h=1, 6.28% at h=14) |
| grid operator's day-ahead forecast, h=1 (uses weather forecasts) | 1.00% |

The operator's number shows how far weather can take a forecast.

## 2. Read the worst cases one by one
`dT` = target-day temperature minus the origin week's mean temperature.
- Origin after a late-February cold wave: over by 12–35% every day; the next days were 6–12 °C warmer.
- After a cold spell: over by 5–29%, growing with horizon; dT +5 to +10.
- Two cases under by 5–23%; dT −3 to −7 (mild week, then a drop).
- Four more over-forecasts with dT +3 to +9; two under-forecasts with dT −2 to −7.
- One under by about 20% with dT ≈ 0: not weather; the origin window was low-load Christmas week.
- One over with dT ≈ 0: unexplained.

Most cases share a pattern: **the error has the sign of the temperature change after the origin, and grows with the horizon.**

## 3. A clear zone and its data check
**We forecast daily load badly when the target day's temperature differs from the origin week's mean by more than 4 °C, in the direction of the change: over-forecast when it gets warmer, under when it gets colder, by 6.9% on average. 25% of cases, 40% of the absolute error.** The 4 °C is this example's choice.

| check (discovery 2016–18) | share of cases | share of abs. error | lift |
|---|---|---|---|
| all (MAPE 8.96 in zone vs 4.69 outside) | 24.8% | 39.9% | 1.61 |
| 2016 / 2017 / 2018 | 21 / 24 / 29% | 34 / 36 / 50% | 1.58 / 1.47 / 1.74 |
| without Christmas-window origins | 24.7% | 40.7% | 1.65 |
| h 1–4 / 5–9 / 10–14 | 18 / 26 / 29% | 29 / 41 / 45% | 1.66 / 1.56 / 1.56 |
| random split of same size (200 draws) | | | mean 1.00, max 1.03 |

- **Not volume:** the metric is already a percentage.
- **Dose response:** signed error rises steadily with dT: −9.3% for dT ≤ −6, −1.1% for dT in (−2, 0], +12.2% for dT > 6; about 1.2% per °C.

*Vague version:* "the model is bad in winter" (41% of cases, 68% of error, lift 1.63). True, but it names no cause and hides that the bias changes sign inside winter, so it points to the wrong fix (step 5).

## 4. What kind of case this is
The origin loads already contain the origin week's temperature. What they cannot contain is the **change** after the origin. That is external information, and the real question is: **is it available at forecast time?**

Competing explanations, checked:
- **Holiday-contaminated origin windows.** Removing Christmas-window origins leaves lift at 1.65.
- **The zone is just the long horizons** (dT grows with horizon). Lift holds within each horizon bucket (1.56–1.66).

## 5. The tempting tuning fix
A bias factor per target month × horizon, learned from discovery residuals. It shifts the average and adds no information. It cannot help here: inside a month the bias is positive after warm-ups and negative after cold snaps.

## 6. Hypothesis with new knowledge
Give the model the target-day temperature in a form it could have at forecast time. Three sources, most to least honest:
1. **Origin-week temperatures only** (known for certain): latest day, 7-day mean, their anomalies against climatology, and the target day's climatology.
2. **Temperature as forecast at issue time.** The archive of past weather forecasts was unreachable (request limit), so this is **simulated**: the realised anomaly scaled by ρ(h) = 1 − h/15 plus noise, so its correlation with truth is 0.93 at day 1 and 0.07 at day 14. **This skill curve is an assumption, not a measurement**, and the result below for this source is only as good as that assumption.
3. **Realised temperature:** an oracle that would leak the future in production. Only an upper bound.

Alternative forms: raw temperature; the **change** against the origin week; heating degree days (how far temperature falls below a comfort base; base 15 °C is this example's choice).

**Heavier sources are hypotheses too.** Archived weather-model forecasts, ensemble spreads, statistics on heating equipment: large downloads, but a run that takes hours can afford them, and they would replace the assumed skill curve with a measured one. Not downloaded here.

## 7. Prediction before the test
Saved before the run (`PREDICTION_before_test.txt`): the oracle roughly halves zone MAPE; origin temperatures recover under 10% of that gain; the simulated forecast recovers most of it at h=1–4 and under 20% at h=10–14; the bias factor does nothing in the zone.

## 8. Held-out test (2019 origins; 5,005 cases, 21% in the zone)

| variant (MAPE %) | all | zone | outside | zone h1–4 | zone h5–9 | zone h10–14 |
|---|---|---|---|---|---|---|
| no weather (baseline) | 4.98 | 7.11 | 4.41 | 5.34 | 7.13 | 7.99 |
| tuning: month × horizon factor | 5.09 | 6.94 | 4.59 | 5.50 | 7.13 | 7.50 |
| origin temperatures only | 4.52 | 6.56 | 3.97 | 5.27 | 6.42 | 7.33 |
| simulated forecast, raw temp | 4.18 | 5.96 | 3.70 | 4.00 | 5.64 | 7.23 |
| **simulated forecast + change vs origin** | **4.11** | **5.69** | **3.68** | **3.68** | **5.25** | **7.09** |
| simulated forecast, degree days | 4.13 | 5.76 | 3.68 | 3.99 | 5.38 | 6.97 |
| oracle, realised temp | 2.40 | 2.71 | 2.32 | 1.83 | 2.41 | 3.41 |
| oracle + change | 2.31 | 2.54 | 2.25 | 1.75 | 2.28 | 3.16 |

Share of the realised-oracle zone gain (7.11 → 2.71, 4.40 points) recovered: origin temperatures 2% / 15% / 14% (h1–4 / 5–9 / 10–14; 13% whole zone); simulated forecast 47% / 40% / 20% (32% whole zone).

- **Confirmed in its honest form, under the assumed skill curve.** Temperature as it might be forecast cuts zone MAPE 7.11 → 5.69 and overall 4.98 → 4.11; outside also drops (4.41 → 3.68). The origin-temperature result (4.52 overall) needs no assumption and is the floor of what is reachable.
- **The oracle's 7.11 → 2.71 is explanatory power, not forecasting power:** about two thirds of it cannot be had at forecast time.
- The "change vs origin week" form beats raw temperature; degree days about equal.
- The tuning factor did almost nothing in the zone and made overall error worse.
- **Misses against the prediction:** the oracle did more than halve the zone error; origin temperatures recovered 13%, not under 10%.

## 9. What transfers
- **The signal:** the error's sign follows the *change* in an outside driver after the origin, and its size grows with the horizon. That means missing external information, not a badly tuned model.
- **Decompose any gain** into realised (oracle), as-forecast, and known-at-origin versions, horizon by horizon. Report only what is reachable at issue time.
- An oracle that looks spectacular in a backtest measures how much the driver explains, not how much it can forecast.
