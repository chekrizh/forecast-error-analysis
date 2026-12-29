# Shift in time: right volume, wrong dates? (holiday pull-forward in food sales)

*One worked example of level, not a rule. Your data and errors will differ.*
**Kind of case:** volume falling on the wrong dates around events. **Outcome:** distance to the holiday confirmed, smaller than predicted (−5.5% in the zone); "pure redistribution" rejected.
Code: not published yet (study `08-shift-in-time`).

**Data.** M5 (Walmart), one state, FOODS, the 800 item-store series with the most sales in the last year (54% of the state's food volume). Daily sales 2011 to May 2016, a calendar of named events, and benefit-payment (SNAP) days, here days 1–10 of every month.

## 1. Forecast vs fact
Global LightGBM (Tweedie loss): lags of 28–364 days, rolling means, day of week, week of year, month, **the event name on that day**, the SNAP flag, item/store/department ids. All lags ≥ 28 days, so every day is forecast 28 days ahead. Refit each January on the previous two years. 2013–2014 for discovery; 2015–2016 held out.

## 2. Read the worst cases one by one

| case | what we see |
|---|---|
| top item, one store, Nov 2013 | 3 units sold vs a forecast of 213 for weeks: a stockout or delisting, the fact is not demand |
| same item, Aug–Sep 2013 | 600–760 a day vs 125–230: a jump the model cannot know about |
| all top 15 item cases | the same item in two stores; zeros and jumps; no date pattern |
| a store's FOODS total, whole months of 2013 | about 20% under every day: a level the trees cannot extrapolate to |
| same total, 3–4 Jul 2013 | 3,643 / 3,488 sold vs 2,046 / 2,121 forecast, on top of the level error |
| another store, Tue–Wed before Thanksgiving | 1,587 / 1,768 vs 857 / 844: about double |
| Easter Sunday, two years | over-forecast one year, under the next |

Item-level worst cases are about the fact. The store-level series repeatedly have their worst days **just before** a holiday. Item noise hides this, so the rest uses store × department daily totals.

## 3. A clear zone and its data check
Align the residual on the days around each holiday (as % of forecast, minus its own 29-day median so slow level errors do not hide the shape):

| discovery 2013–14 | day −2 | day −1 | day 0 | day +1 | day +2 |
|---|---|---|---|---|---|
| Thanksgiving | +22 | **+39** | +11 | −11 | −12 |
| Independence Day | +13 | **+41** | +18 | −2 | −8 |
| Valentine's Day | +10 | **+30** | 0 | −6 | −4 |
| New Year (day −1 = 31 Dec) | −6 | **+20** | −14 | −4 | +4 |
| Easter | +13 | **+17** | −2 | −11 | +2 |

**Zone:** *we under-forecast store-level food sales on the 1–3 days before major holidays (day −1 by 17–41%), and over-forecast slightly on the 1–3 days after.* Checks on days −3..+3 around 12 major holidays (Christmas Day excluded: stores closed, a different error):
- 21.8% of days, 26.3% of absolute error (lift 1.21); WAPE 0.182 in the zone vs 0.141 outside.
- **Stable:** 2013 0.208/0.165, 2014 0.152/0.117. *(Hygiene note: the original analysis also showed 2015–2016 baseline zone errors here, 0.149/0.127 and 0.159/0.134. They confirm the zone exists in the test years but were seen before the test; no model choice used them.)*
- **Placebo:** 1,000 random sets of 159 dates: median WAPE 0.150, 99th percentile 0.162. The zone's 0.182 is above all.
- **Scale:** at item level the zone is **invisible** (scaled error 0.744 vs 0.743). Item noise swamps a systematic effect that shows only in aggregates.

*Vague version:* "holidays are forecast badly" (day 0 WAPE 0.203 vs 0.148). True, but it points at the event day, which the model already flags, and says nothing about the days before and after, where the error is.

## 4. What kind of case this is
Main candidate: **the right volume on the wrong dates**: shoppers buy earlier, then less. If so, (a) the surge should be paid back within days, and (b) holiday weeks should cancel better than ordinary weeks.
- Payback: the median share of the pre-holiday surge given back on days +1..+7 is 0.51 (discovery). Partial.
- |sum of week's residuals| / sum of |daily residuals|: 0.68 in holiday weeks vs 0.55 in others. Holiday weeks do **not** cancel more.
- So **extra demand** is a competing explanation, and about half the surge stays: both are at work.
- **Benefit-payment timing**, another competitor: residuals aligned on the SNAP start stay within ±5%, inside placebo noise. The existing flag already explains it.

## 5. The tempting tuning fix
Multiply day −1 and day 0 of every holiday by 1.089, the mean discovery residual there. One knob: it does not know which holiday, how many days are left, or that a dip follows.

## 6. Hypothesis with new knowledge
The model knows *that* a day is a holiday, not *how far* a day is from one.
- **A. Representation:** days until the next major holiday and since the last (capped at 8, this example's choice), plus which holiday. Refit.
- **B. Conserved redistribution:** reshape days −3..+7 with a per-holiday profile from discovery, rescaled so the window total equals the baseline's. The pure "wrong dates" form.
- **C (reference, not a knowledge form).** The same profile without rescaling: a lookup table, close to tuning.
- **D (competing):** position in the benefit cycle. Refit.

## 7. Prediction before the test
Saved before the run (`PREDICTIONS_written_before_test.txt`): A cuts store-level zone WAPE by 10–15%, outside within ±1%; B recovers less than half of C's gain, because volume is not conserved; D no change (±0.5%).

## 8. Held-out test (2015–2016)
Change in WAPE against the baseline (store × department totals, and item level):

| variant | store all | store zone | store outside | item all |
|---|---|---|---|---|
| baseline (absolute WAPE) | 0.1343 | 0.1520 | 0.1291 | 0.5666 |
| same baseline, other seed (noise) | −0.1% | +0.1% | −0.2% | −0.8% |
| tuning ×1.089 | −0.1% | −0.2% | 0.0% | +0.1% |
| C free profile | +0.6% | +1.7% | +0.3% | +0.1% |
| B conserved profile | −0.1% | −0.5% | 0.0% | 0.0% |
| **A days to/since holiday** | **−2.1%** | **−5.5%** | **−0.9%** | −0.6% |
| D benefit-cycle position | −0.8% | −1.4% | −0.5% | −0.6% |

- **A confirmed, smaller than predicted:** −5.5% in the zone, not −10 to −15%. Both years improve (0.149 → 0.141, 0.159 → 0.149); outside does not worsen. Day −1 residual for Thanksgiving falls from +43% to +27%, for Independence Day from +34% to +19%. Part of the shape remains.
- **B rejected:** keeping the window's volume fixed gains nothing; the surge is not only moved demand. C, learned from two occurrences of each holiday, overfits.
- D gives a small gain outside the zone; it is not the explanation for this zone.
- Item-level differences are within seed noise: judge this kind of fix on aggregates.

## 9. What transfers
The signal: residuals of opposite sign on adjacent days, lined up on an event, visible when averaged across series and gone in single noisy series. Before building a "conserve and redistribute" fix, test conservation directly: is the surge paid back, do event weeks cancel more than ordinary weeks? Here it was half and half, so the knowledge that worked was the *distance to the event* as a feature, not a fixed reshuffle of volume. Where you can, measure a second seed of the baseline: it tells you which differences are noise. The same kind of calendar knowledge can come from outside the data: days since payday on a per-country calendar shifted off weekends and holidays, bonus-pay months, days to or since named events.
