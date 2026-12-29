# Relations between series, positive example: retail fuel follows wholesale

*One worked example of level, not a rule. Your data and errors will differ.*
**Kind of case:** a missing relation (a leading series and a spread). **Outcome:** confirmed, modest gain.
Negative counterpart: `relations-negative.md` (siblings carried no shared signal).
Code: not published yet (study `13-relations-positive`).

> **Hygiene.** The split was fixed by target date before any residual; `PREDICTION_retail.txt`
> was written before the held-out run. But this dataset was the **third** attempt, chosen after
> the first failed on held-out data (see the end of step 8). The pairing has an a-priori reason
> (documented delayed pass-through), but the leading series had been the first attempt's targets,
> and the margin's 52-week "usual level" is shorter than the first attempt's 5-year norm, a choice
> that may have been influenced by that failure. Treat the gain as real but not fully untouched.

**Data.** Weekly US retail prices of regular gasoline and diesel (government survey, every Monday) and the daily wholesale (spot) price of the same fuel at a major harbour, last close before each survey. Prices like these are hard to forecast from their own history: no-change is almost as good as anything. The knowledge sits in the link: retail is wholesale plus a margin, and it moves toward wholesale with a delay of a few weeks.

## 1. Forecast vs fact
Origins every 2 weeks, horizon 1–8 weeks. Discovery: targets up to 2016 (1,036 trajectories, one fuel at one origin). Held out: origins 2017–2026 (512). Refit each January. Metric: mean absolute log error, in % of price. Baseline **LGB_OWN**: LightGBM on the target's own past changes (1–52 weeks), distance from its 13- and 52-week averages, volatility, week of year. Discovery error: no change 4.41, LGB_OWN 4.20. It beats no-change at every horizon from week 2.

## 2. Read the worst cases one by one
- Gasoline, late Sep 2008: retail 3.63 → 1.89 $/gal, forecast 3.58. Wholesale had not fallen yet: the crash was not visible.
- Gasoline, mid-Oct 2008: wholesale had already fallen 137 → 83 $/bbl in 4 weeks; retail sat 22 points above its usual margin. Forecast 2.91, actual 1.70.
- Four more autumn-2008 cases, both fuels: wholesale already down, margin 19–25 points above usual.
- Gasoline, Dec 2014: wholesale falling for 4 weeks, margin +9; over-forecast by 19%.
- Diesel after the 2005 hurricanes: under-forecast by 16%.
- Gasoline, Mar 1999: wholesale flat; retail rose 24%. No visible cause.

**Pattern:** apart from crashes nobody could see, the big misses come when wholesale has *already* moved and retail has not caught up.

## 3. A clear zone and its data check
**"We forecast retail fuel prices badly when the retail margin over wholesale is far from its past-year average: the forecast misses the catch-up. High retail is over-forecast (bias −3.1%), low retail under-forecast (+2.3%). 20% of trajectories, 25% of the error."** Margin = log retail − log wholesale; "far" = at least 11.3 log points from its past-52-week mean, the top 20% of discovery (this example's choice).

| discovery | zone | outside |
|---|---|---|
| error, % | 5.24 | 3.94 |
| catch-up miss (bias toward the usual margin), % | +2.75 | +1.02 |

- **Lift** 1.25; with errors scaled by each series' recent volatility, still 1.22.
- **Stable:** catch-up miss inside/outside +2.8/+0.8, +1.6/+1.0, +3.6/+1.3, +3.0/+0.9 over four 5-year blocks; both fuels.
- **Placebo:** 2,000 random sets of 208 trajectories: max error share 0.242 (zone 0.250), max catch-up miss +2.46 (zone +2.75).

*Vague version:* "we forecast badly after big price moves". Similar lift (1.23), but bias −0.8 with no direction, and only 33% overlap with the zone. It says when errors are big, not which way or what is missing.

## 4. What kind of case this is
The model never sees the wholesale price. Competing explanations, checked on discovery at 4 weeks:
- **Wholesale keeps moving after the origin** (unknowable at forecast time). In the zone the later wholesale move goes slightly *against* the catch-up (−0.6%) while the residual goes with it (+2.9%). The miss is retail closing a gap that already existed.
- **It is only the series' own momentum.** Split by own 4-week change into thirds, the catch-up miss is larger in the zone in every third (3.1 vs 1.4, 3.7 vs 0.9, 1.5 vs 0.8).

## 5. The tempting tuning fix
- **DAMP:** shrink the forecast change toward no change (30%, tuned on discovery).
- **ZSHIFT:** a constant bias patch inside the zone per horizon, from the median discovery zone miss. It already uses the gap's *sign*, so it is half knowledge, but it is a constant fitted to past errors and does nothing outside the zone.

## 6. Hypothesis with new knowledge
The model does not see the series that leads its target. Three forms:
- **LGB_LEAD:** baseline + wholesale changes over the last 1, 2, 4, 8 weeks (lagged leader).
- **LGB_REL (primary):** LGB_LEAD + the margin, its deviation from the past-year mean, its 4-week change (leader + spread).
- **SPREAD:** structural: retail = wholesale × usual margin × the share of the gap still open after h weeks.

## 7. Prediction before the test
LGB_REL vs baseline: zone −3 to −6%, outside −1 to −3% and not worse, overall −2 to −4%; beats DAMP in the zone and overall; ZSHIFT may match it in the zone but cannot help outside; SPREAD will not beat the baseline in the zone.

## 8. Held-out test (2017–2026)

| model | all | zone | outside | zone catch-up miss |
|---|---|---|---|---|
| LGB_OWN (baseline) | 4.05 | 5.17 | 3.75 | +3.11 |
| DAMP (tuning) | 4.00 (−1.3%) | 5.26 (+1.7%) | 3.66 (−2.4%) | +3.22 |
| ZSHIFT (zone patch) | 3.92 (−3.2%) | **4.57 (−11.7%)** | 3.75 (0%) | +0.66 |
| LGB_LEAD | **3.91 (−3.6%)** | 4.84 (−6.4%) | **3.66 (−2.6%)** | +2.60 |
| **LGB_REL** | 3.92 (−3.2%) | 4.90 (−5.3%) | 3.66 (−2.4%) | +2.41 |
| SPREAD | 4.19 (+3.5%) | 5.70 (+10.1%) | 3.79 (+1.1%) | −1.77 |

- **Confirmed, modest.** LGB_REL beats the baseline in 63% of zone trajectories; a year-block bootstrap gives a 90% interval of −1.7 to −4.6% overall and −3.0 to −9.1% in the zone, and −3.2 to −12.2% vs DAMP in the zone.
- **The zone patch wins inside the zone** (−11.7% vs −5.3%). It ties overall because it is zero outside, while the relation helps everywhere. Combining the two was not tested. The patch stays a reference bar, not the recommendation: the next knowledge step is to find what its sign rule knows that the relation features do not.
- The lagged leader alone carries most of the gain. The structural SPREAD over-reverts and loses: the *form* of the relation matters.

**The failed first attempt is the lesson about spreads.** Gasoline and heating-oil spot vs crude, zone "crack spread far above its usual level", usual = previous 5 years. It looked fine on discovery (−4.5% in the zone) and was **rejected on held-out** (zone +5.0% worse): after 2021 cracks stayed high for years, so the predicted reversion never came. (A second attempt, traffic sensors at 15-minute steps, failed because the lead between neighbours is shorter than one step.)

## 9. What transfers
- **The signal:** the target's residual correlates with the related series' *past* moves (rank correlation about +0.25) and with the gap between them (about −0.30), and the zone errors have a *direction*: toward closing the gap.
- Check that the gap existed at forecast time, rather than the related series moving later.
- Before trusting a mean-reverting spread, check that its "usual level" is stable. A spread that reverts to a level that itself drifts will fail, as the crack attempt did.
- Measure a sign-aware zone patch too, as a bar: it can beat the knowledge in the zone, and then the question is what it knows that the model does not.
