# Newcomers, positive example: fashion launches treated like mature articles

*One worked example of level, not a rule. Your data and errors will differ.*
**Kind of case:** a weak segment with a wrong representation and missing analogues. **Outcome:** confirmed in direction, smaller than predicted; the gain survives when both models get the same tuning multipliers.
Negative counterpart: `newcomers-negative.md` (the knowledge did not exist yet).
Code: not published yet (study `15-newcomers-positive`).

> **Hygiene.** The split was fixed by target date before any residual (`PLAN.txt`), the form was
> chosen on discovery, and `PREDICTION.txt` was written before the held-out run, which was done
> once for the baseline and the chosen model. Held-out numbers quoted in step 3 were computed after
> that run. Minor look-ahead: the department median price used for the price tier spans the whole
> period. This was the second dataset tried; the first (web page views) was dropped on a
> discovery-only feasibility check.

**Data.** Fashion retailer transactions (31.8M sales, Sep 2018–Sep 2020), summed to article × week; a 30% random sample of articles (31k). 47k of the 105k articles first sell during the data. Forecast 1–4 weeks ahead, for articles already launched that sold in the last 8 weeks. Discovery origins weeks 30–54; held-out weeks 59–72 (targets Nov 2019–early Mar 2020). WAPE = sum |error| / sum units; bias = sum (forecast − actual) / sum units. Age = weeks since the first sale week (0 = launch week).

## 1. Forecast vs fact
One global LightGBM (Tweedie loss): last 8 weeks, 4/13/26-week means, price, week of year, total sales last week, product, index and garment group. Refit every 4 origins on the previous 26 weeks. WAPE 0.606 discovery, 0.642 held-out.

## 2. Read the worst cases one by one
Units: last weeks → next 4 weeks [forecast]:
- Swim tanga, age 0: 0,0,3 → 206, 1391, 317, 121 [23–27]. Launch week 3 units, then it exploded.
- Jersey top, age 0: 0,79 → 767, 734, 378, 371 [~150].
- Blouse, age 0: 0,4 → 406, 571, 346, 150 [30–40].
- Thong, age 2: 7,139,253 → 657, 502, 558, 716 [97 falling to 54]: still ramping, but forecast to decay like an old article.
- Brief, age 0: 903 → 26, 172, 207, 114 [~450]: the opposite, a full first week then a fall.

A tiny first week followed by a big ramp keeps coming back. In the daily data the first sale day is often late in the week, so the "first week" covers only 1–2 days. The model reads it as a full week.

## 3. A clear zone and its data check
Baseline WAPE by age (discovery): 0.791, 0.659, 0.591, 0.540, then 0.496 at ages 4–5.

**Zone:** *articles in their first 3 weeks (age 0–2). At age 0 the bias depends on how many days of the launch week the article was on sale:*

| days on sale in launch week (age 0, discovery) | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| bias | −0.43 | −0.28 | −0.20 | +0.09 | −0.03 | +0.19 | +0.33 |

Late launches are under-forecast by 20–43%, full launch weeks over-forecast by 19–33%. Units two weeks later are 12.7× the launch week for 1-day launches and 1.4× for 7-day launches.

- **Share:** 5.4% of rows, 14.6% of units, 16.3% of absolute error.
- **Not volume:** zone WAPE 0.681; mature articles (age ≥27) drawn 50 times to match last-week units: 0.540 (5–95%: 0.533–0.546). Matched on actual units: 0.519. The zone is "young", not "small". (After the test: 0.626 vs 0.541 on held-out.)
- **Stability:** above overall WAPE at 21 of 25 discovery origins (after the test: only 6 of 14 held-out origins, because winter raised error outside; the gap to matched mature articles stayed).
- **Placebo:** random row sets have lift 0.97–1.04; the zone's 3.00 is mostly volume, so the matched control is the real test.

*Vague version:* "new articles are forecast badly." With age ≤13 weeks, WAPE is 0.576 vs 0.606 overall: the finding disappears, over- and under-forecasts cancel (bias −2%), and it points to no fix.

## 4. What kind of case this is
- **(a) Only volume.** Rejected by the matched control.
- **(b) Wrong representation.** The week is the unit of time, but a newcomer's first week is partial, and the model has no idea how long the article has been on sale. Supported by the bias split.
- **(c) Missing analogue knowledge.** Earlier launches in the same department and price tier, and other colours of the same product, show what such launches usually sell at each age.
- **(d) Launch luck** (hits and flops). No feature removes it, so only part of the gap should close.

## 5. The tempting tuning fix
One multiplier per age 0/1/2 fitted on the discovery baseline: ×0.62, ×0.73, ×0.80. It shifts every young article alike, says nothing about which is a late launch or a hit, and part of its gain is a metric effect: under-forecasting a skewed target lowers WAPE everywhere (mature rows want ×0.83 too).

## 6. Hypothesis with new knowledge
The model does not know how long a newcomer has been on sale, or how similar launches went:
1. **Age in days** since the first sale, and units per day since launch.
2. **Analogue launch level:** mean log units at the same age and horizon of earlier launches in the same department and price tier (only launches whose target week is before the origin).
3. **Product family:** how many colours of the same product have launched, how many within a week of this one, recent sales of earlier colours.

Forms on discovery (zone WAPE, baseline 0.681): age in weeks 0.673; age + launch curve 0.672; analogues + family without days 0.660; days only 0.658; **days + analogues 0.644** (chosen).

## 7. Prediction before the test
Zone WAPE drops by about 0.03–0.04; outside moves by at most +0.005; the age-0 bias of 1–2-day launches moves at least halfway to 0; the multiplier improves the zone by less than 0.01.

## 8. Held-out test

| model | overall | zone (age 0–2) | zone bias | outside | age-0 bias, 1–2-day / 6–7-day launches |
|---|---|---|---|---|---|
| baseline | 0.642 | 0.626 | −0.082 | 0.644 | −0.51 / +0.31 |
| baseline × age multipliers (tuning) | 0.639 | 0.601 | −0.345 | 0.644 | −0.70 / −0.19 |
| **+ launch days + analogues** | **0.635** | 0.604 | −0.065 | **0.640** | **−0.19 / +0.11** |
| baseline, multipliers for all ages | 0.618 | 0.601 | −0.345 | 0.621 | |
| new model, multipliers for all ages | **0.613** | **0.581** | −0.298 | 0.618 | |

- **Confirmed in direction, smaller than predicted.** Zone −0.022 (predicted 0.03–0.04), beating the baseline at 13 of 14 held-out origins; outside −0.004. The launch-timing bias mostly went: −0.51 → −0.19, +0.31 → +0.11.
- **The tuning prediction was wrong.** The multiplier alone matches the new model in the zone (0.601 vs 0.604), but only by pushing every young forecast down (bias −0.35).
- **The knowledge is not tuning in disguise.** Give both models the same multipliers and the new model still gains: zone 0.601 → 0.581, outside 0.621 → 0.618. About a quarter of the gap to matched mature articles closed; the rest looks like launch luck (d).

## 9. What transfers
- When a young segment's error has no net direction, split it by what the model cannot see about each case, here how much of the first period the series was actually live. Opposite biases that cancel show a representation problem, not noise.
- Compare with matched-volume mature series before calling a segment weak. Then test knowledge against tuning both alone *and* with the same tuning applied to both: with an asymmetric metric, a multiplier can match a real fix on the score while making the bias worse.
- Analogues help when they come from information available at launch (department, price tier, product family), not from siblings that are just as young.
