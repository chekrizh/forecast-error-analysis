# Relations between series, negative example: "the small series need their siblings". Rejected

*One worked example of level, not a rule. Your data and errors will differ.*
**Kind of case:** suspected missing relations; turned out to be a noisy fact. **Outcome:** rejected.
Positive counterpart: `relations-positive.md` (a leading series and a spread).
Code: not published yet (study `03-relations-between-series`).

**Data.** Australian domestic tourism: monthly visitor nights, 304 series (76 regions × 4 travel purposes), 1998–2016. Each series has a parent, "same state, same purpose". The median series has 27 nights a month, the smallest 0.4; 18% of months are zero.

**Expectation going in.** Each series is forecast alone, so the small, noisy ones should do badly, and their siblings and parent should carry the missing signal. This example tests that expectation and finds it false. That result is the lesson.

## 1. Forecast vs fact
AutoETS (exponential smoothing with automatic model choice, 12-month season) per series. Rolling origins: train to December, forecast the next 12 months, for 2009–2016. 2009–2012 for discovery, 2013–2016 held out. Metric: MASE per trajectory (mean absolute error divided by the series' typical year-on-year change), so every series counts equally. Mean MASE over 8 origins: AutoETS 0.825, seasonal naive 1.025.

## 2. Read the worst cases one by one
- A business-travel series: 824 of the year's 895 nights in July. Forecast about 15 a month, flat.
- A small "other" series: 36 nights in July, zero most other months; 85% of its past months are zero. The next year it is almost all zeros, and the forecast of 54 for that year was inflated by the burst.
- Three more: 686 of 818 nights in one month; 163 of 166 in September; 94 of 111 in February.
- A mid-size series: 388 of 513 nights in May.
- **In none of these did the parent or the region's other purposes jump in the same year** (e.g. 8,022 vs 6,765 the year before, and 2,058 vs 1,928).

**Pattern:** small, sparse series where one month carries most of the year, and nothing similar in the parent.

## 3. A clear zone and its data check
**"We forecast small series (bottom 40% by level at the origin) badly in years where one month holds at least half of the year's nights. Most of the miss is the burst month itself, under-forecast by about 6 scale units. The zone is 12.3% of trajectories and 17.4% of the scaled error."** The 40% and 50% cut-offs are this example's choices.

| discovery 2009–2012 | trajectories | share of cases | share of scaled error | lift | mean MASE | share of abs. error |
|---|---|---|---|---|---|---|
| zone: small & burst | 149 | 0.123 | 0.174 | 1.42 | 1.107 | 0.032 |
| small, no burst | 335 | 0.275 | 0.254 | 0.92 | 0.717 | 0.075 |
| not small | 732 | 0.602 | 0.572 | 0.95 | 0.739 | 0.893 |

- **Scale:** in absolute nights the zone is 3.2% of error; it matters only if every series matters equally. Say which view the decision needs.
- **Stable:** zone error share 0.20, 0.18, 0.15, 0.17 by discovery year, against case shares 0.11–0.14. (Checked after the test: zone MASE 1.10 on held-out origins too.)
- **Placebo:** 2,000 random sets of 149 trajectories: mean share 0.122, max 0.145. The zone's 0.174 is above all.

*Vague version:* "small series are forecast worse". 40% of cases, lift only 1.08, and it mixes burst years with small series that are forecast well (MASE 0.717). No mechanism, no test.

## 4. What kind of case this is
Three competing explanations, each checked with data.

**(a) Missing relations.** Then siblings' errors should move together.

| check | siblings | unrelated pairs |
|---|---|---|
| rank correlation of monthly residuals, small / big half | 0.021 / 0.045 | 0.007 / 0.009 |
| same, quarterly: small / big | 0.015 / 0.073 | −0.003 / 0.022 |
| annual bias has the same sign | 0.524 | 0.525 |

Real but tiny: at most about 0.5% of shared variance, and level errors not shared at all. In the burst month the siblings' residual averages 0.24 scale units against the burst's 6.06. A weak shared shock exists (siblings also high in 22% of bursts, chance about 10%), but a shared *future* shock is not visible at forecast time, which is what a fix needs.

**(b) The parent knows the season and the small model ignores it.** 97.5% of forecasts for the smallest fifth are flat while parents have strong seasons. But bursts land in the parent's top-3 months only 28% of the time (chance 25%), and the rank correlation with the parent's seasonal shape is 0.02. The flat forecast is not the mistake.

**(c) The fact is noisy.** Supported: bursts are spread over the calendar, unrelated to siblings, and do not repeat. This looks like sampling noise in survey counts, where one long trip becomes a burst (plausible, not verified against the survey method).

## 5. The tempting tuning fix
For small series, replace ETS with a flat mean of the last 36 months (FLAT36). A window-length choice: it damps the reaction to past bursts and adds no knowledge.

## 6. Hypothesis with new knowledge
"This series is part of a group", in three forms:
- **TD:** forecast the parent, split by the series' 36-month share (small series only).
- **SHAPE:** keep the series' own annual level, take the monthly shape from the parent's forecast.
- **GLB_REL:** one global LightGBM with state and purpose ids, parent and region lags, the parent's seasonal index and the series' share. Its twin **GLB_OWN** has only own features; the gap measures the value of relations alone.

## 7. Prediction before the test
Saved before the run (`predictions_before_test.txt`). If relations were the cause, relation forms should cut zone MASE by 10% or more, beat FLAT36 clearly, and GLB_REL should beat GLB_OWN. From step 4 I expected the opposite: TD about equal to FLAT36, no zone gain over about 5%, GLB_REL ≈ GLB_OWN.

## 8. Held-out test (2013–2016)

| model | MASE all | zone | small segment | outside small | abs. error, k nights |
|---|---|---|---|---|---|
| AutoETS (baseline) | 0.872 | 1.101 | 0.933 | 0.831 | 421.1 |
| FLAT36 on small (tuning) | **0.863** | **1.030** | **0.910** | 0.831 | 420.1 |
| TD on small | 0.871 | 1.065 | 0.931 | 0.831 | 420.8 |
| SHAPE on small | 0.874 | 1.104 | 0.938 | 0.831 | 421.3 |
| GLB_OWN | 0.896 | 1.148 | 0.977 | 0.842 | 426.5 |
| GLB_REL | 0.906 | 1.184 | 1.006 | 0.841 | 429.5 |

**Rejected.** No relation form beats the tuning fix. TD helps in 2013–2014 but is worse than ETS in 2015–2016. Relation features make the global model's zone worse (1.184 vs 1.148). The small available gain comes from damping noise, not from siblings. Full hierarchical reconciliation was not run; with no shared signal visible at forecast time there is little to pool, but that is an inference.

**The next hypothesis (not tested):** treat the zone as a noise floor. Use intervals or intermittent-demand methods, or evaluate these series at the aggregated level where the decision is made. Do not try to predict the bursts from these series; only an outside source of the shocks would reopen that.

## 9. What transfers
Before adding relations, check the evidence that relations are missing: do siblings' residuals move together at the same origins, do level errors share a sign within a group, and does the missed pattern appear in the parent's *history*, i.e. in what is known at forecast time? Correlated future residuals alone point to a shared shock, which needs external data. Large errors in small series, uncorrelated with siblings, point to a noisy fact. There the honest gain is damping, and the right bar for any "smart" fix is a plain smoothing fix.
