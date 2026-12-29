# Regime change: what crosses the break and what does not

*One worked example of level, not a rule. Your data and errors will differ.*
**Kind of case:** regime change; a one-off event learned as a season. **Outcome:** tie with tuning overall; knowledge wins in the zone, on holidays and once the level settles; tuning wins during the recovery.
Code: not published yet (study `17-regime-change-clean`).

> **Hygiene.** The split was fixed by target date before any residual (`SPLIT.txt`): discovery
> targets up to 2021-06; held-out targets 2021-09 to 2023-06, in phase A (late recovery, to
> 2022-06) and phase B (new normal, never evaluated before). `PREDICTION.txt` was written before
> the single held-out run. Caveats: about 17 variants were explored on discovery, so discovery
> numbers are optimistic; the author had seen an earlier analysis covering targets up to 2022-06,
> so phase A is not fully untouched in memory; phase B is.

**Data.** NYC taxi trips 2018-01 to 2023-06 as daily pickups for 9 series (yellow and green taxis in several boroughs and both airports). In March 2020 trips fell 20–60× and recovered slowly and unevenly.

## 1. Forecast vs fact
One LightGBM for all series, log trips 1–28 days ahead: mean of the last 28 and 7 days, last same-weekday value, value 364 days earlier, series, horizon, weekday, month, day of year, holiday flag. Origins every 14 days, growing window. Metric: mean absolute log error (0.10 ≈ 10% off); negative bias = too low. Discovery baseline: 0.094 before the break, 0.648 at origins touching the collapse, 0.203 during the recovery.

## 2. Read the worst cases one by one
- All series, origins 2020-03-02 and 03-16: 2–20× too high. The collapse; nothing in history forecasts it.
- Two series, April 2020: 2.8–3.2× too low. Recovery has started, the model still expects the slide.
- Manhattan, 2021-01-04: last-28-day level 38k, forecast 19.8k, actual 41k. **The forecast sits far below the series' own current level.**
- Airports, 2021-03-15: level 990, forecast 498, actual 1,481; level 572, forecast 396, actual 894. Every series is too low at the three March 2021 origins.
- One airport, 2021-01-04: too high; January 2021 dipped and the model missed it.

Shared: after the break, the model forecasts a fall from the current level where none comes, most of all in early spring 2021.

## 3. A clear zone and its data check
**After the break, on target days Mar 8–Apr 30 (the collapse slide plus two weeks), we forecast every series too low: bias −0.33 log, a 38% trip-weighted shortfall; 16% of post-transition rows, 28% of log error, 36% of trip error.**

| check (discovery, baseline) | value |
|---|---|
| error in zone / outside | 0.355 / 0.174 |
| bias in zone / outside | −0.333 / −0.009 |
| series with negative bias | 9 of 9 (−0.17 to −0.59) |
| same window in 2019, before any collapse | bias +0.044 |
| 28 placebo 54-day windows after the transition | bias −0.049 to +0.076 |
| 1,000 random row sets of same size | bias −0.083 to −0.038 (1–99%) |

Log error is volume-free and the bias holds in all 9 series, so it is not a big-series effect.

*Vague version:* "the model has been worse since the break." True, but every fix fits it equally (shorter window, a flag, retraining more often), so it cannot choose between them.

## 4. What kind of case this is
Some old relationships still hold and some do not.
- **A. Calendar inputs and the year-ago lag absorbed the collapse as a season.** Removing inputs one at a time: without the lag, zone bias −0.466 (worse); without day of year and month, −0.167 (half); without both, −0.207. The calendar inputs carry most of it.
- **B. Real growth was faster in spring 2021.** Partly true: against the current level the actual moved +0.19 in the zone vs +0.04 outside. But the baseline forecast −0.14 in the zone, a *fall*. The wrong sign is A (fixable from history); the size is B (new growth no history can supply).

What crosses the break: the weekday shape, holiday dips, the yearly shape from years without the collapse. What does not: the level and the recovery path.

## 5. The tempting tuning fix
**A shorter training window** (90, 180, 365 days). The length stands in for the break date; it removes the bad lesson and also last year's holidays and seasons. 180 days was best on discovery and is the comparison.

## 6. Hypothesis with new knowledge
The model does not know what crosses the break. Give it that structure (`rel_k_rec`):
1. **Re-anchor the level:** predict log trips relative to the last-28-day level.
2. **Keep the transferable shape:** weekday shape and a yearly shape from the latest year whose window does not touch the 2020 transition.
3. **Treat the collapse as an event:** drop the slide (2020-03-08..04-15) from training; a regime indicator after the break.
4. **Give the recovery path level-free and pooled:** how far each series sits below its own pre-break level, the same averaged over the 9 series, market-wide 28-day momentum.

Alternatives: `rel_k` (no recovery inputs), `abs_k_rec` (same knowledge, absolute target), and `drop` (only the transition rows removed).

## 7. Prediction before the test
Zone: baseline bias about −0.05 to −0.15; `rel_k_rec` beats the baseline by ≥0.02 and short180 by ≥0.01, bias within ±0.05. Outside within ±0.01 of short180. Overall better than every short window (the "knowledge beats tuning" test). Holidays: beats short180 (weak; a tie on discovery). Larger advantage in phase B than A.

## 8. Held-out test

| variant | overall | zone | zone bias | outside | phase A | phase B | holidays |
|---|---|---|---|---|---|---|---|
| baseline | 0.173 | 0.191 | −0.104 | 0.169 | 0.197 | 0.153 | 0.243 |
| short 90 d | 0.154 | 0.111 | +0.002 | 0.162 | 0.169 | 0.141 | 0.270 |
| **short 180 d (tuning)** | 0.151 | 0.114 | +0.024 | 0.159 | **0.164** | 0.141 | 0.270 |
| short 365 d | 0.182 | 0.136 | +0.061 | 0.191 | 0.205 | 0.162 | 0.262 |
| drop transition | 0.151 | 0.110 | +0.026 | 0.159 | 0.171 | 0.134 | 0.240 |
| rel_k (no recovery inputs) | 0.159 | 0.116 | +0.051 | 0.168 | 0.182 | 0.140 | 0.247 |
| **rel_k_rec (knowledge)** | 0.150 | 0.100 | +0.008 | 0.160 | 0.169 | 0.134 | **0.229** |
| abs_k_rec (same, absolute) | **0.149** | **0.098** | +0.005 | 0.159 | 0.170 | **0.131** | 0.236 |

Per origin, `rel_k_rec` beats short180 at 25 of 45; mean difference −0.001, 90% bootstrap −0.012 to +0.011.

- **Confirmed where the transferable structure matters:** zone 0.100 vs 0.114 (tuning) and 0.191 (baseline), bias +0.008; holidays 0.229 vs 0.270; phase B 0.134 vs 0.141.
- **Tuning still wins on the recovery path:** phase A 0.164 vs 0.169.
- **Overall it is a tie** (0.150 vs 0.151), inside the noise. "Knowledge beats tuning overall" is not confirmed.
- Without the recovery inputs, `rel_k` loses (0.159).
- *Diagnostic after the test (nothing changed because of it):* the worst origin, 2022-01-03, scored 0.449 vs 0.253. A second shock in January 2022 came in about 0.4 log below December, and in December 2022 the model forecast a dip that did not come: a second shock read as a season, the same mechanism as the zone.

## 9. What transfers
- **The signal:** after a break, the forecast moves *away from the series' own current level* in a calendar window tied to the break, one-sided across related series, absent in the same window before the break.
- **The checks:** remove inputs one at a time to find which absorbed the event; split the error into wrong sign (fixable from history) and wrong size (new growth history cannot supply).
- **The structure to give:** re-anchor the level, keep the shapes that cross the break, mark the event, give the recovery path a level-free form.
- **What to expect:** knowledge beats a shorter window on holidays, anniversary windows and once the level settles; the short window is as good during the recovery. Measure phases separately, or a tie on the average hides both results.
