# Polluted history, positive example: sensor dropouts read as traffic

*One worked example of level, not a rule. Your data and errors will differ.*
**Kind of case:** the fact is not what we think. **Outcome:** confirmed, large gain.
Negative counterpart: `polluted-history-negative.md` (the pollution was real but not the limit).
Code: not published yet (study `11-polluted-history-positive`).

> **Read with the failed first attempt.** The author first tried Wikipedia page views, where
> sudden spikes looked like pollution. They were real attention (news) that decays. Repairing
> them made discovery error worse (WAPE 0.2618 vs 0.2577). The same-looking residual was signal
> there and a glitch here. "Polluted" was proven against the data in both cases, not assumed.
>
> **Hygiene.** The split was fixed by target date (held-out targets all later than discovery);
> the form was chosen on discovery; `PREDICTION.txt` was written before the held-out run. One
> caveat: the anomaly detector's cut was chosen partly by checking it against the [flag] zeros
> (`peek_det.py`), which most real data would not have.

**Data.** METR-LA: freeway speed from 207 road sensors, March–June 2012, 5-minute readings averaged to hourly mph. Forecast the next 12 hours. Nothing marks a broken reading: a dropout is stored as 0, and a part-hour dropout just gives a low hourly mean. Exact-zero 5-minute readings are used **only to check** findings (**[flag]**).

## 1. Forecast vs fact
One LightGBM for all sensors, one row per forecast hour 1–12: last 6 hours, 3/24/168-hour means, 24-hour minimum, same hour yesterday and last week, hour, weekday. Discovery origins April–20 May (refit monthly); held-out origins 28 May–27 Jun.

| discovery, MAE mph | all hours | zero-free hours [flag] |
|---|---|---|
| same hour yesterday | 9.58 | **7.11** |
| **LightGBM baseline** | **9.41** | 7.34 |

LightGBM wins on raw facts but loses to "same hour yesterday" on clean ones: a first hint that the facts are off.

## 2. Read the worst cases one by one
- Steady 60–68 mph all day; forecast −11 to +2 (negative speeds); actual 61–67. 9 of the 15 worst trajectories share that origin hour: a network-wide collapse in the last hour.
- History ends with four hours at 0. Forecast −1 to 17; actual back at 52–67 from the first hour.
- A dip to 6 mph two hours back, 53 now. Forecast falls to −5…8; actual climbs to 67.
- Clean history at 68, Sunday 00:00. Forecast 7–36; actual 64–69. Repeats on several Sundays: nothing wrong in the history, something wrong *learned* for that hour.
- Reverse: normal history, *actual* 0–12 for 12 hours, forecast 68. The fact itself is broken.

Common thread: a sudden collapse in recent history, then a collapsed forecast while the real speed is already normal.

## 3. A clear zone and its data check
An hour is **anomalous** if its speed is below 0.5 × the median of the same hour over the previous 7 days, or about 0 (0.5 is this example's choice). Anomalous target hours (7.4% of hours, 29% of error) are set aside: no traffic forecast should hit them. On normal target hours, discovery:

| | rows | share of error | MAE | bias |
|---|---|---|---|---|
| **zone: anomaly in last 6 h or in a same-hour lag** | **26.4%** | **41.3%** | **11.34** | **−8.83** |
| outside | 73.6% | 58.7% | 5.78 | −3.40 |

**Zone:** *we under-forecast normal hours by about 9 mph when the last 6 hours, or the same hour yesterday or last week, hold a collapse: 26% of rows, 41% of error.*
- **Lift** 1.56; scaled error (MAPE) 2× higher.
- **Not time of day:** zone MAE 9.5–12.8 vs 4.5–6.5 outside in every hour band.
- **Stable:** 8.4–13.1 vs 4.3–7.3 in each of 8 discovery weeks.
- **Placebo:** random trajectory sets of the same size show no gap (7.19–7.29 vs 7.23–7.26).

*Vague version:* "the model under-forecasts by about 5 mph". True, but it points only to a bias shift.

## 4. What kind of case this is
The claim "these collapses are dropouts" is a hypothesis, so it was tested against the obvious competitor, **real jams**, on discovery:
- 67% of anomalous hours happen while ≥30% of all sensors collapse in the same hour. Real jams are local.
- 24.3% fall at night (0–5 h), about the 25% base rate. Jams would cluster in the peaks.
- After an anomaly, the actual in hours 1–3 is at 1.00× the usual same-hour level. A jam would clear gradually.
- **[flag]** 85% of anomalous hours hold exact zeros, 69% even of the local ones.

So the glitch acts twice: in **history** it poisons the lags; in **training targets** it teaches that outages persist, so a low last hour, or Sunday 00:00, means "speed near 0".

## 5. The tempting tuning fix
Add the average residual fitted on discovery: +4.83 mph globally, or +8.83 in the zone and +3.40 outside. It moves the level but cannot tell the model that a 16-mph hour was a broken sensor.

## 6. Hypothesis with new knowledge
The model does not know that a collapse is a missing reading. Forms (B chosen on discovery):
- **A.** Clean training target only: drop flagged target hours from training.
- **B.** A + repair history: replace anomalous history hours by the past week's same-hour median.
- **C.** A + robust view: rolling medians and anomaly indicators, no repair.
- **D.** Repair history only, still training on polluted targets.

Discovery zone MAE: A 5.06, B 4.17, C 4.80, D 10.74. D was worse than the baseline: with polluted targets, repaired lags hide the "outage in progress" signal the model leans on.

## 7. Prediction before the test
From `PREDICTION.txt`: B takes the zone from 10–12 to 4–5; outside to about 3–3.3; history repair adds about 0.6–1.0 in the zone over A; tuning improves the zone by ≤1; C between A and B; D worse than baseline. "If 1–3 do not hold, the hypothesis is rejected."

## 8. Held-out test
MAE on normal target hours (zone = 37.7% of rows):

| model | all | zone | outside | zone bias |
|---|---|---|---|---|
| baseline | 6.69 | 10.29 | 4.52 | −7.87 |
| tuning: global +4.83 | 6.45 | 9.13 | 4.84 | −3.03 |
| tuning: zone/outside shifts | 6.40 | 10.11 | 4.17 | +0.96 |
| A clean target | 3.87 | 4.74 | 3.35 | −0.51 |
| **B clean target + repaired history** | **3.62** | **4.17** | **3.29** | +0.37 |
| C clean target + robust view | 3.86 | 4.73 | 3.34 | −0.25 |
| D repaired history only | 6.58 | 7.60 | 5.96 | −4.81 |

Zone MAE by held-out week, baseline 8.3/8.9/13.8/10.7/11.8 vs B 3.8/4.0/5.7/3.7/4.2.

- **Confirmed.** B cuts zone error by 59% vs the baseline and 54% vs the best tuning fix, and improves outside too (4.52 → 3.29). Zero-free [flag] hours give the same picture (zone 10.22 → 4.37).
- **History repair adds its own value:** vs A, −0.57 in the zone in all 5 weeks (predicted 0.6–1.0).
- **Tuning fails where it matters:** the global shift hurts outside; the zone shift overshoots.
- **Two side predictions failed:** C added nothing over A; D was not worse than baseline on held-out (6.58 vs 6.69).
- **Scope:** scored only on hours where the fact is trusted. If the decision also needs to forecast outages, that is a separate model.

## 9. What transfers
- **The signal:** the forecast collapses right after a sudden break in recent history, while the actual is back to normal at once. Read the last history hours of the worst cases, not only the targets.
- **Glitch or real event? Prove it.** Use a second view: many series breaking at once, breaks when the real process is calm, an instant rebound. The same shape was real signal in the Wikipedia attempt.
- **Clean both sides.** Stop training on broken facts *and* repair the inputs. Repairing inputs alone can backfire: the model has learned to use the glitch as a signal.
