# Newcomers, negative example: the knowledge does not exist yet

*One worked example of level, not a rule. Your data and errors will differ.*
**Kind of case:** a weak segment; the knowledge turned out not to exist yet. **Outcome:** rejected.
Positive counterpart: `newcomers-positive.md`.
Code: not published yet (study `05-weak-segment-newcomers`).

> **Held-out hygiene, read first.** This example is weaker as evidence than the others.
> (1) The zone tables were printed for discovery and held-out origins in the same run, so the
> choice of the "first 4 weeks" cut was made with held-out baseline errors in view (discovery alone
> supports the same cut, see below). (2) The prediction in step 7 uses the held-out baseline value
> and was not saved to a file before the test. (3) The explanation of the rejection in step 8 was
> found after looking at both origin sets. (4) An earlier attempt on a later period was discarded.
> None of this changes the verdict, which is a rejection, but the split in step 8 needs fresh origins
> before anyone relies on it.

**Data.** M5 (Walmart) daily sales summed to weeks, two stores, 6,098 item-store series. About 1,450 items have their first sale in 2013–2014, so we forecast in that period. 4 weeks ahead, 20 origins every 4 weeks: first 10 for discovery, last 10 held out. WAPE = sum of |errors| / sum of actuals; bias = sum of (forecast − actual) / sum of actuals. "Age" = weeks since the item-store's first sale, at the origin.

## 1. Forecast vs fact
One global LightGBM (Tweedie loss): last 4 weeks, means over 4/13/52 weeks, same week last year, price, calendar, events, SNAP days, department, category, store. Refit every 8 weeks on the previous 2 years. Pre-launch history stays as zeros, as the data comes. Overall WAPE 0.413 on discovery, 0.419 on held-out.

## 2. Read the worst cases one by one
The top cases by absolute error are stockouts in large items; by relative error, mature items gone silent. Neither is a newcomer story. But among the worst 200 relative errors, young items (≤13 weeks) are 14.5% of cases against 3.3% of all cases. So we read the worst young ones (age ≤4):
- Age 3: sales 27 → 124 → 249, then 230–320 a week. Forecast 189: the launch ramp is still rising.
- Age 2: 27, 46, then 15, 2, 3, 3. Forecast 51: a launch burst that collapses (other stores show the same burst).
- Age 1: 7 units in a partial first week, then 9–15. Forecast 29. The same item has sold about 5 a week in other stores for 46 weeks.
- Age 1: 5, then 20–31 a week. Forecast 11.

A 1–4-week-old item gets a generic level and misses in both directions. It is not dragged toward zero.

## 3. A clear zone and its data check
WAPE by age, against mature items (age > 52) drawn 50 times to match the bucket's mix of actual volume:

| age (weeks) | WAPE disc | matched mature (5–95%) | WAPE held | matched mature (5–95%) |
|---|---|---|---|---|
| 1–4 | **0.586** | 0.440 (0.393–0.487) | **0.713** | 0.516 (0.484–0.555) |
| 5–8 | 0.457 | 0.454 | 0.549 | 0.503 |
| 9–13 | 0.421 | 0.431 | 0.576 | 0.543 |
| 27–52 | 0.401 | 0.412 | 0.461 | 0.446 |

**Zone:** *items in their first 4 weeks after the first sale are forecast about 1.35× worse than mature items with the same volume, with an over-forecast (+5% on discovery, +13% on held-out).*
- **Lift:** the zone is 0.96% of trajectories and 0.97% of absolute error, so in absolute units it barely shows. A plain random set of the same size has lift 0.80–1.41 (1st–99th percentile), so lift alone proves nothing here.
- **Not volume:** the matched control is the placebo for same size and volume; 0.586 lies outside its range on discovery.
- **Stable:** zone WAPE above overall at 19 of 20 origins.

*Vague version:* "new items are forecast badly." With the natural cut of the first quarter (≤13 weeks), WAPE is 0.477 vs 0.451 for matched mature items, bias −3%. The finding almost dissolves and points to no fix. The useful zone is the first month, and it shows only after volume is held fixed.

## 4. What kind of case this is
- **(a) The model mistakes "not yet on sale" for "zero demand".** This was the prior. Rejected with data: at age 1–4 the forecast is 1.20× the item's own mean since launch (0.97–1.01× at older ages), and the bias is an over-forecast. Cutting history at the first sale and adding age left discovery zone WAPE unchanged (0.586 → 0.585).
- **(b) Only low volume.** Rejected by the matched control.
- **(c) The model lacks knowledge.** At 1–4 weeks the item's level has barely been revealed: ramps, bursts and partial weeks look alike. The same item's sales in other stores could tell more. This is the one tested.

## 5. The tempting tuning fix
A zone multiplier fitted on discovery (×0.95). It shifts every newcomer by the same amount and says nothing about *which* newcomer is big.

## 6. Hypothesis with new knowledge
The model does not see how the same item sells elsewhere. Form: **relations**. Add the item's weekly sales across the other 9 stores where it has launched (last week, 4- and 13-week means, up to the origin), the chain-wide age, and the ratio of own to those sales. Not run: a launch curve from analogous items; scaling the partial first week by days on sale.

## 7. Prediction before the test
On held-out origins, zone WAPE goes from 0.713 to about 0.60, closing about half the gap to the matched 0.52; bias moves toward zero; outside stays at 0.418 ± 0.005. *(See the hygiene note: not saved to a file.)*

## 8. Held-out test

| model | overall | zone (age 1–4) | zone bias | outside |
|---|---|---|---|---|
| baseline | 0.419 | 0.713 | +0.128 | 0.418 |
| ×0.95 in zone (tuning) | 0.419 | 0.700 | +0.076 | 0.418 |
| cut history at first sale + age | 0.422 | 0.712 | +0.153 | 0.420 |
| + same item in other stores | 0.417 | **0.690** | +0.112 | 0.416 |

On discovery origins the other-store version scores 0.597 in the zone, worse than the baseline's 0.586.

**Rejected.** The zone improved by 0.023 instead of about 0.11, roughly what the tuning multiplier did. The new features help slightly overall, not in the zone specifically.

*Post-hoc explanation (found after seeing both origin sets, needs fresh origins):* where the item had already sold elsewhere for at least 4 weeks (24–28% of zone cases), zone WAPE fell 0.752 → 0.698 on held-out and 0.738 → 0.619 on discovery. Where all stores launched together (the other ~3/4), the other stores are as young as this one: 0.703 → 0.689 held-out, 0.556 → 0.593 discovery. For most newcomers the missing information **does not exist yet at forecast time**, so case (c) becomes "information not available".

## 9. What transfers
- Check a suspected segment against its own volume: a control from the rest of the data with the same mix of volume. Here "first quarter" dissolved and "first month" stayed.
- Test the mechanism you assumed before building the fix. The bias direction and the forecast-to-own-level ratio rejected "zeros drag the forecast down" before any retraining.
- When a knowledge feature fails, split the zone by whether that knowledge exists for each case. A small group it helps plus a large group where it is absent means the remaining error may not be predictable yet.
