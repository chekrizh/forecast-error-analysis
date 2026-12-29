# Missing concept: the model has the price but not the concept behind it

*One worked example of level, not a rule. Your data and errors will differ.*
**Kind of case:** a variable is present, the concept is missing. **Outcome:** confirmed.
Code: not published yet (study `04-missing-concept-price`).

**Data.** M5 (Walmart): one store, FOODS and HOUSEHOLD, weekly sales of 860 items selling at least 10 a week on average, and their weekly shelf price. Forecast 1–4 weeks ahead; the target week's price is treated as known (a planned price).

## 1. Forecast vs fact
Global LightGBM (Tweedie loss). Features: last 4 weeks, 4/8/26/52-week means, same week last year, week of year, events, SNAP days, department, **raw price at the origin** and **raw price in the target week**. Origins every 4 weeks, retrain every 3 origins on the previous 104 weeks. 12 origins for discovery, 12 held out. Discovery WAPE: baseline 0.319, mean of last 4 weeks 0.361.

## 2. Read the worst cases one by one
- An item's price drops 1.48 → 1.00, sales fall to 6–33 a week, forecast stays at 130–380. At the next origin the price is back at 1.48 and sales return to 460–880, but the forecast is 46–100, following the collapsed last 4 weeks.
- Price 0.88 → 1.00, sales jump 2 → 500, forecast near 100.
- Price 1.98 → 2.48, sales jump 29 → 330, forecast 30.
- Three items all go 3.50 → 3.88 in the same week; sales restart from about 0 to about 30, forecast 1–2.
- Several restarts after long zero runs with *no* price change: a different story (supply), set aside.

Common thread: **the large misses happen in weeks when the price moves.** Price is already a feature, so the model has the number but does not seem to use it.

## 3. A clear zone and its data check
*We forecast items badly in target weeks whose price differs by more than 3% from the price at the origin: over-forecast (+171%) when it goes down, under-forecast (−36%) when it goes up.* The 3% is this example's choice.

| discovery | rows | share of error | lift | scaled-error lift | WAPE | bias |
|---|---|---|---|---|---|---|
| zone | 4.7% | 9.2% | 1.98 | 2.75 | 0.768 | −9% |
| outside | 95.3% | 90.8% | 0.95 | 0.91 | 0.301 | −1% |
| price down | 2.0% | 3.5% | 1.74 | 1.44 | 2.24 | +171% |
| price up | 2.7% | 5.8% | 2.16 | 3.72 | 0.55 | −36% |

- **Not volume:** scaled lift is 2.75.
- **Stable:** lift at every discovery origin, min 1.27, median 1.80, max 3.47.
- **Placebos:** random rows of the same size give lift 0.92–1.07; the same items in weeks without a price change give 1.07.

*Vague version:* "the model is bad on promotions", or "errors are higher in FOODS_3" (lift 1.25, scaled lift 0.97: just volume). A wider zone, "price unusual vs the 26-week median", reaches only lift 1.15. The sharp zone names condition, direction and size, and points at a variable.

## 4. What kind of case this is
**The elasticity check** links "errors when the price moves" to "the model lacks a concept". Move the target price by ±20% and re-run the baseline:

| change to target price | median forecast change | what the data shows (actual / last-4-week mean) |
|---|---|---|
| −20% | ×0.79 | after a 3–20% cut: ×0.14; after a cut over 20%: ×0.24 |
| +20% | ×1.04 | after a 3–20% rise: ×1.74; after a rise over 20%: ×2.17 |

The response has the right sign but is far too weak and lopsided. **99.3% of the variance of raw price is between items**, so a tree splitting on raw price mostly learns *which item* it is looking at. The model has no concept of "this price compared with this item's usual price, or with the price at which recent weeks were sold".

**Check the direction against the data, not intuition.** Here cuts come with collapses.

**Competing explanation: the fact is not demand.** In "price down" rows, 47.6% of target weeks sell ≤10% of the item's usual level, against 7.4% without a change. Cuts are item-specific (a median 0.7% of items cut in any week), so they are not store-wide promotions. In "price up" rows, 27% of origins had near-zero recent sales. So in this store a move off the usual price mostly marks a supply or clearance state, and a move back marks recovery. That changes what the price *means*, but both explanations point to the same missing concept: the price relative to the item's own reference.

## 5. The tempting tuning fix
- **Per-direction multiplier** fitted on the discovery zone (×0.37 down, ×1.57 up).
- **Monotone constraint**: force the forecast to fall as raw price rises.

The multiplier is one constant for every item, depth and duration. The monotone constraint encodes a belief about raw price across items, exactly what raw price cannot carry. Neither tells the model anything new.

## 6. Hypothesis with new knowledge
The model does not see price *relative to the item's own reference*. Three forms, all from data up to the origin:
- **A. Ratios:** target / origin price; target / 26-week median price; origin / 26-week median (were the lags themselves sold at an odd price?).
- **B.** A + weeks since the last price change + sales at the usual price.
- **C.** B + siblings: the item's ratio against its department's median ratio that week.

On discovery, A brought zone WAPE 0.768 → 0.580; B (0.583) and C (0.579) added nothing, so **A was chosen on discovery**, before the test.

## 7. Prediction before the test
Saved before the run (`PREDICTION.txt`): zone WAPE drops by about a quarter; outside within ±0.005; overall about 3–4% better; tuning fixes help the zone less, and the monotone constraint may hurt outside.

## 8. Held-out test
On held-out origins the zone is 3.6% of rows and 5.7% of error.

| model | WAPE all | zone | outside | bias in zone |
|---|---|---|---|---|
| baseline | 0.2956 | 0.692 | 0.2857 | −3% |
| tuning: per-direction multiplier | 0.2971 | 0.753 | 0.2857 | +15% |
| tuning: monotone on raw price | 0.3060 | 0.963 | 0.2895 | +12% |
| **A: price ratios** | **0.2884** | **0.533** | **0.2823** | −10% |
| B: + duration, usual level | 0.2894 | 0.537 | 0.2832 | −8% |
| C: + siblings | 0.2900 | 0.525 | 0.2841 | −10% |

**Confirmed.** Zone error fell 23% (predicted: about a quarter), and A beats the baseline in the zone at **12 of 12** held-out origins. Outside error fell slightly (at 10 of 12). The overall gain, 2.4%, is below the predicted 3–4% because the zone was smaller on these origins. Both tuning fixes made the zone **worse**. After the fix, the elasticity check gives −20% → ×0.25, close to the data. Restarts after zero runs with no price change remain unexplained: a separate hypothesis about stock.

## 9. What transfers
- **The signal:** errors concentrate where a feature the model already has *changes*, and the forecast barely reacts when you move that feature by hand. That points to a missing *representation*, not more data: a ratio to the entity's own reference, or to the value under which the lags were observed.
- Test the effect direction against the data. Here price moves marked supply states, not classic price response.
- A constant multiplier or a monotone constraint on the raw variable is cheap and can do harm. Measure it as the bar to beat.
