---
name: forecast-error-analysis
description: 'Use when a time-series forecasting model has been trained and backtested and you need to understand where and why it is wrong and what to change beyond tuning its parameters. Use it on any forecast-vs-fact table from rolling-origin or other backtest validation, at any stage of an experiment cycle, including when asked for "error analysis", "residual analysis", "why is the forecast off for these series" "what should we try next to improve the model", "which features to add", "why is there a bias", also when only forecasts and actuals are available, or in Russian: "разбор ошибок прогноза", "почему прогноз ошибается", "какие фичи добавить".'
---

# Forecast error analysis

Error analysis is not only describing the errors. It has three beats, and it is not
finished until all three are done:

1. **Analysis: where and how the model is wrong.** Read forecast against fact, case by
   case, and check every observation against the data.
2. **Synthesis: from facts to theses.** Reduce the set of facts to a few concrete,
   plain statements about the model's weakness, such as "we forecast newcomer customers
   in country X badly on weekends: about 20% too low" (illustrative). A thesis names a segment, a
   condition, a direction and a size, and it has been checked with numbers. Below it is
   called a *clear zone*.
3. **Hypotheses: from theses to improvements.** For each thesis, say what the model does
   not know or does not see, in what form it could be given, what should change if that
   is true, and test it.

A careful description of the errors is beat 1, and it is needed. Stopping there is the
usual failure: a table of errors by segment tells no one what to change. Jumping to
beat 3 without beat 2 is the other one: a hypothesis not anchored in a checked thesis is
a guess.

**Why the hypotheses aim at knowledge, not tuning.** Parameters, windows, losses and
multipliers are cheap to tune: any search over a validation score can find them, and
it needs no analysis. Error analysis is the expensive step, and the only place where you
can find what the model lacks: that some history days are censored, that the business
needs a total and not a typical day, that price matters relative to the item's own usual
price, that a one-off event was learned as a season. An analysis that ends in "scale the
forecast by 1.08 for small series" has spent the expensive step on something cheap.

## These are examples, not a catalogue

The worked examples in `examples/` show the level of thinking and the full cycle on
real data with real numbers. For most kinds there is a positive example, where the new
knowledge worked, and sometimes a negative one, where a plausible hypothesis was checked
and rejected. **They are examples of level, not a list of the error types that exist.**
Your data, your models and your errors will most likely be different from all of them. Do not look for "which example is my case". Carry over the way
of reasoning, and expect to find a kind of case that is not here.

## The contour

Walk it in this order, and carry each cycle to the end. Steps 1-2 are beat 1, steps
3-4 are beat 2, steps 5-6 are beat 3.

1. **Take the forecast and the fact.** Rolling-origin backtest, several origins. Keep
   some origins aside before you look at anything: you will test on them at the end.
   Check that the baseline is honest (it beats a naive method), and that the forecast is
   what its description says: recompute the stated score from the forecast file, and
   where you can, check that the inputs it is said to use actually move it (move one by
   hand, as in the missing-concept example). A mismatch is your first finding: report
   it, then continue on the data you have, not stop.
2. **Read the worst cases one by one, before slicing.** Take the worst trajectories (often 10-20 is enough to see patterns)
   (series × origin), by raw error and by error scaled to the series' own level. Look at
   history, fact and forecast together and write one sentence per case: what happened.
   Grouping by existing columns only rediscovers existing columns. The useful patterns
   (a collapse in the history, a forecast stuck at zero, a miss on the day before a
   holiday) are usually in no column yet.
3. **State a clear zone (the thesis).** Turn what you saw into a plain statement that
   can be checked (see below).
4. **Check the zone against the data.** Lift, scale, stability, placebo, and at least
   one competing explanation tested with numbers.
5. **Derive a hypothesis with new knowledge.** What does the model not know or not see,
   and in what form could it be given? Name the tempting tuning fix next to it, as a
   reference bar only, never as the proposal.
6. **Say what should change if it is true, and test it.** Write the prediction before
   the test. Run it on the origins you kept aside. Report the error in the zone, outside
   the zone and overall, against the baseline and against the tuning fix.

Then say what transfers: which signal in the residuals pointed here.

Every example in `examples/` uses the same nine headings for this contour: 1 Forecast vs
fact; 2 Read the worst cases one by one (beat 1); 3 A clear zone and its data check;
4 What kind of case this is (beat 2); 5 The tempting tuning fix; 6 Hypothesis with new
knowledge; 7 Prediction before the test; 8 Held-out test; 9 What transfers (beat 3).

## The bundled report script

`scripts/fea_report.py` runs the mechanical checks of steps 1 and 4 the same way every
time (paths below are relative to this skill's folder): stated score, forecast identity, overlap of windows, slices with fake-trait
(placebo) chance checks, sign and coverage, hot dates, worst points. It sets each
finding's status (established / to confirm); you still read the worst cases and write
the thesis yourself. Run it first, read `report.md`, then walk the contour:

    pip install -r scripts/requirements.txt
    python -I scripts/fea_report.py backtest.csv --out fea_out \
        --series id --origin origin --date date --actual y --forecast yhat \
        [--history train.csv] [--stated-score 0.91 --stated-metric mase]

It cannot see knowledge that is not in the table or history before the first origin, and
it does not catch leakage of future facts or slices built from the actual; check those
by hand.

## Beat 2: what a clear zone is

A clear zone names a segment, a condition, a direction and a size:

> "We under-forecast newcomer customers in country X on weekends by about 20%; that is
> 6% of rows and 15% of the error." (numbers for illustration)

Compare the vague versions of the same finding:

> "New customers are forecast worse." / "Weekend error is high." / "Country X has a
> high MAPE."

The vague versions are true and useless. They have no direction, so they cannot tell an
over-forecast from an under-forecast. They have no condition, so they mix the bad cases
with good ones. They suggest only one fix, "do something for that segment", which in
practice means tuning. A clear zone already points at a mechanism and therefore at a
test: why weekends, why newcomers, what does the model see for them on a weekend?

More clear zones from the examples, each with its vague twin:

| clear | vague |
|---|---|
| normal days are under-forecast by 7% when the last week of history holds a collapsed day | "small series are forecast worse" |
| the 28-day total of items with mostly-zero days is under-forecast by 84% | "the model is weak on slow movers" |
| weeks when an item's price moves off its origin price: over-forecast when it drops, under when it rises | "the model is bad on promotions" |
| store food sales on the day *before* a holiday are under-forecast by 17-41% (less on days −2 and −3) | "holidays are forecast badly" |
| a year after a break, every series is too low in the calendar window where the break happened | "the model is worse since the break" |

Real data gives many facts and often many zones. Merge the zones that share a mechanism,
rank the theses by their share of the error (or of the decision's cost), keep the few
that matter, and say for each which facts it covers and which it leaves out. A long
list of zones is still beat 1.

A zone usually comes from the case reading, not from a table of segments. The case
reading tells you what condition to define, often a new variable built from the data
(a dip in the last week, the share of zero days, the price change since the origin, the
distance to the next holiday).

## Checking a zone against the data

Show the numbers. A zone that has not been checked is a guess. The checks that usually
matter:

- **Lift**: the zone's share of the error over its share of cases.
- **Not just volume**: the same comparison on scaled error, or against a control drawn
  from outside the zone with the same mix of volume. Small series often look bad in
  scaled error and invisible in absolute error, and big series the reverse. Say which
  view the decision needs.
- **Stability**: the zone holds at each origin or each year, not in one window.
- **Placebo**: random sets of the same size, or the same calendar window in a year
  before the cause existed, give no such gap.
- **A competing explanation tested with data**: the same residual can come from
  different causes. "Dips are real demand drops" predicts that demand stays low; it
  came back, so the dips were censored sales. "Missing knowledge" predicts that a
  different loss on the same features will not help; it removed the bias, so the
  task was wrong, not the knowledge.

Which checks fit, and with which cut-offs, depends on your data. Any number you choose
(a 3% price change, a 60% zero share) is a choice for your case. Say so, and show that
the zone does not depend on the exact value.

Keep the checks on the discovery origins. If you look at held-out results to confirm or
reshape the zone, the final test is no longer clean. If it happened, say so plainly.

## What kind of case it is

Before proposing a fix, name what kind of case you have, because each points to a
different kind of change. Some kinds seen in the examples: the fact is not demand
(censored or broken history); the model solves the wrong task for the decision; the
model has a variable but not the concept behind it; the model lacks information that is
external or not available at forecast time; a regime changed and an old pattern was
learned as a rule; the right volume falls on the wrong dates; the error is a noise
floor that nothing at forecast time can explain. Your case may be none of these.
"Noise floor" and "the information does not exist yet" are hypotheses too, with the
same burden of proof as "polluted": show that siblings and the parent's history carry no
signal and say which external sources you considered; then name the next hypothesis
(intervals, another level of aggregation, an outside source). They are not stops.

**Relations between series deserve special attention.** For hard series, such as
commodity or fuel prices, the series' own history carries almost nothing (no-change is
nearly unbeatable), and relations are most of what you have: a series that leads the
target, a stable link to a series that is easier to forecast, a spread or crack that
reverts. Look for the signal in the residuals: does the target's error correlate with the
related series' *past* moves, or with the gap between them, and does the error have a
direction (toward closing the gap)? In the fuel example, retail lagging wholesale gave a
modest gain. Two cautions from the same work: the gap must exist at forecast time, not
open later; and a spread is only as good as its "usual level". A crack spread whose
5-year norm went stale after 2021 predicted a reversion that never came and failed on
held-out data. And relations are not automatic: in the tourism example, siblings shared
no signal and the honest answer was a noise floor.

**Treat "the history is polluted" as a hypothesis, never as a conclusion.** It is the
easiest excuse to stop working, so it needs the same proof as any other claim. Show
which history points are false and test the competing reading that they are real: in
the sensor example, many sensors collapsing at the same moment, at calm hours, with an
instant rebound, proved dropouts. In a page-view attempt the same-looking spikes were
real attention, and "repairing" them made the forecast worse. Even when the pollution is
real, it may not be what limits the forecast: in the stockout example, repairing the
history gained a fifth of what was predicted. If the pollution is proven, the work goes
on: clean the training target, repair the inputs, score on facts you trust, and measure
how much each part moves the error. Pollution is never a reason to stop the analysis.
Repair counts as new knowledge only when the false points are proven against the data
and the model gets the concept as an explicit input it can use in the future. For
example: a zero streak that is improbable for that series (one usually well above zero,
where the chance of so many zeros in a row is tiny) becomes a "did not operate" flag,
set to 0 in the future except for known long or annual closures; a "recorded from date
X" flag tells the model that zeros before X are unknown, not zero. Setting closed days
to 0, or masking without proof and without a flag, is tuning.

## The hypothesis step

A hypothesis says what the model does not know or does not see, and in what form it
could be given. Forms that appear in the examples: data cleaning or repair of the
history; a target or metric reformulation; a new representation of a variable it
already has (a ratio to its own reference, a distance to an event, days since payday on
a calendar shifted off weekends and holidays); relations to other
series; an event marker; external data. Give two or three alternative forms where they
exist. The comparison between forms is often where the knowledge shows.

**External data of any weight is a legitimate hypothesis.** A weather archive of
hundreds of megabytes, archived weather-model forecasts, national statistics, a
calendar of events: if the zone says the model lacks something from outside, name the
source even if it is large, slow to download, or not available where you are working
now. A modelling run often takes hours; a large download is a small cost next to it. Then ask the honest question: would
this information be available at forecast time, and how good would it be then?

**Why a multiplier is tuning and not knowledge.** A multiplier, a bias shift, a window
length, a fitted constant per segment: each moves the forecast level without telling
the model *which* cases are different or *why*. It is fitted on the past zone and
breaks when the mix changes. It hides the mechanism, so the next analysis starts from
zero. Name the tempting tuning fix in every analysis and, where cheap, measure it, but
only as a reference row: the bar the knowledge hypothesis must beat. It is never the
recommendation and never a form of the hypothesis; the deliverable is the knowledge
hypotheses. If knowledge only ties the bar (see the regime example), say what would
separate them: the error in the zone, other periods or phases, robustness to a change
in mix. If only the tuning fix was measured, beat 3 is unfinished, and you say so.

**A rejected hypothesis is a normal, useful outcome.** Several examples end with the
main hypothesis rejected or much smaller than predicted. Each rejection says
something definite: "siblings carry no shared signal at forecast time, so the error is a
noise floor", "for most newcomers the information does not exist yet". Report it with
the reason and the next hypothesis it points to. Do not quietly swap in the fix that
happened to work on the test.

## When you cannot refit the model

Sometimes you have only forecasts and actuals, or a fixed model you cannot retrain. The
hypothesis is still stated in full, with its predicted effect on the zone. Then run the
cheapest honest check of it: does the proposed variable explain the zone residuals out
of fold (fit on the discovery origins, apply to the others), how strongly does it
correlate with them or rank in a small model on them, does a small surrogate model with
and without it differ? Label this as a proxy, not proof. A multiplier fitted on the same
windows is not a test of a feature. If the given forecasts are too few to split, say so
first; if you build your own replay, mark each claim as from the given forecasts or from
your replay, and treat replay-only zones as candidates.

## Predict, then test

Before the test, write down (in a file, with a timestamp if you can) what should change
if the hypothesis is true: the zone error should drop by roughly so much, the error
outside should not grow, the tuning fix should do less. Then run on the origins you
kept aside. Report overall, zone and outside, against the baseline and the tuning fix,
and compare with the prediction. A gain much smaller or much larger than predicted is
itself information.

## Index of the examples

Grouped by kind of case. Each line: the residual signal that pointed there, and the
outcome. They are illustrations of level, not a catalogue. Your case will probably differ.
Read any two, one positive and one negative, to see the level and how a rejection is
argued. The signal lines show what kind of evidence led there; they are not a lookup
for your case. Read them for the reasoning, not for a fix to copy.

- **Polluted history (the fact is not what we think)**
  - `examples/polluted-history-positive.md`: road-sensor dropouts read as slow traffic.
    Signal: the forecast collapses after a sudden break in recent history while the actual
    is normal at once. **Confirmed**: clean targets + repaired history cut zone error by 59%.
  - `examples/polluted-history-negative.md`: stockouts in fresh food. Signal: over-forecast
    on a collapse day, under-forecast after collapses, with a rebound. **Partly confirmed**:
    the pollution is real but not the limit; the gain is a fifth of the prediction.
- **Relations between series**
  - `examples/relations-positive.md`: retail fuel lags wholesale. Signal: residual tied to
    the leader's past moves and to the margin gap, with a direction. **Confirmed, modest**;
    includes the failed crack-spread attempt.
  - `examples/relations-negative.md`: small tourism series and their siblings. Signal:
    one-month bursts not shared by siblings or parent. **Rejected**: a noise floor.
- **Weak segment: newcomers**
  - `examples/newcomers-positive.md`: fashion launches with partial first weeks. Signal:
    opposite biases that cancel, split by days on sale. **Confirmed, smaller than
    predicted**; adds on top of tuning multipliers.
  - `examples/newcomers-negative.md`: grocery items in their first month. Signal: excess
    error only after matching volume. **Rejected**: the knowledge does not exist yet.
    Held-out hygiene problems labelled.
- **Regime change**: `examples/regime-change.md`: a one-off collapse learned as a season.
  Signal: the forecast moves away from the current level in the calendar window of the
  break, a year later. **Tie with a shorter window overall**; knowledge wins in the zone,
  on holidays and after the level settles.
- **Wrong task**: `examples/wrong-task.md`: median of mostly-zero days vs the total needed.
  Signal: forecast stuck at zero on items that sell; wins the daily metric, loses the
  total. **Confirmed**.
- **Missing concept**: `examples/missing-concept.md`: price present, "relative to usual
  price" absent. Signal: errors where a feature changes; the forecast barely moves when
  the feature is moved by hand. **Confirmed**.
- **External data and availability**: `examples/external-data.md`: temperature for load.
  Signal: error sign follows a driver's change after the origin, grows with horizon.
  **Confirmed under an assumed forecast skill**.
- **Shift in time**: `examples/shift-in-time.md`: holiday pull-forward. Signal:
  opposite-sign residuals on adjacent days around an event, visible only in aggregates.
  **Confirmed, smaller than predicted** for distance to the holiday; "conserve and
  redistribute" rejected.

The code and run notes of the examples are not included in this repository.

## Where analyses usually stop short

- **The analysis ends at beat 1.** Error tables by segment, MAPE by country, a chart of
  residuals, and no thesis. Ask: what one sentence about the model's weakness do these
  facts support?
- **The thesis is vague.** "Newcomers are forecast worse" has no condition and no
  direction, so it can only lead to tuning. Sharpen it until it names a mechanism.
- **"The history is polluted" ends the work.** It is a hypothesis to prove, and even
  when proven the work goes on (see above).
- **The hypothesis is tuning under another name.** A per-segment multiplier, a longer
  window, a bias shift. Name it as the tuning fix and look for the knowledge behind it.
- **The series' own history is all that was examined.** For hard series, look at
  related series before concluding there is nothing to find.
- **The held-out origins were used to shape the zone.** Then the test is not clean; say
  so plainly.

## What a finished analysis contains

Not a form to fill in, but the reader should find each of these.
- **Beat 1:** the worst cases as you read them, each checked in the data.
- **Beat 2:** the zone in one sentence with its numbers and its vague twin; the checks;
  the kind of case and the competing explanation you tested.
- **Beat 3:** a ranked list of the knowledge hypotheses, each with its thesis and how it
  was tested (refit, proxy, or not yet); the tuning fix as a reference bar and why you
  are not proposing it; the alternative forms; the prediction; the held-out result in zone / outside / overall;
  what you would try next; and the signal in the residuals that a reader could look for
  in other data.
