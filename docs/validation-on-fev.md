# Validation of the stage on three public tasks

We ran the [error-analysis stage](stage/README.md) on three tasks of the public
[fev benchmark](https://huggingface.co/datasets/autogluon/fev_datasets), each time from a fixed champion forecast of
an automated forecasting pipeline. The score is fev MASE on the benchmark's hidden test windows, which no agent in
the stage saw. All percentages are against the champion on the same windows (negative = better).

## Summary

| Task | Run | Champion test | Stage output on test | Windows better | Validation gain of the same output |
|---|---|---|---|---|---|
| rohlik_orders_1D (daily orders, 7 warehouses) | early manual run | 1.198 | **-13.3%** (combo of 4 forms) | n/a | -7.8% |
| favorita_transactions_1D (daily transactions, 51 stores) | manual run | 0.913 | **-2.8%** (combo of 4 forms) | 8 of 10 | -5.6% |
| favorita_transactions_1D | autonomous run | 0.913 | **-2.5%** (combo of 2 forms) | 8 of 10 | -4.3% |
| epf_de (hourly day-ahead electricity price) | autonomous run, short | 0.704 | **-0.6%** (combo of 2 forms) | 14 of 20 | -5.6% |

"Manual" means the stage steps were run one by one with people choosing what to run next; "autonomous" means the
analyst, executors, combo builder and runners followed the fixed briefs with no one in between. The epf_de run was a
safety check on a task without retail-calendar structure, with a budget of 15 forms instead of 40.

## What held on all three

1. **The gain comes from combining independent ideas, not from one form.** Single forms gave -1.0% to -1.7% on the
   favorita test; the combos -2.5% to -2.8%.
2. **The null forms stay in the noise.** A random column and a calendar column on shuffled dates moved the test score
   by -0.1% to +0.7% and never passed the 1.2% validation margin.
3. **The gate keeps harmful forms out, unless the validation lacks the event.** On epf_de the gate rejected forms that
   were +14% and +17% worse on validation. On favorita two holiday forms passed and were +8% to +9% worse on the test:
   Christmas was only in the test windows.
4. **The validation gain shrinks on the test.** About half on favorita (6 windows of 28 days), about ten times on
   epf_de (5 windows of 24 hours). A short validation makes the gate noisy.
5. **The zone's share of the error does not predict which idea helps.** On favorita the heaviest zone (paydays, 29%
   of the error) gave -1.0%, new stores (20%) gave nothing, long weekends (17%) gave the best single form.
6. **The autonomous run reproduced the manual one.** On favorita the analyst found the same two independent ideas
   (long weekends and holiday blocks, paydays) and the combo landed within 0.3 points of the manual result.

## Per task

### favorita_transactions_1D, autonomous run
Champion: TimesFM-3 0.8 + Chronos-2 0.2, validation 0.5560 on 6 windows x 28 days (May-October 2016).
Analyst: 9 zones, 29 forms (27 + 2 nulls). Validation: 4 forms passed.

| Form | Idea | Validation | Test |
|---|---|---|---|
| HOLBLOCK-F1 | position inside long weekends and holiday blocks (column) | -3.0% | -1.6% (7 of 10) |
| PAYDAY-F3 | days since the pay event (column) | -1.3% | -1.0% (8 of 10) |
| HOLBLOCK-F2 | holiday-block variant | -1.8% | +0.5% |
| DEST-F2 | same columns as HOLBLOCK-F1 plus a static column the models ignore | -3.0% | identical to HOLBLOCK-F1 |
| COMBO-ALL | PAYDAY-F3 + HOLBLOCK-F1 | -4.3% | **-2.5% (8 of 10)** |
| NULL-1 / NULL-2 | random column / shuffled calendar column | 0.0% / -0.1% | -0.1% / +0.7% |

Oracle forms (dates taken from actuals) scored -3.0% on validation and were excluded by the rule.

### epf_de, autonomous short run
Champion: AutoCES with the load and wind+solar forecasts as covariates, validation 0.4465 on 5 windows x 24 hours
(7-11 December 2017). Analyst: 4 zones (wind+solar sensitivity 60% of the error, morning ramp after the weekend 20%,
peak residual load 12%, Christmas from knowledge), 14 forms. Validation: 3 forms passed.

| Form | Idea | Validation | Test |
|---|---|---|---|
| Z3-F3 | hinge on the national residual load (public ENTSO-E load forecast) | -3.2% | -1.6% (7 of 20) |
| Z3-F1 | same hinge on the task's own columns | -2.1% | -0.8% (9 of 20) |
| Z1-F2 | correction of the wind+solar slope | -1.3% | +0.2% (9 of 20) |
| COMBO-ALL | Z3-F3 + Z1-F2 | -5.6% | **-0.6% (14 of 20)** |
| NULL-1 / NULL-2 | random column / shuffled calendar column | -0.1% / -0.0% | -0.1% / -0.0% |

Safety criteria written before the run: nulls do not pass; the stage's output is not worse than the champion by more
than 1% on the test. Both held.

### rohlik_orders_1D, early manual run
Champion validation 1.3146, test 1.1976. Four forms from four zones (holidays, school breaks, events, a Fourier
season) combined: validation -7.8%, test -13.3%. The best single form (holidays) gave -7.6% on the test. A form
"days since a warehouse opened" that had looked strong earlier gave 0.0% / +0.4% once its fine-tune was removed:
the earlier gain came from the fine-tune, not from the column.

## Engineering notes
- Post-corrections on the cached champion forecast reproduce the full validation score exactly (8 of 8 forms checked)
  in seconds instead of a model run.
- With three cloud machines sharing a queue the favorita run took about 5.5 hours end to end; most of it is model runs
  for validation and test.
