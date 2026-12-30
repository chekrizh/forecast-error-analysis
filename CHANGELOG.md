# Changelog

## 0.2.1 (2026-12-30)

- Fix: the report crashed (IndexError) when a series with a constant actual (e.g. all zeros) was not the last one;
  series codes are now re-numbered after such series are dropped. Test:
  `test_all_zero_series_in_the_middle_is_dropped_without_crash`.
- Docs: `docs/stage/` (the stage around the skill, generic briefs for analyst, executor, test packaging, combo) and
  `docs/validation-on-fev.md` (results on three public fev tasks).

## 0.2.0 (2026-12-29)

Public release fixes: the Scale line names the history file when it was used; the history consistency check says "not checked" when the two files share no dates; tests clean their temp folder.

Changes against fea-report 0.1, after an independent review of the code against the protocol.

Tests: `tests/test_review.py`
(23 tests; `python -I -m pytest -q tests`).
Nothing was rewritten: the engine, the status rule and the report layout are the same; changed lines carry a
comment that says why.

### Fixes
1. `fea_lib/engine.py` `Ctx.faker`, perm `date` / `day`: a trait that stays the same over a run of neighbouring
   dates (month, quarter, a slow per-date column) is shuffled by whole runs, not date by date. Before: 19 of 20
   clean simulated backtests got an "established" month; after: 0 of 20.
   Test: `test_month_is_shuffled_by_whole_runs`, `test_clean_backtest_..._no_established_calendar_slice`,
   `test_real_month_effect_is_still_found`.
2. `engine.py`, perm `step_origin`: binned steps (horizon above `max_cat_levels`) are moved by a cyclic shift per
   origin, so a fake bin is still a block of neighbouring steps. New perm `step_shift` for the trend along the
   horizon (`tests.horizon_trend`). Test: `test_binned_steps_are_shifted_as_blocks`.
3. `engine.py` `binstats`: a bin with fewer than `min_bin_rows` rows in a row set (all / early / late) has no
   statistic there, real or fake. `tests.zscore`: a check whose shuffled statistic hardly changes, or exists in
   fewer than half of the shuffles, is not tested. `status.py`: a check whose shuffled z-scores have a tail beyond
   `null_tail_max` is kept out of the common bound and cannot be "established". Before, such checks raised the
   bound for every check. Test: `test_constant_forecast_still_shows_the_weekday`.
4. `tests.common_dates`: with few series the bound for a "hot" date equalled the largest possible value, so the
   list was always empty ("0 dates stand out" on 12 and on 7 series). Now the dates where all series agree are
   counted against the same count on shuffled data and listed. Test: `test_hot_dates_are_listed_with_few_series`.
5. `prep.build_traits`: day of month is kept day by day (up to 31 bins) instead of 5 quantile bins.
   Test: `test_single_day_of_month_is_a_bin`.
6. `tests.block_t_test` (overall sign, coverage): under overlapping windows only steps up to the stride are
   used; with fewer than 3 origins in the early or late part (dates stand in as blocks) the check cannot be
   "established". Test: `test_two_origins_cannot_establish_the_overall_sign`, `test_overlap_is_measured_and_warned`.
7. `load.parse_time`: time stamps with UTC offsets keep the local wall-clock time (before: converted to UTC,
   which moved daily stamps to the day before; mixed offsets crashed). Test:
   `test_time_stamps_with_summer_time_offsets_keep_the_local_day`.
8. `fea_report.py`: an input whose actual is constant in every series stops with a message (before: IndexError).
   Test: `test_all_zero_actual_stops_with_a_message`.
9. `models._rules`: tree rules are written with bin labels ("temp = 25.8..40.8"), not bin numbers
   ("temp > 3.5"). Test: `test_tree_rules_are_written_with_bin_labels`.
10. `report.py`: the worst-case table had one header cell too many without grouping columns; private `_` keys of
    `info` are not written to JSON. `load.py`: the note about duplicate rows said "averaged" (the first is kept).
    `fea_report.py`: dead code removed (`gs`, `T.swaps and`). `.dt.dayofweek` -> `.dt.day_of_week` (deprecated).

### Additions (all in `fea_lib/extras.py` unless said; they set no status)
- `--history FILE [--history-date --history-value]`: facts before the windows. Used for the scale (textbook MASE),
  history length / state at origin, the seasonal-naive benchmark, and two new traits: `last_year_move` (how the
  same dates moved a year ago) and `<event>_share_before_origin` (how much of an event sat in the level window
  before the origin). Tests: `test_history_gives_the_textbook_mase_scale`, `test_history_traits_...`.
- `--stated-score X --stated-metric M`: the stated score recomputed in every usual way (5 averagings; MASE with
  seasonal and lag-1 scale); "REPRODUCED" / "NOT REPRODUCED" with the closest value. Test:
  `test_stated_score_reproduced_and_not`.
- Identity of the forecasts, always on: steps vs dates, origin vs first date, forecast = actual, flat windows,
  two series with one forecast, negative forecasts, level ratio, incomplete windows, forecast = seasonal naive /
  last value, re-forecast dates that never change, actual vs history file. `--reference FILE`: row-by-row
  comparison with a reference forecast of the stated model. `--model-inputs a,b`: how the fact and the forecast
  move with each input column; a declared input that does not move the forecast is flagged. Tests:
  `test_identity_checks_...`, `test_reference_forecast_...`, `test_declared_input_...`.
- Overlap of windows: measured directly (share of series-dates forecast from several origins, rows per
  series-date), a WARNING line that says which checks are protected and which are not, revision numbers.
  Test: `test_overlap_is_measured_and_warned`.
- Slice by the actual: shown next to the same slice on a clean redraw, with the warning text.
  Test: `test_slice_by_actual_is_shown_as_regression_to_the_mean`.
- Input columns (covariates) are crossed with the grouping keys (`tests.run_slices`).
  Test: `test_covariate_is_sliced_inside_groups`.
- Shape of the errors: Gini, share of the worst 1% / 10% of points, tails, error size vs forecast level; error
  after summing over a window and over series; `worst_points.csv` (20 worst points) with every run.
- Report: section "Is the input what it is said to be"; "FEW series / origins" mark by the protocol's rough guide
  (status is not changed by it); section "Shape of the errors and what not to conclude".

### New thresholds (config.py, each with its reason in the comment)
`max_dom_levels`, `run_min_mean_len`, `null_tail_max`, `max_null_ties`, `min_null_draws`, `identity_rel_tol`,
`identity_warn_share`, `identity_equal_warn`, `identity_level_ratio`, `reference_rel_tol`, `response_min`,
`few_units`, `worst_points_kept`.


## 0.1.0

First version: deterministic report (slices with placebo checks, time structure, error models, status rule) and the skill protocol.
