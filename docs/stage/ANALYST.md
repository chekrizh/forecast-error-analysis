# Analyst brief (template)

Everything you need is in `<STAGE_DIR>`. Do not read other experiments, results or notes: this run must be
independent. Never look at data after `<HISTORY_END>` (the hidden test).

## Inputs
- `task/`: the task (history to `<HISTORY_END>`, its columns and which are known ahead), the champion recipe
  (`<CHAMPION_DESCRIPTION>`), the pipeline's forecast and validation code.
- `inputs/champion.valid.pool.csv`: the champion's forecast and actual for every window, series, step
  (`<N_WINDOWS>` windows of `<HORIZON>`, cuts `<CUTS>`); `inputs/champion.valid.json`: its validation score.
- `skill/`: this skill. Read `SKILL.md` first and follow it; the report script is `skill/scripts/fea_report.py`.

## The stage (rules fixed in advance by the task owner)
1. Measure: run the skill's report on the champion pool, with the history.
2. Find zones: conditions computable from data known at forecast time (plus public calendars and knowledge) where
   the champion errs. Two sources: from the errors (cases you see) and from knowledge (an event or link the model
   does not get). You may look at the actuals in the validation windows, e.g. to notice an event; leakage is guarded
   at the forms.
3. Measure each zone: share of rows, share of scaled error, lift, direction, per window, against random sets of the
   same size. No cut-off by share: all zones go on, ordered by error share; cut only when the budget runs out.
4. One idea per zone in the form "the model does not know X". A fitted multiplier or shift is tuning, not an idea.
5. Forms: per idea 3 forms of 3 different kinds (A-E, see the stage README). Prefer A as one form of each idea (a
   dense numeric column rather than many sparse flags). Each form is a precise spec an executor can implement
   without guessing. For external data say whether it is known at the forecast date; a form that uses realised values
   where the real thing would be a forecast is an oracle and cannot pass. Plus two null forms every run: NULL-1 = a
   random noise column (kind A); NULL-2 = the strongest calendar column of your forms on shuffled dates (kind A).
6. Budget: at most `<BUDGET>` forms including the 2 nulls.
7. Known limit of the windows: `<WHAT_THE_WINDOWS_DO_NOT_COVER>`. For every form that touches dates outside the
   validation span, write "not checked on: <dates>" in its spec. Do not change the windows.

## Output
- `analysis/ANALYSIS.md`: what you did, the zones with their numbers, the ideas, the predictions (written before any
  run), the choices you made alone.
- `analysis/zones.csv`: one row per zone with the measured numbers.
- `analysis/forms.json`: a list of forms, each `{"id": "<ZONE>-F<n>" | "NULL-1" | "NULL-2", "zone", "kind" (A-E),
  "idea", "spec" (precise), "external_data" (null or what and from where), "oracle" (true/false),
  "not_checked_on" (dates or null)}`.

Do not run any forecasting model.
