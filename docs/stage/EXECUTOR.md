# Executor brief (template): implement ONE form exactly as specified, check offline, deliver. No model runs.

Folder: `<STAGE_DIR>`. Your form: the entry with your FORM id in `analysis/forms.json`; zone context in
`analysis/ANALYSIS.md`. Do not read other forms' deliveries or any results.
The spec is the spec: implement exactly it, no tuning, no parameter search. If a detail is open, choose one sensible
value and write it down.

## Rules
- Apply the form to the champion (`task/<CHAMPION_RECIPE>`). Keep its models and settings otherwise.
- Never look at data after `<HISTORY_END>`. Use only data known at each window's cut.
- External data: public sources only, values published before the cut; if only realised values exist where the real
  thing would be a forecast, use them and set `"oracle_proxy": true`. External files go inside the task folder
  (`hyp/ext/`) and cover the hidden-test dates where the source has them.
- Never start the forecast or validation code. Child processes must die with their parent.

## Steps
1. Copy the task to a build folder. Read the task description, the champion recipe and the recipe reference.
2. Implement `recipes/hyp.yaml` (the champion recipe, changed) and, if a recipe key cannot express it,
   `hyp/forecast.py` with the forecast script contract. A post-correction (kind B) runs the unchanged champion first
   and then corrects its output; then set `"champion_forecast_unchanged": true`.
3. New columns are built by the task's own preparation step: call your builder at its end, so that re-running
   preparation from raw data reproduces your data files. See [TESTPACK.md](TESTPACK.md) for the checks.
4. Offline check (no model): build a fake window from history in the layout the validation writes, run only your
   column-building or correction code on it with a stub forecast (e.g. seasonal naive), print a few rows. It must not
   crash on any validation cut nor on hidden-test dates up to `<TEST_END>`.
5. Set `"model_input_changed"`: does the change reach what the model actually uses? (A static column the model
   ignores does not.) If false, deliver but do not queue.
6. Deliver one archive of the task folder plus `DELIVERY.json`: `form, zone, kind, implemented_as (2-4 sentences),
   external_data, oracle_proxy, recipe, forecast_script, champion_forecast_unchanged, model_input_changed,
   offline_check, test_packaging, test_packaging_check, valid_ready, parameters_chosen, deviation_from_spec, notes`.
   Queue it for validation only if `valid_ready` and `model_input_changed`.

Final message: 3 lines (what you built, offline check, deviations).
