# forecast-error-analysis

An agent skill for reading the backtest errors of a time-series forecasting model: where it is wrong, why,
and what new knowledge (not parameter tuning) could fix it. It comes with a deterministic report script that
runs the mechanical checks the same way every time and sets the status of each finding.

One metric number says how wrong a model is, not where or why. The skill walks the agent through three beats:

1. **Describe the errors.** Recompute the stated score, check that the forecast is what it claims to be, read
   the worst cases one by one.
2. **State a clear zone.** A plain, checkable statement ("stores closed at the origin and reopening inside the
   horizon are forecast at zero"), checked against the data with placebo slices and a competing explanation.
3. **Derive a hypothesis with new knowledge** and test it in several forms on origins kept aside: a feature,
   a post-forecast correction, a history change, external data. An idea is never "rejected" after one form,
   only "not confirmed in forms X".

Works with any forecast-vs-actual table from a rolling-origin backtest (series x origin x step), with or
without the training history.

## Install

With the [skills CLI](https://github.com/vercel-labs/skills) (Claude Code, Codex, Cursor, OpenCode and other
agents):

```bash
npx skills add chekrizh/forecast-error-analysis
# or for one agent only
npx skills add chekrizh/forecast-error-analysis --skill forecast-error-analysis -a claude-code
```

By hand: copy `skills/forecast-error-analysis/` into your agent's skills folder, e.g.
`~/.claude/skills/forecast-error-analysis/` or `.claude/skills/forecast-error-analysis/` in a project.

The report script needs Python 3.10+:

```bash
pip install -r skills/forecast-error-analysis/scripts/requirements.txt   # in a clone
pip install -r .claude/skills/forecast-error-analysis/scripts/requirements.txt   # after npx install for Claude Code
```

On macOS LightGBM needs OpenMP: `brew install libomp`.

## Use

Ask the agent in plain words, for example "analyse the forecast errors in backtest.csv", "why is the forecast
off on holidays", "what should we try next to improve the model", "разбери ошибки прогноза".

The report script can also be run on its own:

```bash
python -I skills/forecast-error-analysis/scripts/fea_report.py backtest.csv --out fea_out \
    --series id --origin origin --date date --actual y --forecast yhat
```

Input: one row per series x origin x step with the actual and the forecast (CSV or Parquet). Columns are
guessed when not given. Useful options:

| Option | What it adds |
|---|---|
| `--history train.csv` | facts before the first origin, for the error scale and the history checks |
| `--stated-score 0.91 --stated-metric mase` | checks that the table reproduces the score claimed for the model |
| `--reference other.csv` | compares with forecasts of the same model made another way |
| `--model-inputs price,promo` | input columns the model is said to use |
| `--covariates a,b` | columns to keep as traits even if their names look after-the-fact (other columns are sliced anyway) |
| `--after-fact a,b` | columns observed after the origin: left out of slices and models |
| `--quantiles q10,q90` | coverage checks for interval forecasts |

Output in `fea_out/`: `report.md` (for the reader), `report.json` (for tools), `worst_points.csv`.
`python -I fea_report.py --help` lists all options.

## The stage around the skill and how it was validated

The skill guides one analyst. [docs/stage/](docs/stage/README.md) describes the stage we built around it (analyst,
one executor per hypothesis form, a fixed gate, a combo rule, a hidden test), with generic briefs for each role.
[docs/validation-on-fev.md](docs/validation-on-fev.md) has the results on three public fev tasks: -2.5% to -13.3%
on the hidden test on retail-like tasks, -0.6% on electricity prices, with null forms always in the noise.

## What the script does and does not do

It does: input sanity (stated score, forecast identity, overlapping windows, units), comparison with the
seasonal naive, slices by calendar, step, level and covariates with fake-trait placebo shuffles, overall sign
and coverage, time structure, hot dates where all series err together, per-series change points, small error
models, and a status per finding (established / to confirm) from early origins, late origins and
"without the worst".

It does not: see knowledge that is not in the table (events, closures, announcements), read history before
the first origin unless given `--history`, catch leakage of future facts into the forecast, or catch slices
built from the actual. Once the report is written the exit code is 0 whatever it found; read the report. These limits are why the skill keeps the
analyst (human or agent) in the loop.

## Layout

```
skills/forecast-error-analysis/
  SKILL.md        the protocol the agent follows
  examples/       worked cases (missing concept, external data, newcomers, shift in time, ...)
  scripts/        fea_report.py + fea_lib/, requirements.txt
tests/            unit tests for the script
```

## Tests

```bash
pip install -r skills/forecast-error-analysis/scripts/requirements.txt pytest
python -I -m pytest -q tests
```

## License

Copyright 2026 the forecast-error-analysis authors. Apache-2.0, see [LICENSE](LICENSE). Changes by version: [CHANGELOG.md](CHANGELOG.md).
