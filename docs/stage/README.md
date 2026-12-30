# The error-analysis stage: from a champion forecast to tested hypotheses

The skill tells one agent how to read errors and derive hypotheses. This folder describes the **stage** around it:
who does what, in which order, what each step hands over, and the fixed rules that decide which hypotheses pass.
It is what we ran on three public forecasting tasks ([results](../validation-on-fev.md)). The templates here are
generic: fill in the placeholders (`<...>`) for your task and pipeline.

## Flow

1. **Analyst** (one agent per champion, [ANALYST.md](ANALYST.md)). Gets the champion's validation forecast and actuals
   (series x window x step), the training history and the task. Runs the skill's report, reads the worst cases, states
   zones, one idea per zone ("the model does not know X"), and three **forms** per idea, each of a different kind.
   Adds two null forms. Writes `ANALYSIS.md`, `zones.csv`, `forms.json`. Runs no model.
2. **Executors** (one agent per form, in parallel, [EXECUTOR.md](EXECUTOR.md)). Implement exactly one form on a
   copy of the champion's task, check it offline with a stub forecast, package it so it survives the hidden-test data
   path ([TESTPACK.md](TESTPACK.md)), deliver an archive plus `DELIVERY.json`. Run no model.
3. **Validation** (code, no agent). Each delivered form runs the pipeline's own validation. Forms that only correct the
   champion's output may reuse the cached champion forecast (seconds instead of a model run).
4. **Gate** (code): a form passes if its validation score beats the champion by more than a fixed margin, it is not an
   oracle, and the change reaches the model. Null forms never pass and show the noise level.
5. **Combo** (one agent, [COMBO.md](COMBO.md)): the best passing form per zone, combined by a fixed rule; leave-one-out
   combos when three or more forms are kept. Validated like a form.
6. **Hidden test** (code): passing forms, nulls and the combos, on windows no one in the stage has seen.

## Why the parts are split this way

- The analyst never sees test results or other experiments: its zones must come from the validation errors and from
  knowledge, not from what is known to work.
- The executor implements a precise spec and decides nothing. Where we gave loose text, two executors built different
  things; precise specs were reproduced byte for byte.
- The gate and the combo rule are fixed before any result is seen. A zone's share of the error sets only the order of
  work, never a cut-off: in our runs the heaviest zone was often not the one that helped.
- An idea is never "rejected" after a form fails, only "not confirmed in forms X, Y, Z".

## Form kinds

| Kind | What changes | Example |
|---|---|---|
| A | a new known-ahead column fed to the model | days to the next long weekend |
| B | a post-correction of the forecast, keyed to the event | hinge correction above a load threshold |
| C | a history change (cleaning or marking) | holiday days in the context replaced by the same hours a week earlier |
| D | external data | national load forecast from a public source |
| E | model structure | weekly season instead of daily |

A form that uses realised values where the real thing would be a forecast is an **oracle**: it may be measured, but
it cannot pass.

## Lessons that are built into the templates

- A form must rebuild its columns from raw data inside the task's own preparation step: a hidden test that re-runs
  preparation per window drops hand-made columns. The preparation step may be copied alone into a temp folder, so it
  must find the form's code through the task folder (an environment variable or the working directory).
- Check that the change reaches what the model actually uses. A static column the model ignores gave a score byte
  identical to another form and passed the gate as if it were a separate result.
- Validation windows that do not contain an event present in the test cannot judge forms about that event. Forms
  touching such dates carry "not checked on: <dates>". In one run a holiday form passed validation and was +8-9%
  worse on the test because Christmas was only in the test.
- Expect the validation gain to shrink on the test: about half on 6 x 28-day windows, about ten times on 5 x 24-hour
  windows.
