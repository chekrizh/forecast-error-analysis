# Combo builder (template): combine the forms that passed, by a fixed rule. No model runs.

Read `analysis/forms.json`, every `DELIVERY.json`, the validation results, and [EXECUTOR.md](EXECUTOR.md) (the same
build rules apply).

## Rule (fixed in advance)
1. Champion validation score `<CHAMPION_SCORE>`. A form passes if its validation score is below
   `<CHAMPION_SCORE> x (1 - <MARGIN>)`, it is not an oracle (`oracle` in forms.json or `oracle_proxy` in the delivery),
   and its change reaches the model. Nulls never pass. (We used a margin of 1.2%, above the null forms' spread.)
2. Per zone keep only the passing form with the best validation score.
3. COMBO-ALL = all kept forms together on the champion: every kept form's columns, history changes and corrections in
   one task copy, the model run once, post-corrections after it in zone order. Reuse each form's own code from its
   delivery; do not re-implement or retune anything. If two kept forms change the same thing in incompatible ways,
   say so and leave the later one out.
4. Leave-one-out: for each kept form X also build COMBO-NO-<zone of X>, only if 3 or more forms are kept (with 2, each
   leave-one-out equals a single form already validated). Skip a leave-one-out whose model input equals one already
   measured.
5. Offline check as in EXECUTOR.md, plus: each combo's input columns equal the single forms' columns, and the
   [TESTPACK.md](TESTPACK.md) checks pass.
6. Deliver each combo like a form (`"kind": "COMBO"`, `"members": [...]`) and queue it. COMBO-ALL first.
If no form passes, say so and deliver nothing.
