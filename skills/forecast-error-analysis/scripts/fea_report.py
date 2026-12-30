"""Deterministic forecast-error report from a backtest table (actual vs forecast per series x origin x step).

Usage:
  python -I fea_report.py INPUT.parquet|csv --out OUTDIR [--series COL ...] [--origin COL] [--step COL]
        [--date COL] [--actual COL] [--forecast COL] [--quantiles q10,q90] [--covariates a,b]
        [--after-fact a,b] [--exclude a,b] [--season N] [--seed 0] [--reps 200]
        [--history FILE [--history-date COL] [--history-value COL]]   facts before the windows (training history)
        [--stated-score X [--stated-metric mase|mae|rmse|mape|smape|wape]]   the score from the model's table
        [--reference FILE [--reference-col COL] [--reference-tol 1e-6]]   forecasts of the stated model made another way, to compare
        [--model-inputs a,b]   input columns the model is said to use
Writes OUTDIR/report.md, report.json and worst_points.csv. The reader explains the findings; the code sets their
status.
"""
import argparse
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from fea_lib import load, prep, tests as T, models, status, hints as H, report, extras as X
from fea_lib.config import THRESHOLDS as TH
from fea_lib.engine import Ctx


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("--out", required=True)
    p.add_argument("--series", nargs="+", default=None, help="series key column(s)")
    for k in ("origin", "step", "date", "actual", "forecast"):
        p.add_argument("--" + k, default=None)
    p.add_argument("--quantiles", default=None, help="comma-separated quantile columns (levels read from names)")
    p.add_argument("--covariates", default=None, help="columns to keep as traits even if their names look after-the-fact")
    p.add_argument("--after-fact", default=None, help="columns observed after the origin: left out of slices and models")
    p.add_argument("--exclude", default=None, help="columns to ignore")
    p.add_argument("--season", type=int, default=None, help="season length in steps (default: from the frequency)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reps", type=int, default=None, help=f"shuffles per test (default {TH['reps']})")
    p.add_argument("--history", default=None, help="file with facts before the windows (series key(s), time, value): "
                   "used for the scale, the history traits, the naive benchmark and the last-year trait")
    p.add_argument("--history-date", default=None)
    p.add_argument("--history-value", default=None)
    p.add_argument("--stated-score", default=None, help="the score stated for this forecast (e.g. 0.614): recomputed here")
    p.add_argument("--stated-metric", default="mase", choices=["mase", "mae", "rmse", "mape", "smape", "wape"])
    p.add_argument("--reference", default=None, help="file with reference forecasts of the stated model (same keys)")
    p.add_argument("--reference-col", default=None)
    p.add_argument("--reference-tol", type=float, default=None,
                   help=f"relative difference counted as equal (default {TH['reference_rel_tol']:g})")
    p.add_argument("--model-inputs", default=None, help="comma-separated input columns the model is said to use")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def read_any(path):
    if path.endswith(".parquet") or path.endswith(".pq"):
        return pd.read_parquet(path)
    if path.endswith(".csv") or path.endswith(".csv.gz") or path.endswith(".txt"):
        return pd.read_csv(path, low_memory=False)
    raise SystemExit(f"unknown file type: {path} (use .parquet or .csv)")


def main(argv=None):
    a = parse(argv)
    t0 = time.time()
    if a.reps:
        TH["reps"] = int(a.reps)
    os.makedirs(a.out, exist_ok=True)
    log = (lambda *x: None) if a.quiet else (lambda *x: print(*x, file=sys.stderr, flush=True))
    raw = read_any(a.input)
    raw = raw.reset_index(drop=True)
    for c in raw.columns:
        if str(raw[c].dtype) == "category":
            raw[c] = raw[c].astype(str).where(raw[c].notna(), None)
    notes = []
    R, avail, n1 = load.detect_roles(raw, a)
    notes += n1
    rest, left_out = load.classify_rest(raw, R, avail, a, notes)
    series_cols = load.choose_series(raw, R, rest, a, notes)
    rest = [c for c in rest if c not in series_cols]
    d, info = prep.build(raw, R, series_cols, a, notes)
    info["n_rows_in"] = len(raw)
    if len(d) == 0:
        raise SystemExit("no usable rows")
    d, sub_msg = prep.subsample_series(d, notes)
    info["subsample"] = sub_msg
    info = prep.design(d, info)
    hist, info["history"] = None, None
    if a.history:
        hist, info["history"] = X.load_history(read_any(a.history), a, R, series_cols, d, info, notes,
                                               event_cols=[c for c in rest if c not in series_cols])
    d = prep.scale_and_history(d, info, notes, hist)
    # a series dropped above (undefined scale) leaves a hole in the sid codes; Ctx.S = max+1 and the label arrays
    # (one per present sid) would then disagree. Re-code sid densely in d, the facts and the history.
    kept = np.sort(d["sid"].unique())
    if len(kept) and kept[-1] + 1 != len(kept):
        recode = pd.Series(np.arange(len(kept)), index=kept)
        d["sid"] = d["sid"].map(recode).to_numpy()
        f = info["_facts"]
        f = f[f["sid"].isin(kept)].copy()
        f["sid"] = f["sid"].map(recode).to_numpy()
        info["_facts"] = f
        if hist is not None:
            hist = hist[hist["sid"].isin(kept)].copy()
            hist["sid"] = hist["sid"].map(recode).to_numpy()
    if len(d) == 0:
        raise SystemExit("no usable rows: the scale of every series is undefined (the actual is constant, e.g. all "
                         "zeros), so no scaled error can be computed")
    info = prep.design(d, info)
    d = prep.errors(d, info)
    d = prep.split_early_late(d, info)
    # checks of the input itself (no shuffles; they set no status)
    d = X.add_naive(d, info)
    if hist is not None:
        d = X.add_last_year(d, info, notes)
        d = X.add_event_history(d, info, hist)
    info["overlap_facts"] = X.overlap_facts(d, info)
    info["identity"] = X.identity_checks(d, info, R, info["history"])
    info["naive_benchmark"] = X.naive_benchmark(d, info)
    info["score_variants"] = X.score_variants(d, info)
    info["score_check"] = X.score_check(d, info, a.stated_score, a.stated_metric) if a.stated_score else None
    info["reference"] = X.reference_check(d, read_any(a.reference), a, R, series_cols, info) if a.reference else None
    info["actual_slice"] = X.actual_slice(d, a.seed)
    info["residual_shape"] = X.residual_shape(d)
    info["aggregation"] = X.aggregation(d)
    X.worst_points(d, TH["worst_points_kept"]).to_csv(os.path.join(a.out, "worst_points.csv"), index=False)
    # series-level key components are groups too
    cand = list(rest)
    if len(series_cols) > 1:
        cand = series_cols + cand
    log(f"[fea] {len(d)} rows, {info['n_series']} series, {info['n_origins']} origins; building traits")
    traits, groups, skipped = prep.build_traits(d, info, cand, raw, notes)
    info["aliases"] = [f"{t.name} = {', '.join(t.alias)}" for t in traits if t.alias]
    declared = [c for c in (a.model_inputs or "").split(",") if c] if a.model_inputs is not None else None
    for c in declared or []:
        if c not in raw.columns:
            notes.append(f"--model-inputs: '{c}' is not a column of the input; whether it moves the forecast cannot be checked")
    info["responses"] = X.responses(d, traits, declared, info)
    info["declared_inputs"] = declared
    info["declared_missing"] = [c for c in (declared or []) if c not in raw.columns]
    # time budget: about 2.7e-8 s per row x trait x shuffle on one core (measured); fewer shuffles if needed
    n_cell_sets = len(groups) * sum(t.unit == "point" and t.source in ("calendar", "event", "step", "covariate") for t in traits)
    est = 2.7e-8 * len(d) * (len(traits) + 1.5 * n_cell_sets) * TH["reps"]
    if est > TH["time_budget_s"] and not a.reps:
        TH["reps"] = int(max(TH["min_reps"], TH["reps"] * TH["time_budget_s"] / est))
        notes.append(f"shuffles reduced to {TH['reps']} per test to stay within the time budget")
        info["reps_reduced"] = TH["reps"]
    ctx = Ctx(d, info, a.seed)
    tests = []
    log(f"[fea] slices: {len(traits)} traits, groups {list(groups)}")
    tests += T.run_slices(ctx, traits, groups, d)
    n_slice = sum(t.family == "slice" for t in tests)
    n_cell = sum(t.family == "cell" for t in tests)
    log(f"[fea] time checks ({time.time() - t0:.0f}s)")
    hints = {}
    time_tests = []
    time_tests += [T.overall_bias(ctx, d)]
    time_tests += T.coverage(ctx, d)
    time_tests += T.horizon_trend(ctx, d)
    time_tests += T.runs(ctx, d)
    time_tests += T.common_dates(ctx, d, hints)
    series_tests = T.series_bias(ctx, d) + T.breaks(ctx, d) + T.swaps(ctx, d)
    tests += time_tests + series_tests
    log(f"[fea] error models ({time.time() - t0:.0f}s)")
    mt, model_info = models.error_models(ctx, d, traits)
    tests += mt
    fw, n_valid = status.assign(tests, ctx.has_late)
    log(f"[fea] hints ({time.time() - t0:.0f}s)")
    group_cols = [g for g in groups if g != "series"]
    for g in group_cols:
        if g in raw.columns:
            d[g] = raw[g].to_numpy()[d["_row"].to_numpy()]
    h = H.hints(d, info, group_cols)
    h.update(hints)
    # header texts
    q = R["quantiles"]
    roles_txt = (f"series = {series_cols or 'one series'}, origin = '{R['origin'] or 'derived'}', step = "
                 f"'{R['step'] or 'derived'}', time = '{R['date'] or 'derived'}', actual = '{R['actual']}', "
                 f"forecast = '{R['forecast']}'" + (f", quantiles = {list(q)}" if q else "")
                 + (f"; groups (constant within a series): {group_cols}" if group_cols else "")
                 + (f"; other traits: {[c for c in cand if c not in group_cols]}" if [c for c in cand if c not in group_cols] else "")
                 + (f"; left out: " + ", ".join(f"'{k}' ({v})" for k, v in left_out.items()) if left_out else ""))
    covs = [c for c in cand if c not in group_cols and c not in series_cols]
    info["covariates_txt"] = ((f"{covs}: the input does not say whether the backtest used actual values or values known "
                               "at the origin; a slice on a covariate means different things in the two cases."
                               if covs else "none besides the calendar.")
                              + (f" Left out as observed after the fact: {[k for k, v in left_out.items() if 'after' in v]}."
                                 if any('after' in v for v in left_out.values()) else ""))
    mae = lambda m: float(d.loc[m, "abs_serr"].groupby(d.loc[m, "sid"]).mean().mean()) if m.any() else float("nan")
    info["mase_all"] = mae(np.ones(len(d), bool))
    info["mase_early"] = mae(d["sub"].to_numpy() == 0)
    info["mase_late"] = mae(d["sub"].to_numpy() == 1)
    n_time = len(time_tests)
    info["test_counts"] = (f"{n_slice} slice bins, {n_cell} cells trait x group, {n_time} time checks, "
                           f"{len(series_tests)} per-series checks, {len(mt)} error models")
    # clean line
    clean = []
    names_with_find = {t.info.get("trait") for t in tests if t.status != "clean" and t.family in ("slice", "cell")}
    clean_traits = [t.name + ("=" + "=".join(t.alias) if t.alias else "") for t in traits if t.name not in names_with_find]
    for t in time_tests:
        if t.status == "clean":
            clean.append(t.title)
    for kind, word in (("series_bias", "one-sign error per series"), ("break", "breaks per series"),
                       ("swap", "swapped series")):
        k = [t for t in series_tests if t.kind == kind]
        if k and all(t.status == "clean" for t in k):
            clean.append(f"{word} ({len(k)} checked)")
    if not [t for t in series_tests if t.kind == "swap"] and ctx.S >= 2:
        clean.append("swapped series (no series fits another series' actual better than its own)")
    for t in mt:
        if t.status == "clean":
            clean.append(t.title)
    if clean_traits:
        clean.append("slices with nothing above their shuffled range: " + ", ".join(clean_traits))
    info["clean_txt"] = ("Verified OK: " + "; ".join(clean) + ".") if clean else "Nothing came out fully clean."
    missing = []
    if not any(t.source == "event" for t in traits):
        missing.append("no holiday / event column in the input: holidays can only show up as 'dates where many series miss'"
                       " or as calendar slices")
    if not q:
        missing.append("no quantile columns: interval coverage not checked")
    if info["n_late"] == 0:
        missing.append("one origin only: nothing can be confirmed on later windows, so nothing can be 'established'")
    elif info["n_late"] < TH["min_origins_runs"]:
        missing.append(f"only {info['n_late']} late origins: checks across origins cannot be confirmed")
    if ctx.S < 3:
        missing.append("fewer than 3 series: no cross-series checks (common dates, groups)")
    if ctx.S > TH["max_series_cross"]:
        missing.append(f"cross-series checks (dates, per-series sign, breaks, swaps) use {TH['max_series_cross']} of "
                       f"{ctx.S} series (by hash of the id)")
    fb = sum(v for k, v in info["scale_sources"].items() if not k.startswith("history"))
    if fb > 0:
        missing.append(f"{report.pct(fb)} of windows have no seasonal history before the origin "
                       + ("even with the history file" if hist is not None else "in this table")
                       + ": their scale comes from all facts of the series (uses dates after the origin)")
    if hist is None:
        missing.append("no --history file: scale, history length and state at the origin come from the facts inside "
                       "this table only (earlier windows), so the MASE here is not the MASE of the model's table")
    if not a.stated_score:
        missing.append("no --stated-score: the score from the model's table was not checked against this file")
    if not a.reference:
        missing.append("no --reference: the forecasts were not compared with the stated model computed another way "
                       "(only the internal consistency checks ran)")
    if a.model_inputs is None:
        missing.append("no --model-inputs: the report does not know which columns the model uses")
    if skipped:
        missing.append("not sliced: " + "; ".join(f"{k} ({v})" for k, v in skipped.items()))
    if info["time_kind"] != "dt":
        missing.append("time is an index, not dates: no calendar traits")
    if "skipped" in model_info:
        missing.append("error models: " + model_info["skipped"])
    if not missing:
        missing.append("nothing noted")
    elapsed = time.time() - t0
    info["seconds"] = elapsed
    report.write(a.out, info, roles_txt, tests, fw, n_valid, h, model_info, notes, skipped, missing, a, elapsed)
    log(f"[fea] done in {time.time() - t0:.0f}s -> {a.out}/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
