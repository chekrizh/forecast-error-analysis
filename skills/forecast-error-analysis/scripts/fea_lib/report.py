"""report.md (short, for a reader who explains, not computes) and report.json (everything)."""
import json

import numpy as np
import pandas as pd

from .config import THRESHOLDS as TH, VERSION


def f2(x, nd=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def pct(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.0f}%"


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return str(o)
    return o


KIND_WORD = {"bias": "sign", "abs": "size", "miss": "interval misses", "overall": "sign", "trend": "sign vs step",
             "runs": "runs", "common": "same dates", "series_bias": "sign", "break": "break", "swap": "swap",
             "coverage": "coverage", "badgood": "structure", "tree": "sign rules"}


def numbers_text(t, nb):
    k = t.kind
    if not nb:
        return ""
    if k in ("bias", "abs", "miss"):
        base = (f"{pct(nb['share_rows'])} of rows{' of the group' if t.info.get('group') else ''}, "
                f"{pct(nb['share_raw_err'])} of raw / {pct(nb['share_scaled_err'])} of scaled error")
        if k == "bias":
            s = (f"median scaled err {f2(nb['median_serr'], sign=True)} (rest {f2(nb['median_serr_rest'], sign=True)}), "
                 f"under {pct(nb['share_under'])} (rest {pct(nb['share_under_rest'])}); " + base)
            if "mase_after_removing_median_bias" in nb:
                s += f"; ceiling MASE {f2(nb['mase_before'], 3)}->{f2(nb['mase_after_removing_median_bias'], 3)}"
            return s
        if k == "abs":
            return (f"corrected lift {f2(nb['lift_corrected'])} (scaled lift {f2(nb['lift_scaled'])}), "
                    f"median scaled err {f2(nb['median_serr'], sign=True)}; " + base)
        return f"outside the interval {pct(nb['miss_rate'])} (rest {pct(nb['miss_rate_rest'])}); " + base
    if k == "overall":
        return (f"median scaled err {f2(nb['median_serr'], sign=True)}, under {pct(nb['share_under'])}, mean "
                f"{f2(nb['mean_serr'], sign=True)}; ceiling MASE {f2(nb['mase_before'], 3)}->"
                f"{f2(nb['mase_after_removing_median_bias'], 3)}")
    if k == "coverage":
        return f"actual below q{nb['level']:g}: {pct(nb['share_actual_below'])} (should be {pct(nb['level'])})"
    if k == "trend":
        return (f"median scaled err first step {f2(nb['median_serr_first_step'], sign=True)} -> last "
                f"{f2(nb['median_serr_last_step'], sign=True)}; under {pct(nb['share_under_first'])} -> "
                f"{pct(nb['share_under_last'])}")
    if k == "runs":
        return (f"lag-1 correlation of the sign across origins {f2(nb['lag1_sign_corr'], sign=True)} "
                f"(shuffled {f2(nb['shuffled_mean'], sign=True)}), steps 1..{nb['steps_used']}")
    if k == "common":
        return (f"excess agreement of signs across series {f2(nb['excess_cross_series_sign_agreement'])} "
                f"(shuffled {f2(nb['shuffled_mean'])}); {nb['hot_dates']} dates stand out (listed under the hints)")
    if k == "series_bias":
        return (f"median scaled err {f2(nb['median_serr'], sign=True)}, under {pct(nb['share_under'])}, "
                f"same sign in {pct(nb['same_sign_origins'])} of origins")
    if k == "break":
        return (f"after {nb['break_at']}: median scaled err {f2(nb['median_serr_before'], sign=True)} -> "
                f"{f2(nb['median_serr_after'], sign=True)}, under {pct(nb['share_under_before'])} -> "
                f"{pct(nb['share_under_after'])}, {nb['origins_after']} windows after")
    if k == "swap":
        return (f"MASE of {nb['series_a']}'s forecast: own {f2(nb['mase_own_a'])}, vs {nb['series_b']}'s actual "
                f"{f2(nb['mase_with_b_actual'])}; of {nb['series_b']}'s: own {f2(nb['mase_own_b'])}, vs "
                f"{nb['series_a']}'s {f2(nb['mase_with_a_actual'])}")
    if k == "badgood":
        return (f"late AUC {f2(nb['auc_late'])} vs shuffled mean {f2(nb['shuffled_mean'])}, max "
                f"{f2(nb['shuffled_max'])}; top traits: {nb['top_traits']}")
    if k == "tree":
        return f"late gain {nb['gain_late']:.4f} vs shuffled max {nb['shuffled_max']:.4f}; {nb['rules']}"
    return ""


def few_units(nb):
    """the protocol's rough guide: fewer than about 20 series or origins behind a finding -> 'to confirm'."""
    return [w for k, w in (("series", "series"), ("origins", "origins"))
            if nb and isinstance(nb.get(k), (int, np.integer)) and nb[k] < TH["few_units"]]


def rests_on(nb):
    if not nb:
        return ""
    parts = []
    for k, w in (("series", "series"), ("origins", "origins"), ("dates", "dates"), ("rows", "rows")):
        if k in nb and nb[k] is not None:
            parts.append(f"{nb[k]} {w}")
    fu = few_units(nb)
    return ", ".join(parts) + (f" (FEW {' and '.join(fu)})" if fu else "")


def robust_text(t):
    s = []
    for nm, short in (("without the worst series", "series"), ("without the worst origin", "origin"),
                      ("without the worst date", "date")):
        if nm in t.checks:
            s.append(f"{short} {'ok' if t.checks[nm]['ok'] else 'FAILS'}")
    return ", ".join(s) or "n/a"


def late_text(t):
    c = t.checks
    if "late" in c:
        return f"z {f2(c['late']['z'], 1)} vs {f2(c['late']['bound'], 1)} {'ok' if c['late']['ok'] else 'FAILS'}"
    if "confirm" in c:
        return f"{c['confirm']['detail']} {'ok' if c['confirm']['ok'] else 'FAILS'}"
    if t.kind == "swap":
        return f"z late {f2(t.z_late, 1)} vs {f2(t.info.get('bound'), 1)}"
    if t.family == "model":
        return "scored on late origins"
    return "n/a"


def found_text(t):
    c = t.checks
    if "found_early" in c:
        return f"early z {f2(c['found_early']['z'], 1)} (bound {f2(c['found_early']['bound'], 1)})"
    if "found_all" in c:
        return f"z {f2(c['found_all']['z'], 1)} (bound {f2(c['found_all']['bound'], 1)})"
    if t.kind == "swap":
        return f"early z {f2(t.z_early, 1)} (bound {f2(t.info.get('bound'), 1)})"
    return f"z {f2(t.z_all, 1)}"


def _distinct_scores(variants):
    seen, out = {}, []
    for v in variants:
        k = (v["metric"], f"{v['value']:.4f}")
        seen.setdefault(k, []).append(v["averaging"])
    for (m, val), avs in seen.items():
        out.append(f"{val} ({m}; {', '.join(avs) if len(avs) < 5 else 'any averaging'})")
    return out


def esc(s):
    return str(s).replace("|", "/").replace("\n", " ")


def collapse(rows):
    """many per-series findings of one kind -> one line."""
    out, bykind = [], {}
    for t in rows:
        if t.family == "series" and t.kind in ("break", "series_bias"):
            bykind.setdefault((t.kind, t.status), []).append(t)
        else:
            out.append(t)
    for (k, stt), ts in bykind.items():
        if len(ts) <= 3:
            out += ts
        else:
            ts = sorted(ts, key=lambda t: -abs(t.z_all if np.isfinite(t.z_all) else 0))
            head = ts[0]
            head.info["collapsed"] = [t.info.get("series") for t in ts]
            head.title = (f"{len(ts)} series: " + ("signed error changes between windows" if k == "break"
                                                    else "error of one sign across origins")
                          + "; strongest " + ", ".join(str(t.info.get("series")) for t in ts[:5]))
            out.append(head)
    return out


def write(outdir, ctx_info, roles_txt, tests, fw, n_valid, hints, model_info, notes, skipped, missing, args, timing):
    info = ctx_info
    est = [t for t in tests if t.status == "established"]
    tc = [t for t in tests if t.status == "to_confirm"]
    expected = TH["alpha"] * n_valid
    key = lambda t: -(abs(t.z_all) if np.isfinite(t.z_all) else 0)
    def key_tc(t):  # better-supported 'to confirm' lines first: repeated on late origins, then size of z
        late_ok = bool(t.checks.get("late", {}).get("ok") or t.checks.get("confirm", {}).get("ok"))
        return (not late_ok, key(t))
    rows = collapse(sorted(est, key=key)) + collapse(sorted(tc, key=key_tc))
    shown = rows[:TH["max_report_findings"]]
    nbs = {}
    for t in shown:
        try:
            nbs[t.id] = t.numbers_fn() if t.numbers_fn else {}
        except Exception as e:  # never fail the report on a number
            nbs[t.id] = {"error": str(e)}
    L = []
    L.append("# Forecast error report")
    L.append("")
    L.append(f"- **Input:** `{args.input}`: {info['n_rows_in']} rows; used {info['n_rows']} rows"
             + (f" ({info['subsample']})" if info.get("subsample") else "")
             + (". Dropped: " + "; ".join(f"{k} {v}" for k, v in info["dropped"].items()) if info["dropped"] else ". Nothing dropped."))
    L.append(f"- **Columns understood as:** {roles_txt}")
    al = info.get("aliases") or []
    L.append(f"- **Design:** {info['n_series']} series, {info['n_origins']} origins (found on the earliest "
             f"{info['n_early']}, confirmed on the last {info['n_late']}), horizon {info['horizon']} steps of "
             f"{info['freq']}, origins every {info['stride']} steps, "
             + ("OVERLAPPING windows (the same date is forecast from several origins; shuffles keep whole dates/windows)"
                if info["overlap"] else "windows do not overlap")
             + (f"; same partition, one finding with two names: {'; '.join(al)}" if al else "") + ".")
    ss = info["scale_sources"]
    L.append(f"- **Scale:** mean |seasonal difference| of the actual (lag {info['scale_season']}) on dates before "
             "each origin, " + ("from this table and the history file: " if info.get("history") else "from this table: ") + ", ".join(f"{pct(v)} of windows {k}" for k, v in ss.items())
             + f". MASE all {f2(info['mase_all'], 3)}, early {f2(info['mase_early'], 3)}, late {f2(info['mase_late'], 3)}. "
             "Size of error is read after correcting for the series, the step and the forecast level.")
    L.append(f"- **Covariates:** {info['covariates_txt']}")
    of = info.get("overlap_facts") or {}
    if of.get("points_from_several_origins", 0) > 0:
        L.append(f"- **WARNING, windows overlap:** {pct(of['points_from_several_origins'])} of series-dates are forecast "
                 f"from several origins (up to {of['max_origins_per_date']}); {of['rows']} rows are only "
                 f"{of['series_dates']} different series-dates, so the sample is {of['rows_per_series_date']:.1f}x "
                 "smaller than the row count. Protected: slices by calendar and by per-date columns (whole dates are "
                 "shuffled), the checks across origins and the overall sign (steps up to the stride only). NOT "
                 "protected: slices by columns that differ per series and date, the forecast level and the error "
                 "models count the same date several times; read their 'to confirm' lines with that in mind.")
    fwe, fwa = fw.get("early", (np.nan, 0)), fw.get("all", (np.nan, 0))
    L.append(f"- **Checks:** {n_valid + len([t for t in tests if t.status_fn])} tests ({info['test_counts']}); "
             f"established needs early z above {f2(fwe[0], 2)} (95% of the max over {fwe[1]} shuffled checks) or, "
             f"for checks over all origins, above {f2(fwa[0], 2)} (max over {fwa[1]}), then late origins and "
             f"'without the worst'. {TH['reps']} shuffles, seed {args.seed}, {VERSION}, {timing:.0f} s.")
    L.append("- **Thresholds:** " + ", ".join(f"{k}={v}" for k, v in TH.items()))
    L.append("")
    L.append("## Is the input what it is said to be")
    sc = info.get("score_check")
    if sc:
        if sc.get("reproduced"):
            L.append(f"- **Stated score REPRODUCED:** {sc['metric']} {sc['stated']:g} = "
                     + "; ".join(f"{m['value']:.4f} ({m['metric']}, {m['averaging']})" for m in sc["matches"][:3]) + ".")
        elif sc.get("closest"):
            c = sc["closest"]
            L.append(f"- **Stated score NOT REPRODUCED:** stated {sc['metric']} {sc['stated']:g}; the closest of "
                     f"{len(sc['variants'])} ways to compute it gives {c['value']:.4f} ({c['metric']}, {c['averaging']}), "
                     f"off by {c['diff']:+.4f} ({pct(abs(c['diff']) / abs(sc['stated'])) if sc['stated'] else 'n/a'}). "
                     "All ways: " + "; ".join(_distinct_scores(sc["variants"])) + "."
                     + (f" Note: {sc['note']}." if sc.get("note") else ""))
        else:
            L.append(f"- **Stated score not checked:** {sc.get('note')}.")
    else:
        v = {(x["metric"].split(" ")[0], x["averaging"]): x["value"] for x in info.get("score_variants", [])
             if "lag 1 " not in x["metric"]}
        L.append("- **Stated score:** none given (--stated-score). Computed here, mean over series: "
                 + ", ".join(f"{m} {v[(m, 'mean over series')]:.4g}" for m in ("mase", "mae", "rmse", "mape", "smape", "wape")
                             if (m, "mean over series") in v) + ".")
    nbm = info.get("naive_benchmark") or {}
    if "mase_naive" in nbm:
        L.append(f"- **Against the seasonal naive (lag {nbm['season']}, last known season before each origin; "
                 f"{pct(nbm['rows_with_naive'])} of rows have it):** model MASE {f2(nbm['mase_model'], 3)}, naive "
                 f"{f2(nbm['mase_naive'], 3)}; the model loses to the naive on {nbm['series_where_model_loses']} of "
                 f"{nbm['series']} series" + (f" ({', '.join(nbm['series_losing'])})" if nbm["series_where_model_loses"] else "")
                 + ". For orientation only: it does not decide which cases are bad.")
    elif nbm.get("note"):
        L.append(f"- **Against the seasonal naive:** {nbm['note']}.")
    rf = info.get("reference")
    if rf:
        L.append(f"- **Reference forecast ({rf['file']}): {rf['result']}.** {rf['detail']}."
                 + (f" MASE given {f2(rf['mase_given'], 3)}, reference {f2(rf['mase_reference'], 3)}; Gini of the "
                    f"absolute scaled error {f2(rf['gini_given'])} vs {f2(rf['gini_reference'])} (higher = the error "
                    "sits in fewer points)." if "mase_given" in rf else "")
                 + (f" Differences sit in {rf['series_affected']} series, {rf['origins_affected']} origins; most in series "
                    + ", ".join(f"{k} ({n})" for k, n in rf["differs_by_series"].items()) + "; origins "
                    + ", ".join(f"{k} ({n})" for k, n in rf["differs_by_origin"].items()) + "." if rf.get("differs_by_series") else ""))
    idc = info.get("identity") or []
    warn = [r for r in idc if r["result"] == "WARNING"]
    L.append(f"- **Consistency of the forecasts:** {len(idc)} checks, {len(warn)} warnings."
             + ("" if not rf else "") )
    for r in idc:
        if r["result"] != "ok":
            L.append(f"  - {r['result']}: {r['check']}: {r['detail']}.")
    okc = [r for r in idc if r["result"] == "ok"]
    if okc:
        L.append("  - ok: " + "; ".join(f"{r['check']} ({r['detail']})" for r in okc) + ".")
    rs = info.get("responses") or []
    if rs:
        L.append("- **How the fact and the forecast move with each input column** (inside a series and window"
                 + (", weekday taken out" if info["freq"] == "day" else "") + "; numbers only):")
        for r in rs:
            L.append(f"  - {r['input']} ({r['compared']}): fact {100 * r['fact_moves']:+.0f}%, forecast "
                     f"{100 * r['forecast_moves']:+.0f}%" + ("" if r["declared"] is None else
                     (", declared input" if r["declared"] else ", not declared")) + (f". **{r['flag']}**" if r["flag"] else "") + ".")
    if info.get("declared_missing"):
        L.append("  - declared inputs that are not columns of this file (cannot be checked): "
                 + ", ".join(info["declared_missing"]) + ".")
    L.append("")
    L.append("## Verdict")
    if est:
        L.append(f"Established: {len(est)}; to confirm: {len(tc)} (about {expected:.0f} expected by chance alone "
                 f"among {n_valid} checks).")
    else:
        L.append(f"No established defect among the checked traits. To confirm: {len(tc)} (about {expected:.0f} "
                 f"expected by chance alone among {n_valid} checks).")
    few_est = [t for t in est if few_units(nbs.get(t.id) if t.id in nbs else (t.numbers_fn() if t.numbers_fn else {}))]
    if est:
        L.append(f"By the protocol's rough guide (fewer than {TH['few_units']} series or origins behind a finding = 'to "
                 f"confirm') {len(few_est)} of the {len(est)} established lines would be 'to confirm': the status here "
                 "comes from the shuffles, the late origins and 'without the worst', not from that count. Lines marked FEW.")
    L.append("")
    L.append("## Findings")
    if shown:
        L.append("| # | what (kind) | numbers | rests on | found | late origins | without the worst | status | failed check | the model does not know X / what to change |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for i, t in enumerate(shown, 1):
            st = "**established**" if t.status == "established" else "to confirm"
            L.append(f"| {i} | {esc(t.title)} ({KIND_WORD.get(t.kind, t.kind)}) | {esc(numbers_text(t, nbs[t.id]))} | "
                     f"{esc(rests_on(nbs[t.id]))} | {esc(found_text(t))} | {esc(late_text(t))} | {esc(robust_text(t))} | "
                     f"{st} | {esc('; '.join(t.failed) or '-')} |  |")
        if len(rows) > len(shown):
            L.append(f"\n{len(rows) - len(shown)} more 'to confirm' lines in report.json.")
    else:
        L.append("None.")
    L.append("")
    L.append("## Checked, clean")
    L.append(info["clean_txt"])
    L.append("")
    L.append("## Hints for the worst cases (numbers only; read them, do not trust them as findings)")
    h = hints
    L.append(f"{h['cases_total']} cases (series x origin); case MASE median {f2(h['case_mase_quantiles']['p50'])}, "
             f"p90 {f2(h['case_mase_quantiles']['p90'])}, p99 {f2(h['case_mase_quantiles']['p99'])}; "
             f"{h['cases_above_fence']} above Q3 + 1.5 IQR ({f2(h['fence'])}); shown {len(h['worst_cases'])}.")
    gcols = [k for k in (h["worst_cases"][0].keys() if h["worst_cases"] else []) if k not in (
        "series", "origin", "case_mase", "median_serr", "share_under", "points", "level_offset", "best_shift_steps",
        "mase_at_best_shift", "zero_share_actual", "worst_point", "worst_point_serr", "hist_len", "scale_source")]
    L.append("")
    L.append("| series | origin | case MASE | median scaled err | under | level offset (actual-forecast)/scale | best shift, steps (MASE) | worst point (scaled err) | zeros in actual | history |" + "".join(f" {g} |" for g in gcols))
    L.append("|---|---|---|---|---|---|---|---|---|---|" + "---|" * len(gcols))
    for r in h["worst_cases"]:
        L.append(f"| {esc(r['series'])} | {r['origin']} | {f2(r['case_mase'])} | {f2(r['median_serr'], sign=True)} | "
                 f"{pct(r['share_under'])} | {f2(r['level_offset'], sign=True)} | {r['best_shift_steps']:+d} "
                 f"({f2(r['mase_at_best_shift'])}) | {r['worst_point']} ({f2(r['worst_point_serr'], sign=True)}) | "
                 f"{pct(r['zero_share_actual'])} | {r['hist_len']:.0f} |" + "".join(f" {esc(r.get(g, ''))} |" for g in gcols))
    L.append("")
    if h["best_cases"]:
        L.append("Best cases for contrast (constant and all-zero windows dropped, "
                 f"{pct(h['trivial_cases_share'])} of cases): "
                 + "; ".join(f"{esc(b['series'])} @ {b['origin']} MASE {f2(b['case_mase'])}" for b in h["best_cases"]) + ".")
    c = h["concentration"]
    L.append(f"Concentration: the worst 10% of series carry {pct(c['worst10pct_series_share_scaled'])} of scaled error "
             f"({pct(c['worst10pct_series_share_raw']) if c['worst10pct_series_share_raw'] is not None else 'n/a'} of raw); "
             f"the worst 10% of dates carry {pct(c['worst10pct_dates_share_scaled'])}."
             + (f" Case MASE variance explained by series {pct(h['case_variance_share']['by_series'])}, by origin "
                f"{pct(h['case_variance_share']['by_origin'])}." if "case_variance_share" in h else ""))
    L.append("Worst series: " + "; ".join(f"{esc(r['series'])} MASE {f2(r['mase'])} (median {f2(r['median_serr'], sign=True)}, "
                                           f"{r['windows']} windows)" for r in h["worst_series"]) + ".")
    hd = h.get("hot_dates")
    if hd and hd["dates"]:
        how = ("above the shuffled maximum" if hd.get("unanimous_shuffled_p95") is None else
               f"all series with a forecast agree on {hd['unanimous_dates']} dates, shuffled data gives up to "
               f"{hd['unanimous_shuffled_p95']:.0f}; the first {min(6, len(hd['dates']))} shown")
        L.append(f"Dates where many of {hd['series_used']} series miss in the same direction ({how}): "
                 + "; ".join(f"{x['date']} ({x['series']} series, under {pct(x['share_under'])}, over "
                                           f"{pct(x['share_over'])})" for x in hd["dates"][:6]) + ".")
    po = h["per_origin"]
    if len(po) > 1:
        L.append("Per origin MASE: " + ", ".join(f"{p['origin']} {f2(p['mase'])}" for p in po[:20])
                 + (" ..." if len(po) > 20 else "") + ".")
    L.append("")
    L.append("## Shape of the errors and what not to conclude")
    rsh = info.get("residual_shape") or {}
    if rsh:
        L.append(f"- Unequal errors: Gini of the absolute scaled error {f2(rsh['gini_abs_scaled'])} (early "
                 f"{f2(rsh['gini_abs_scaled_early'])}, late {f2(rsh['gini_abs_scaled_late'])}); the worst 1% of points "
                 f"carry {pct(rsh['top1pct_points_share'])} of it, the worst 10% carry {pct(rsh['top10pct_points_share'])}; "
                 f"{pct(rsh['outside_3_robust_sd'])} of points lie outside 3 robust sd. Skew {f2(rsh['skew'], sign=True)}, "
                 f"excess kurtosis {f2(rsh['excess_kurtosis'], sign=True)} (the pooled shape mixes series and single "
                 f"outliers: do not read a driver from it). Size of error vs forecast level inside a series: rank "
                 f"correlation {f2(rsh['size_vs_forecast_level_corr'], sign=True)}. The worst "
                 f"{TH['worst_points_kept']} points are saved in worst_points.csv.")
    ag = info.get("aggregation") or {}
    if ag:
        L.append(f"- After summing: inside a window |sum of errors| / sum of |errors| has median "
                 f"{f2(ag['window_sum_ratio_median'])} over {ag['windows']} windows (1 = a level miss, near 0 = misses "
                 "cancel, a timing problem)"
                 + (f"; across series on one date {f2(ag['across_series_ratio_median'])} over "
                    f"{ag['dates_with_3plus_series']} dates (high = series miss together, the total is hit too)"
                    if ag.get("dates_with_3plus_series") else "") + ".")
    asl = info.get("actual_slice") or {}
    if asl:
        fm = lambda v: " / ".join(pct(x) for x in v)
        L.append("- **Do not conclude from a slice by the actual.** Share of under-forecasts by fifths of the actual "
                 f"inside a series (low -> high): {fm(asl['share_under_by_actual'])}. The same on a clean redraw "
                 f"(actual = forecast + the same errors in random order, forecast right by construction): "
                 f"{fm(asl['share_under_by_actual_clean_redraw'])}. By fifths of the forecast: "
                 f"{fm(asl['share_under_by_forecast'])}. 'High actuals are under-forecast' holds for any model "
                 "(regression to the mean); the actual is not used as a trait anywhere in this report, and columns "
                 "that copy it are left out. A missed peak counts only when tied to something known at the origin.")
    L.append("")
    L.append("## What was missing")
    for m in missing:
        L.append(f"- {m}")
    md = "\n".join(L) + "\n"
    with open(f"{outdir}/report.md", "w") as f:
        f.write(md)
    # json
    def tjson(t, full):
        d = dict(id=t.id, family=t.family, kind=t.kind, title=t.title, status=t.status, failed=t.failed,
                 z_all=t.z_all, z_early=t.z_early, z_late=t.z_late, sided=t.sided, discovery=t.disc,
                 info={k: v for k, v in t.info.items()}, checks=t.checks)
        if full:
            try:
                d["numbers"] = nbs.get(t.id) or (t.numbers_fn() if t.numbers_fn else {})
            except Exception as e:
                d["numbers"] = {"error": str(e)}
        return d
    info = {k: v for k, v in info.items() if not str(k).startswith("_")}
    J = dict(version=VERSION, input=args.input, info=info, thresholds=TH, family_bounds=fw, n_checks=n_valid,
             expected_to_confirm_by_chance=expected, notes=notes, skipped_traits=skipped, missing=missing,
             findings=[tjson(t, True) for t in sorted(est, key=key) + sorted(tc, key=key)],
             clean_checks=[dict(id=t.id, title=t.title, z_all=t.z_all) for t in tests if t.status == "clean"
                           and t.family in ("time", "model")],
             hints=hints, models=model_info)
    with open(f"{outdir}/report.json", "w") as f:
        json.dump(jsonable(J), f, indent=1, default=str)
    return md
