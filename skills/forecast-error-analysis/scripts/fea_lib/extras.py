"""Checks around the main engine that need no shuffles: is the input what it is said to be, and what the reader
must not conclude.

- history file (--history): facts before the windows, for the scale, the history traits and the naive benchmark;
- stated score (--stated-score): the score from the model's table recomputed from this file, in every usual way
  of averaging;
- identity of the forecasts: internal consistency, the seasonal naive, a reference forecast (--reference), and
  whether the declared inputs (--model-inputs) move the forecast;
- overlap of windows: how many dates are forecast from several origins, and what the revisions look like;
- the slice by the actual: shown next to the same slice on a clean redraw, with the warning;
- shape of the residuals (Gini, tails) and the error after summing over the window and over series.
Everything here is descriptive: it sets no status of a finding.
"""
import numpy as np
import pandas as pd

from .config import THRESHOLDS as TH
from .engine import child_rng
from .load import SYN, parse_time
from .prep import grid_pos

NAN = float("nan")


def _find_col(df, explicit, names, what, flag):
    if explicit:
        if explicit not in df.columns:
            raise SystemExit(f"{flag} {explicit}: no such column in the {what}; columns: {list(df.columns)}")
        return explicit
    low = {}
    for c in df.columns:
        low.setdefault(str(c).lower(), c)
    for n in names:
        if n and str(n).lower() in low:
            return low[str(n).lower()]
    return None


def _series_label(df, cols):
    if not cols:
        return pd.Series("all", index=df.index)
    lab = df[cols[0]].astype(str)
    for c in cols[1:]:
        lab = lab + "|" + df[c].astype(str)
    return lab


# ----------------------------------------------------------------------------- history
def load_history(hraw, args, R, series_cols, d, info, notes, event_cols=None):
    """-> (frame sid, p, actual on the grid of the backtest; dict of facts about the match)."""
    for c in series_cols:
        if c not in hraw.columns:
            raise SystemExit(f"--history: the series column '{c}' of the backtest is not in the history file; "
                             f"columns: {list(hraw.columns)}")
    dcol = _find_col(hraw, getattr(args, "history_date", None), [R["date"]] + SYN["date"], "history file",
                     "--history-date")
    vcol = _find_col(hraw, getattr(args, "history_value", None), [R["actual"]] + SYN["actual"], "history file",
                     "--history-value")
    if dcol is None or vcol is None:
        raise SystemExit("--history: cannot find the " + ("time" if dcol is None else "value") + " column; pass "
                         + ("--history-date COL" if dcol is None else "--history-value COL")
                         + f" (columns: {list(hraw.columns)})")
    kind, freq, t0 = info["_grid"]
    t, hkind = parse_time(hraw[dcol])
    if hkind != kind:
        raise SystemExit(f"--history: time column '{dcol}' is read as {'dates' if hkind == 'dt' else 'an index'}, "
                         f"the backtest's as {'dates' if kind == 'dt' else 'an index'}")
    h = pd.DataFrame({"series": _series_label(hraw, series_cols).to_numpy(), "t": t.to_numpy(),
                      "actual": pd.to_numeric(hraw[vcol], errors="coerce").to_numpy(float)})
    # event-like columns of the history (one dominant 'off' value, as in the backtest): kept as on/off flags, to
    # see how much of the event sat in the recent history before each origin
    ev_cols = []
    for c in hraw.columns:
        if c in series_cols or c in (dcol, vcol) or c not in (event_cols or []):
            continue
        vc = hraw[c].astype(str).value_counts(normalize=True)
        moves = hraw[c].astype(str).groupby(h["series"].to_numpy()).nunique().max() > 1   # not a static key
        if moves and len(vc) >= 2 and len(vc) <= TH["max_cat_levels"] and vc.iloc[0] >= 0.5:
            h["ev|" + str(c)] = (hraw[c].astype(str) != vc.index[0]).to_numpy(float)
            ev_cols.append(str(c))
    h = h[h["t"].notna() & h["actual"].notna()]
    sid_of = dict(zip(d.drop_duplicates("sid")["series"], d.drop_duplicates("sid")["sid"]))
    known = h["series"].isin(sid_of)
    n_unknown_series = int(h.loc[~known, "series"].nunique())
    h = h[known].copy()
    h["sid"] = h["series"].map(sid_of).astype(np.int64)
    h["p"] = grid_pos(pd.Series(h["t"].to_numpy()), kind, freq, t0) if len(h) else np.zeros(0, np.int64)
    h = h.drop_duplicates(["sid", "p"], keep="last")
    # do the facts of the two files agree where both have one?
    tab = d.drop_duplicates(["sid", "p"])[["sid", "p", "actual"]].merge(h[["sid", "p", "actual"]], on=["sid", "p"],
                                                                         suffixes=("", "_h"))
    tol = TH["identity_rel_tol"] * np.maximum(np.abs(tab["actual"]), 1.0)
    differ = int((np.abs(tab["actual"] - tab["actual_h"]) > tol).sum())
    first_p = d.groupby("sid")["p"].min()
    before = h[h["p"] < h["sid"].map(first_p)]
    hi = dict(file=args.history, time_col=dcol, value_col=vcol, rows=int(len(h)),
              series_matched=int(h["sid"].nunique()), series_in_backtest=int(d["sid"].nunique()),
              series_only_in_history=n_unknown_series, rows_before_first_window=int(len(before)),
              points_in_both=int(len(tab)), points_where_actual_differs=differ)
    notes.append(f"history: '{args.history}' time '{dcol}', value '{vcol}', {hi['rows']} rows for "
                 f"{hi['series_matched']} of {hi['series_in_backtest']} series")
    hi["event_columns"] = ev_cols
    return h[["sid", "p", "actual"] + ["ev|" + c for c in ev_cols]].reset_index(drop=True), hi


def add_event_history(d, info, hist):
    """share of 'on' days of each event column in the level window before the origin (case trait): a model that
    takes its level from recent history is pushed up or down by the events inside that history."""
    evs = [c for c in hist.columns if c.startswith("ev|")]
    if not evs:
        return d
    L = int(max(int(info["season"]), 2) * 4)
    cases = d.drop_duplicates(["sid", "oid"])[["sid", "oid", "cstart"]]
    key = pd.MultiIndex.from_arrays([hist["sid"].to_numpy(), hist["p"].to_numpy()])
    for c in evs:
        s = pd.Series(hist[c].to_numpy(float), index=key)
        tot, cnt = np.zeros(len(cases)), np.zeros(len(cases))
        for k in range(1, L + 1):
            v = s.reindex(pd.MultiIndex.from_arrays([cases["sid"].to_numpy(), cases["cstart"].to_numpy() - k])).to_numpy()
            ok = np.isfinite(v)
            tot[ok] += v[ok]
            cnt[ok] += 1
        col = f"{c[3:]}_share_before_origin"
        cc = cases.assign(**{col: np.where(cnt >= L / 2, tot / np.maximum(cnt, 1), np.nan)})
        d[col] = d[["sid", "oid"]].merge(cc[["sid", "oid", col]], on=["sid", "oid"], how="left")[col].to_numpy()
    info["event_history_window"] = L
    return d


def _lookup(facts, sid, p):
    """actual at (sid, p) from the facts frame, NaN where there is none."""
    key = pd.MultiIndex.from_arrays([facts["sid"].to_numpy(), facts["p"].to_numpy()])
    s = pd.Series(facts["actual"].to_numpy(float), index=key)
    return s.reindex(pd.MultiIndex.from_arrays([np.asarray(sid), np.asarray(p)])).to_numpy()


def add_naive(d, info):
    """seasonal naive from the facts before each window: the last known value at the same place in the season."""
    m = max(int(info["season"]), 1)
    last = d["cstart"].to_numpy() - 1
    ahead = d["p"].to_numpy() - last
    q = d["p"].to_numpy() - m * np.ceil(ahead / m).astype(np.int64)
    d["naive"] = _lookup(info["_facts"], d["sid"].to_numpy(), q)
    d["last_value"] = _lookup(info["_facts"], d["sid"].to_numpy(), last)
    return d


def naive_benchmark(d, info):
    ok = d["naive"].notna().to_numpy()
    out = dict(season=int(max(int(info["season"]), 1)), rows_with_naive=float(ok.mean()))
    if ok.sum() < TH["min_bin_rows"]:
        out["note"] = "the facts before the windows are not in the input: no naive benchmark (pass --history)"
        return out
    x = d[ok]
    ne = (x["naive"] - x["actual"]).abs() / x["scale"]
    g_model = x["abs_serr"].groupby(x["sid"]).mean()
    g_naive = ne.groupby(x["sid"]).mean()
    out.update(mase_model=float(g_model.mean()), mase_naive=float(g_naive.mean()),
               series=int(len(g_model)), series_where_model_loses=int((g_model > g_naive).sum()),
               series_losing=[str(s) for s in d.drop_duplicates("sid").set_index("sid").loc[
                   g_model.index[(g_model > g_naive).to_numpy()], "series"].tolist()[:10]])
    return out


def add_last_year(d, info, notes):
    """how the same dates moved a year ago, against the level a year before the origin (needs --history):
    a model without yearly seasonality errs in step with it."""
    kind, freq, _ = info["_grid"]
    if kind != "dt":
        return d
    lab, _, st = freq
    per_year = {"month": 12, "quarter": 4}.get(lab, int(round(365.25 * 86400 / st)) if st and lab != "year" else 0)
    if per_year < 2:
        return d
    facts = info["_facts"]
    L = int(max(int(info["season"]), 2) * 4)                    # level window, as for the history traits x 4
    half = int(max(int(info["season"]), 1) // 2) if per_year > 12 else 0   # smooth over one season around the date
    sid, p, c = d["sid"].to_numpy(), d["p"].to_numpy(), d["cstart"].to_numpy()
    num, cnt = np.zeros(len(d)), np.zeros(len(d))
    for k in range(-half, half + 1):
        v = _lookup(facts, sid, p - per_year + k)
        ok = np.isfinite(v)
        num[ok] += v[ok]
        cnt[ok] += 1
    cases = d.drop_duplicates(["sid", "oid"])[["sid", "oid", "cstart"]]
    den, dcn = np.zeros(len(cases)), np.zeros(len(cases))
    for k in range(1, L + 1):
        v = _lookup(facts, cases["sid"].to_numpy(), cases["cstart"].to_numpy() - per_year - k)
        ok = np.isfinite(v)
        den[ok] += v[ok]
        dcn[ok] += 1
    cases = cases.assign(_den=np.where(dcn >= L / 2, den / np.maximum(dcn, 1), np.nan))
    dd = d[["sid", "oid"]].merge(cases[["sid", "oid", "_den"]], on=["sid", "oid"], how="left")["_den"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((cnt >= max(1, half)) & (dd > 0), (num / np.maximum(cnt, 1)) / dd, np.nan)
    if np.isfinite(r).mean() >= 0.5:
        d["last_year_move"] = r
        info["last_year_move"] = dict(steps_per_year=int(per_year), level_window=L, rows=float(np.isfinite(r).mean()))
    else:
        notes.append("last_year_move: the history does not reach a year before the windows for half of the rows; "
                     "not built")
    return d


# ----------------------------------------------------------------------------- stated score
def _lag1_scale(d, info):
    facts = info["_facts"]
    out = {}
    cases = d.drop_duplicates(["sid", "oid"])[["sid", "oid", "cstart"]]
    fg = {s: (g["p"].to_numpy(), g["actual"].to_numpy(float)) for s, g in facts.groupby("sid")}
    for s, o, c in cases.itertuples(index=False):
        pos, y = fg[s]
        k = np.searchsorted(pos, c, side="left")
        ok = (np.diff(pos[:k]) == 1) if k >= 2 else np.zeros(0, bool)
        dd = np.abs(np.diff(y[:k]))[ok] if k >= 2 else np.zeros(0)
        out[(s, o)] = float(dd.mean()) if len(dd) >= TH["min_scale_pairs"] and dd.mean() > 0 else NAN
    return np.array([out[k] for k in zip(d["sid"].to_numpy(), d["oid"].to_numpy())])


def score_variants(d, info):
    """every usual way to turn the rows into one number -> list of dicts(metric, averaging, value)."""
    a, f = d["actual"].to_numpy(float), d["forecast"].to_numpy(float)
    e = np.abs(f - a)
    with np.errstate(divide="ignore", invalid="ignore"):
        losses = {
            "mae": e,
            "rmse": (f - a) ** 2,
            "mape": np.where(a != 0, e / np.abs(a), np.nan),
            "smape": np.where((np.abs(a) + np.abs(f)) > 0, 2 * e / (np.abs(a) + np.abs(f)), np.nan),
            "wape": e,
            f"mase (scale: lag {info['scale_season']} before each origin)": e / d["scale"].to_numpy(float),
        }
        if info["scale_season"] != 1:
            losses["mase (scale: lag 1 before each origin)"] = e / _lag1_scale(d, info)
    keys = {"all rows pooled": None, "mean over series": ["sid"], "mean over windows": ["oid"],
            "mean over series x window": ["sid", "oid"], "mean over series of the mean over its windows": ["sid", "oid"]}
    out = []
    for m, v in losses.items():
        x = pd.DataFrame({"v": v, "a": np.abs(a), "sid": d["sid"].to_numpy(), "oid": d["oid"].to_numpy()})
        x = x[np.isfinite(x["v"])]
        if len(x) == 0:
            continue

        def agg(g, m=m):
            if m == "rmse":
                return np.sqrt(g["v"].mean())
            if m == "wape":
                s = g["a"].sum()
                return g["v"].sum() / s if s > 0 else np.nan
            return g["v"].mean()
        for nm, k in keys.items():
            if k is None:
                val = agg(x)
            elif nm.startswith("mean over series of"):
                val = x.groupby(k).apply(agg).groupby(level=0).mean().mean()
            else:
                val = x.groupby(k).apply(agg).mean()
            out.append(dict(metric=m, averaging=nm, value=float(val), rows=int(len(x))))
    return out


def score_check(d, info, stated_txt, metric):
    stated = float(stated_txt)
    s = str(stated_txt).strip().lower()
    dec = len(s.split(".")[1]) if "." in s and "e" not in s else 0
    tol = 0.5 * 10 ** (-dec) + 1e-12       # the stated number is taken as rounded to its printed digits
    var = [v for v in score_variants(d, info) if v["metric"].split(" ")[0] == metric and np.isfinite(v["value"])]
    if not var:
        return dict(stated=stated, metric=metric, reproduced=False, note="this metric cannot be computed here", variants=[])
    for v in var:
        v["diff"] = v["value"] - stated
        v["match"] = bool(abs(v["diff"]) <= tol)
    best = min(var, key=lambda v: abs(v["diff"]))
    hits = [v for v in var if v["match"]]
    out = dict(stated=stated, metric=metric, tolerance=tol, reproduced=bool(hits), closest=best,
               matches=hits, variants=var)
    if metric == "mase" and not info.get("history"):
        out["note"] = ("no --history: the scale comes from the facts inside this table only, so a MASE from the "
                       "model's table (scale from the training history) cannot be expected to match")
    return out


# ----------------------------------------------------------------------------- identity of the forecasts
def _row(check, result, detail):
    return dict(check=check, result=result, detail=detail)


def identity_checks(d, info, R, hist_info=None):
    out = []
    W = TH["identity_warn_share"]
    tol = TH["identity_rel_tol"]
    n = len(d)
    a, f = d["actual"].to_numpy(float), d["forecast"].to_numpy(float)
    # 1 steps and dates
    g = d.groupby(["sid", "oid"], sort=False)
    off = (d["p"] - g["p"].transform("min")) - (d["step"] - g["step"].transform("min"))
    bad = float((off != 0).mean())
    out.append(_row("steps follow the dates inside every window", "ok" if bad == 0 else "WARNING",
                    "every step is one grid step after the one before" if bad == 0 else
                    f"{bad:.1%} of rows: the step number and the date disagree (gaps or a wrong step column)"))
    if R.get("origin") and "origin_p" in d.columns and d["origin_p"].notna().all():
        # where step 1 of the row's window falls, from the row's own date and step (rows dropped at the start of
        # a window, e.g. a missing actual, must not look like a gap)
        lead = (d["p"] - (d["step"] - 1) - d["origin_p"]).to_numpy().astype(np.int64)
        vals, cnt = np.unique(lead, return_counts=True)
        top = int(vals[np.argmax(cnt)])
        share = float(cnt.max() / cnt.sum())
        txt = f"the first forecast point is {top} grid step(s) after the origin stamp in {share:.1%} of rows"
        res = "ok" if share >= 1 - W and top in (0, 1) else "WARNING"
        if top < 0:
            txt += ": forecast dates BEFORE the origin"
        elif top > 1:
            txt += ": there is a gap between the origin and the first forecast point"
        elif top == 0:
            txt += " (the origin column is the first forecast date, not the last known date)"
        out.append(_row("origin, step and date fit together", res, txt))
    # 2 same date, different actual
    if info.get("overlap_facts", {}).get("points_from_several_origins", 0) > 0:
        na = d.groupby(["sid", "p"])["actual"].agg(lambda x: x.max() - x.min())
        k = float((na > tol * np.maximum(1.0, np.abs(d.groupby(["sid", "p"])["actual"].max()))).mean())
        out.append(_row("the actual of a date is the same from every origin", "ok" if k == 0 else "WARNING",
                        "yes" if k == 0 else f"{k:.1%} of series-dates have different actuals in different windows"))
    # 3 forecast equals the actual
    eq = float((np.abs(f - a) <= tol * np.maximum(1.0, np.abs(a))).mean())
    zero_both = float(((a == 0) & (f == 0)).mean())
    EW = TH["identity_equal_warn"]
    out.append(_row("forecast is not a copy of the actual",
                    "ok" if eq - zero_both <= W else ("note" if eq - zero_both <= EW else "WARNING"),
                    f"forecast equals the actual in {eq:.1%} of rows" + (f" ({zero_both:.1%} are zero = zero)" if zero_both else "")
                    + ("" if eq - zero_both <= W else (" (can happen with rounded counts)" if eq - zero_both <= EW
                                                        else ": a leak or filled-in values"))))
    # 4 flat forecasts
    if info["horizon"] >= 3:
        sd = g["forecast"].std()
        nn = g["forecast"].size()
        flat = float(((sd.fillna(0) == 0) & (nn >= 3)).mean())
        out.append(_row("forecast moves inside a window", "ok" if flat <= W else "WARNING",
                        f"{flat:.1%} of windows have one constant forecast value" + ("" if flat <= W else
                        ": a flat (mean / last value) forecast, not a model with a profile")))
    # 5 the same forecast for different series
    if info["n_series"] >= 2:
        piv = d.pivot_table(index=["oid", "step"], columns="sid", values="forecast", aggfunc="first")
        vals = piv.to_numpy()
        same = 0
        pairs = []
        S = vals.shape[1]
        if S <= 2000:
            hsh = {}
            for j in range(S):
                col = vals[:, j]
                key = tuple(np.round(col[np.isfinite(col)], 9)) + (int(np.isfinite(col).sum()),)
                if len(key) > 3:
                    hsh.setdefault(key, []).append(j)
            labels = d.drop_duplicates("sid").sort_values("sid")["series"].astype(str).to_numpy()
            for js in hsh.values():
                if len(js) > 1:
                    same += len(js)
                    pairs.append(", ".join(labels[j] for j in js[:4]))
            out.append(_row("every series has its own forecast", "ok" if same == 0 else "WARNING",
                            "no two series share one forecast" if same == 0 else
                            f"{same} series have exactly the same forecasts as another series: " + "; ".join(pairs[:5])))
    # 6 below zero
    if (a >= 0).all():
        neg = float((f < 0).mean())
        out.append(_row("forecast stays in the range of the actual (not below zero)", "ok" if neg == 0 else "WARNING",
                        "no negative forecasts" if neg == 0 else f"{neg:.1%} of forecasts are below zero while no actual is"))
    # 7 level: units
    tot = d.groupby("sid").agg(a=("actual", lambda x: np.abs(x).sum()), f=("forecast", lambda x: np.abs(x).sum()))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (tot["f"] / tot["a"]).replace([np.inf, -np.inf], np.nan).dropna()
    if len(ratio):
        U = TH["identity_level_ratio"]
        off_ = ratio[(ratio > U) | (ratio < 1 / U)]
        labels = d.drop_duplicates("sid").set_index("sid")["series"]
        out.append(_row("forecast and actual are on the same level (units)", "ok" if len(off_) == 0 else "WARNING",
                        f"sum of forecast / sum of actual per series: median {ratio.median():.2f}, range "
                        f"{ratio.min():.2f}..{ratio.max():.2f}" + ("" if len(off_) == 0 else
                        f"; {len(off_)} series off by more than {U:g}x: "
                        + ", ".join(f"{labels[s]} {v:.2g}" for s, v in off_.head(5).items()))))
    # 8 complete windows
    H = info["horizon"]
    nn = g.size()
    short = float((nn < H).mean())
    out.append(_row("every window has all steps", "ok" if short == 0 else "note",
                    "yes" if short == 0 else f"{short:.1%} of windows have fewer than {H} steps (after dropping rows)"))
    # 9 the forecast is the seasonal naive / the last value
    if "naive" in d.columns:
        for col, word in (("naive", f"the seasonal naive (lag {max(int(info['season']), 1)})"), ("last_value", "the last known value")):
            ok = d[col].notna().to_numpy()
            if ok.sum() >= TH["min_bin_rows"]:
                v = d[col].to_numpy(float)[ok]
                k = float((np.abs(f[ok] - v) <= tol * np.maximum(1.0, np.abs(v))).mean())
                out.append(_row(f"forecast is not just {word}", "ok" if k <= W else ("note" if k <= EW else "WARNING"),
                                f"equal to it in {k:.1%} of the {int(ok.sum())} rows where it can be computed"
                                + ("" if k <= EW else ": the file holds a naive forecast, whatever the model is called")))
    # 10 several origins, one forecast
    of = info.get("overlap_facts", {})
    if of.get("pairs", 0) > 0:
        k = of["revision_zero_share"]
        out.append(_row("the forecast of a date changes with the origin", "ok" if k <= 0.5 else "WARNING",
                        f"{k:.1%} of re-forecast dates keep exactly the same forecast"
                        + ("" if k <= 0.5 else ": the forecast does not use the newer data")))
    if hist_info:
        k = hist_info["points_where_actual_differs"]
        out.append(_row("the actual in the backtest equals the history file",
                        "not checked" if hist_info["points_in_both"] == 0 else ("ok" if k == 0 else "WARNING"),
                        f"{hist_info['points_in_both']} points in both files, {k} differ"))
    return out


def reference_check(d, ref_raw, args, R, series_cols, info):
    """compare the forecasts with a reference forecast of the stated model (same series / origin / date keys)."""
    fcol = _find_col(ref_raw, getattr(args, "reference_col", None), [R["forecast"]] + SYN["forecast"], "reference file",
                     "--reference-col")
    dcol = _find_col(ref_raw, None, [R["date"]] + SYN["date"], "reference file", "--date")
    if fcol is None or dcol is None:
        raise SystemExit(f"--reference: cannot find the forecast or the time column (columns: {list(ref_raw.columns)}); "
                         "use the column names of the backtest or --reference-col")
    for c in series_cols:
        if c not in ref_raw.columns:
            raise SystemExit(f"--reference: series column '{c}' is missing")
    kind, freq, t0 = info["_grid"]
    t, _ = parse_time(ref_raw[dcol])
    r = pd.DataFrame({"series": _series_label(ref_raw, series_cols).to_numpy(),
                      "p": grid_pos(pd.Series(t.to_numpy()), kind, freq, t0),
                      "ref": pd.to_numeric(ref_raw[fcol], errors="coerce").to_numpy(float)})
    keys = ["series", "p"]
    if R.get("origin") and R["origin"] in ref_raw.columns:
        o, okind = parse_time(ref_raw[R["origin"]])
        r["okey"] = o.to_numpy() if okind == "num" else o.to_numpy().astype("datetime64[ns]").astype(np.int64)
        keys.append("okey")
    r = r.dropna(subset=["ref"]).drop_duplicates(keys)
    x = d[["series", "p", "okey", "sid", "oid", "forecast", "actual", "scale", "origin_label"]].merge(r, on=keys, how="left")
    ok = x["ref"].notna().to_numpy()
    out = dict(file=args.reference, forecast_col=fcol, joined_on=keys, rows=int(len(x)), rows_matched=float(ok.mean()))
    if ok.sum() == 0:
        out.update(result="WARNING", detail="no row of the backtest has a reference forecast (keys do not match)")
        return out
    x = x[ok]
    diff = (x["forecast"] - x["ref"]).abs()
    rel = diff / np.maximum(x["ref"].abs(), 1e-12)
    tol = getattr(args, "reference_tol", None) or TH["reference_rel_tol"]
    same = (rel <= tol) | (diff <= 1e-9)
    out.update(tolerance_rel=tol, rows_equal=float(same.mean()), max_rel_diff=float(rel.max()),
               median_rel_diff=float(rel.median()),
               corr=float(np.corrcoef(x["forecast"], x["ref"])[0, 1]) if x["forecast"].std() > 0 and x["ref"].std() > 0 else NAN,
               mase_given=float((np.abs(x["forecast"] - x["actual"]) / x["scale"]).groupby(x["sid"]).mean().mean()),
               mase_reference=float((np.abs(x["ref"] - x["actual"]) / x["scale"]).groupby(x["sid"]).mean().mean()),
               # does this forecast spread the error less evenly than the reference? (Gini of |scaled error|)
               gini_given=_gini(np.abs(x["forecast"] - x["actual"]) / x["scale"]),
               gini_reference=_gini(np.abs(x["ref"] - x["actual"]) / x["scale"]))
    bad = x[~same]
    if len(bad):
        by_s = bad.groupby("series").size().sort_values(ascending=False)
        by_o = bad.groupby("origin_label").size().sort_values(ascending=False)
        out["differs_by_series"] = {str(k): int(v) for k, v in by_s.head(5).items()}
        out["differs_by_origin"] = {str(k): int(v) for k, v in by_o.head(5).items()}
        out["series_affected"] = int(len(by_s))
        out["origins_affected"] = int(len(by_o))
    full = float(same.mean()) >= 1 - TH["identity_warn_share"] and float(ok.mean()) >= 1 - TH["identity_warn_share"]
    out["result"] = "ok" if full else "WARNING"
    out["detail"] = (f"{same.mean():.1%} of the matched rows equal the reference within {tol:g} (relative); "
                     f"{ok.mean():.1%} of rows matched; median relative difference {rel.median():.2g}, max {rel.max():.2g}"
                     + ("" if full else "; the forecasts are NOT the reference model's"))
    return out


def responses(d, traits, declared, info):
    """how the fact and the forecast move with each input column (inside a series and a window, weekday taken
    out on daily data). A declared model input that does not move the forecast, or an input that moves the fact
    but not the forecast, is what the reader should look at. Numbers only."""
    rows = []
    g = d.groupby(["sid", "oid"], sort=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        ra = np.array(d["actual"] / g["actual"].transform("mean"), dtype=float)
        rf = np.array(d["forecast"] / g["forecast"].transform("mean"), dtype=float)
    if info["_grid"][0] == "dt" and info["freq"] == "day":
        wd = pd.to_datetime(d["t"]).dt.day_of_week.to_numpy()
        for arr in (ra, rf):
            mm = pd.Series(arr).groupby([d["sid"].to_numpy(), wd]).transform("mean").to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                arr /= np.where(mm > 0, mm, np.nan)
    for tr in traits:
        if tr.source not in ("event", "covariate") or tr.unit != "point":
            continue
        base = tr.name[:-4] if tr.name.endswith("_pos") else tr.name
        c = tr.codes
        if tr.source == "event" and tr.name.endswith("_pos"):
            if "on" not in tr.bins or "other" not in tr.bins:
                continue
            hi, lo = c == tr.bins.index("on"), c == tr.bins.index("other")
            what = "on vs other days"
        elif tr.source == "covariate" and len(tr.bins) >= 2:
            hi, lo = c == len(tr.bins) - 1, c == 0
            what = f"{tr.bins[-1]} vs {tr.bins[0]}"
        else:
            continue
        okh, okl = hi & np.isfinite(ra) & np.isfinite(rf), lo & np.isfinite(ra) & np.isfinite(rf)
        if okh.sum() < TH["min_bin_rows"] or okl.sum() < TH["min_bin_rows"]:
            continue
        ma = float(np.mean(ra[okh]) / np.mean(ra[okl]) - 1)
        mf = float(np.mean(rf[okh]) / np.mean(rf[okl]) - 1)
        dec = base in declared if declared is not None else None
        m = TH["response_min"]
        flag = ""
        if dec and abs(mf) < m:
            flag = "declared input does not move the forecast"
        elif dec is False and abs(mf) >= m and abs(mf) >= 0.5 * abs(ma) and abs(ma) >= m:
            flag = "not a declared input, but the forecast moves with it (or with something tied to it)"
        elif abs(ma) >= m and abs(mf) < 0.5 * abs(ma):
            flag = "the fact moves, the forecast moves less than half as much"
        elif abs(ma) >= m and np.sign(ma) != np.sign(mf) and abs(mf) >= m:
            flag = "the forecast moves the other way"
        rows.append(dict(input=base, compared=what, rows_high=int(okh.sum()), rows_low=int(okl.sum()),
                         fact_moves=ma, forecast_moves=mf, declared=dec, flag=flag))
    return rows


# ----------------------------------------------------------------------------- overlap of windows
def overlap_facts(d, info):
    mult = d.groupby(["sid", "p"]).size()
    out = dict(rows=int(len(d)), series_dates=int(len(mult)), points_from_several_origins=float((mult > 1).mean()),
               max_origins_per_date=int(mult.max()), rows_per_series_date=float(len(d) / len(mult)),
               stride=int(info["stride"]), horizon=int(info["horizon"]), pairs=0)
    starts = d.groupby("oid")["p"].min().sort_index().to_numpy()
    if len(starts) > 1:
        df = np.diff(starts)
        out["stride_min"], out["stride_max"] = int(df.min()), int(df.max())
    if (mult > 1).any():
        x = d.sort_values(["sid", "p", "oid"])
        same = (x["sid"].to_numpy()[1:] == x["sid"].to_numpy()[:-1]) & (x["p"].to_numpy()[1:] == x["p"].to_numpy()[:-1])
        fo, fn = x["forecast"].to_numpy()[:-1][same], x["forecast"].to_numpy()[1:][same]
        ac, sc = x["actual"].to_numpy()[1:][same], x["scale"].to_numpy()[1:][same]
        eo, en = fo - ac, fn - ac
        rev = fn - fo
        moved = rev != 0
        out.update(pairs=int(same.sum()), sign_kept_share=float((np.sign(eo) == np.sign(en)).mean()),
                   mae_scaled_older=float(np.mean(np.abs(eo) / sc)), mae_scaled_newer=float(np.mean(np.abs(en) / sc)),
                   revision_toward_actual=float((np.abs(en) < np.abs(eo))[moved].mean()) if moved.any() else NAN,
                   revision_zero_share=float((~moved).mean()),
                   median_abs_revision_scaled=float(np.median(np.abs(rev) / sc)))
    return out


# ----------------------------------------------------------------------------- the slice by the actual
def actual_slice(d, seed):
    """share of under-forecasts by fifths of the actual inside each series, next to (a) the same by fifths of the
    forecast and (b) the same on a clean redraw: actual* = forecast + the errors of the same series in random
    order. On the redraw the forecast is right by construction and the picture by the actual is still tilted."""
    K = 5
    under = (d["err"].to_numpy() < 0).astype(float)
    sid = d["sid"].to_numpy()

    def fifths(v):
        r = pd.Series(v).groupby(sid).rank(pct=True, method="first").to_numpy()
        return np.minimum((r * K).astype(int), K - 1)

    def by(code, val):
        return [float(val[code == k].mean()) if (code == k).any() else NAN for k in range(K)]
    ba = by(fifths(d["actual"].to_numpy()), under)
    bf = by(fifths(d["forecast"].to_numpy()), under)
    rng = child_rng(seed, "actual_slice")
    err = d["err"].to_numpy(float)
    f = d["forecast"].to_numpy(float)
    order = np.argsort(sid, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(sid))])
    reps = TH["model_reps"]
    acc = np.zeros(K)
    for _ in range(reps):
        e2 = err.copy()
        for i in range(len(bounds) - 1):
            ix = order[bounds[i]:bounds[i + 1]]
            e2[ix] = err[rng.permutation(ix)]
        a2 = f - e2
        acc += np.array(by(fifths(a2), (e2 < 0).astype(float)))
    clean = (acc / reps).tolist()
    return dict(bins=K, share_under_by_actual=ba, share_under_by_forecast=bf, share_under_by_actual_clean_redraw=clean,
                spread_actual=float(ba[-1] - ba[0]), spread_clean_redraw=float(clean[-1] - clean[0]),
                spread_forecast=float(bf[-1] - bf[0]), redraws=reps)


# ----------------------------------------------------------------------------- shape of the residuals
def _gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() <= 0:
        return NAN
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def residual_shape(d):
    s = d["serr"].to_numpy(float)
    a = np.abs(s)
    srt = np.sort(a)[::-1]
    n = len(a)
    mad = np.median(np.abs(s - np.median(s))) * 1.4826
    sd = s.std()
    out = dict(gini_abs_scaled=_gini(a),
               gini_abs_scaled_early=_gini(a[d["sub"].to_numpy() == 0]),
               gini_abs_scaled_late=_gini(a[d["sub"].to_numpy() == 1]) if (d["sub"] == 1).any() else NAN,
               top1pct_points_share=float(srt[:max(1, int(np.ceil(0.01 * n)))].sum() / a.sum()) if a.sum() > 0 else NAN,
               top10pct_points_share=float(srt[:max(1, int(np.ceil(0.10 * n)))].sum() / a.sum()) if a.sum() > 0 else NAN,
               skew=float(((s - s.mean()) ** 3).mean() / sd ** 3) if sd > 0 else NAN,
               excess_kurtosis=float(((s - s.mean()) ** 4).mean() / sd ** 4 - 3) if sd > 0 else NAN,
               outside_3_robust_sd=float((np.abs(s - np.median(s)) > 3 * mad).mean()) if mad > 0 else NAN,
               mean_serr=float(s.mean()), median_serr=float(np.median(s)))
    r = pd.Series(d["forecast"].to_numpy()).groupby(d["sid"].to_numpy()).rank(pct=True).to_numpy()
    ra = pd.Series(a).groupby(d["sid"].to_numpy()).rank(pct=True).to_numpy()
    out["size_vs_forecast_level_corr"] = float(np.corrcoef(r, ra)[0, 1]) if r.std() > 0 and ra.std() > 0 else NAN
    return out


def aggregation(d):
    """does the error survive summing? 1 = every point misses the same way; near 0 = misses cancel."""
    g = d.groupby(["sid", "oid"])
    num, den = g["err"].sum().abs(), g["abs_err"].sum()
    win = (num / den.where(den > 0)).dropna()
    x = d.assign(_s=d["serr"], _a=d["abs_serr"]).groupby(["oid", "p"])
    num2, den2, cnt = x["_s"].sum().abs(), x["_a"].sum(), x["_s"].size()
    ser = (num2 / den2.where(den2 > 0))[cnt >= 3].dropna()
    return dict(window_sum_ratio_median=float(win.median()) if len(win) else NAN,
                windows=int(len(win)),
                across_series_ratio_median=float(ser.median()) if len(ser) else NAN,
                dates_with_3plus_series=int(len(ser)))


def worst_points(d, k):
    x = d.assign(_a=d["abs_serr"]).sort_values(["_a", "sid", "oid", "p"], ascending=[False, True, True, True]).head(k)
    return pd.DataFrame({"series": x["series"].to_numpy(), "origin": x["origin_label"].to_numpy(),
                         "time": x["t"].astype(str).to_numpy(), "step": x["step"].to_numpy(),
                         "actual": x["actual"].to_numpy(), "forecast": x["forecast"].to_numpy(),
                         "scaled_error": np.round(x["serr"].to_numpy(), 6)})
