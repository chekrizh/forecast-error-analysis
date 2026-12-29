"""Canonical error table, design facts, series scale, corrected absolute error, traits."""
import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import THRESHOLDS as TH
from .load import parse_time


# ----------------------------------------------------------------------------- time grid
def infer_freq(t, kind, sid):
    """Median positive step between consecutive dates of a series -> (label, season, step)."""
    tmp = pd.DataFrame({"s": sid, "t": t}).drop_duplicates().sort_values(["s", "t"])
    if kind == "dt":
        d = tmp.groupby("s")["t"].diff().dt.total_seconds()
    else:
        d = tmp.groupby("s")["t"].diff()
    d = d[d > 0]
    if len(d) == 0:
        return ("unknown", 1, 1.0)
    st = float(d.median())
    if kind != "dt":
        return ("index", 1, st)
    day = 86400.0
    if st < day * 0.99:
        per = day / st
        lab = "hour" if abs(st - 3600) < 1 else f"{st / 60:g}min"
        return (lab, int(round(per)) if abs(per - round(per)) < 1e-6 else 1, st)
    if abs(st - day) < 1:
        return ("day", 7, st)
    if abs(st - 7 * day) < 1:
        return ("week", 52, st)
    if 27 * day <= st <= 32 * day:
        return ("month", 12, st)
    if 88 * day <= st <= 93 * day:
        return ("quarter", 4, st)
    if 360 * day <= st <= 367 * day:
        return ("year", 1, st)
    return (f"{st / day:g}days", 1, st)


def grid_pos(t, kind, freq, t0=None):
    """position on the time grid; t0 = the zero of the grid (default: the first time in t). Another table (the
    history) is put on the same grid by passing the t0 of the backtest: its earlier dates get negative positions."""
    lab, _, st = freq
    if kind == "dt":
        if lab == "month":
            return (t.dt.year * 12 + t.dt.month - 1).to_numpy(np.int64)
        if lab == "quarter":
            return (t.dt.year * 4 + t.dt.quarter - 1).to_numpy(np.int64)
        if lab == "year":
            return t.dt.year.to_numpy(np.int64)
        sec = (t - (t.min() if t0 is None else t0)).dt.total_seconds().to_numpy()
        return np.round(sec / st).astype(np.int64)
    v = t.to_numpy(float)
    return np.round((v - (np.nanmin(v) if t0 is None else t0)) / st).astype(np.int64)


# ----------------------------------------------------------------------------- canonical table
def build(df, R, series_cols, args, notes):
    out = pd.DataFrame(index=df.index)
    if series_cols:
        lab = df[series_cols[0]].astype(str)
        for c in series_cols[1:]:
            lab = lab + "|" + df[c].astype(str)
    else:
        lab = pd.Series("all", index=df.index)
    out["series"] = lab.to_numpy()
    out["_row"] = np.arange(len(df))
    out["actual"] = pd.to_numeric(df[R["actual"]], errors="coerce").to_numpy(float)
    out["forecast"] = pd.to_numeric(df[R["forecast"]], errors="coerce").to_numpy(float)
    for c, lev in R["quantiles"].items():
        out[f"q|{lev:g}"] = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
    info = {}
    # time of the forecast point
    if R["date"]:
        t, kind = parse_time(df[R["date"]])
        notes.append(f"time: '{R['date']}' read as {'dates' if kind == 'dt' else 'an ordered index (no calendar)'}")
    else:
        t, kind = None, None
    if R["origin"]:
        o, okind = parse_time(df[R["origin"]])
    else:
        o, okind = None, None
    sid_tmp = pd.factorize(out["series"])[0]
    if t is None:
        if o is not None and R["step"]:
            # no time column: point = origin index * (H+1) + step (no calendar, no shared dates)
            orank = pd.Series(o).rank(method="dense").to_numpy()
            stp = pd.to_numeric(df[R["step"]], errors="coerce").to_numpy(float)
            t = pd.Series(orank * (np.nanmax(stp) + 1) + stp, index=df.index)
            kind = "num"
            notes.append("time: no time column; points are placed by origin and step (no calendar traits)")
        else:
            raise SystemExit("no time column found: pass --date COL")
    out["t"] = t.to_numpy()
    freq = infer_freq(out["t"], kind, sid_tmp)
    if args.season:
        freq = (freq[0], int(args.season), freq[2])
    info["time_kind"], info["freq"], info["season"] = kind, freq[0], freq[1]
    p = grid_pos(out["t"], kind, freq)
    out["p"] = p
    info["_grid"] = (kind, freq, out["t"].min())
    if o is None:
        if R["step"]:
            stp = pd.to_numeric(df[R["step"]], errors="coerce").to_numpy(float)
            out["okey"] = p - stp.astype(np.int64)
            notes.append("origin: no origin column; origin = point position minus step")
        else:
            out["okey"] = 0
            notes.append("origin: no origin column and no step: one forecast window per series")
        out["origin_label"] = out["okey"].astype(str)
    else:
        out["okey"] = o.to_numpy() if okind == "num" else o.to_numpy().astype("datetime64[ns]").astype(np.int64)
        out["origin_label"] = (o.dt.strftime("%Y-%m-%d %H:%M").str.replace(" 00:00", "", regex=False)
                               if okind == "dt" else o.astype(str)).to_numpy()
        if okind == "dt" and kind == "dt":
            ok_o = o.notna().to_numpy()
            op = np.full(len(out), np.nan)
            op[ok_o] = grid_pos(pd.Series(o.to_numpy()[ok_o]), kind, freq, out["t"].min())
            out["origin_p"] = op
    if R["step"]:
        out["step"] = pd.to_numeric(df[R["step"]], errors="coerce").to_numpy(float)
    else:
        out["step"] = np.nan
    # drop
    dropped = {}
    m = np.isnan(out["actual"]) | np.isnan(out["forecast"])
    if m.any():
        dropped["missing actual or forecast"] = int(m.sum())
    m2 = pd.isna(out["t"]) | pd.isna(out["okey"])
    if m2.any():
        dropped["missing time or origin"] = int((m2 & ~m).sum())
    out = out[~(m | m2)].copy()
    if R["step"] is None:
        out["step"] = out.groupby(["series", "okey"])["p"].rank(method="dense")
        notes.append("step: no step column; step = rank of the point inside its window")
    out = out[out["step"].notna()].copy()
    dup = out.duplicated(subset=["series", "okey", "p"], keep="first")
    if dup.any():
        dropped["duplicate series/origin/time rows (first kept)"] = int(dup.sum())
        out = out[~dup].copy()
    # codes
    out["sid"] = pd.factorize(out["series"], sort=True)[0]
    out["oid"] = pd.factorize(out["okey"], sort=True)[0]
    out = out.sort_values(["sid", "oid", "p"]).reset_index(drop=True)
    info["dropped"] = dropped
    return out, info


def subsample_series(out, notes):
    n = len(out)
    if n <= TH["max_rows"]:
        return out, None
    labels = out.drop_duplicates("sid")[["sid", "series"]]
    h = labels["series"].map(lambda s: hashlib.md5(str(s).encode()).hexdigest())
    order = labels.assign(h=h.to_numpy()).sort_values("h")
    sizes = out.groupby("sid").size().reindex(order["sid"]).to_numpy()
    keep_n = int(np.searchsorted(np.cumsum(sizes), TH["max_rows"], side="right"))
    keep = set(order["sid"].iloc[:max(1, keep_n)])
    sub = out[out["sid"].isin(keep)].copy()
    msg = (f"subsample: {len(keep)} of {len(labels)} series (by hash of the id), {len(sub)} of {n} rows")
    notes.append(msg)
    sub["sid"] = pd.factorize(sub["series"], sort=True)[0]
    sub["oid"] = pd.factorize(sub["okey"], sort=True)[0]
    return sub.reset_index(drop=True), msg


# ----------------------------------------------------------------------------- design
def design(d, info):
    starts = d.groupby("oid")["p"].min().sort_index().to_numpy()
    O = len(starts)
    H = int(d["step"].nunique())
    stride = int(np.median(np.diff(starts))) if O > 1 else H
    stride = max(stride, 1)
    info.update(n_series=int(d["sid"].nunique()), n_origins=O, horizon=H, stride=stride,
                overlap=bool(stride < H), n_rows=len(d), n_dates=int(d["p"].nunique()))
    return info


# ----------------------------------------------------------------------------- scale and history traits
def scale_and_history(d, info, notes, hist=None):
    """hist: optional facts outside the backtest table (columns sid, p, actual) on the same grid: the training
    history. With it the scale and the history traits use the real past, not only the facts of earlier windows."""
    m = max(int(info["season"]), 1)
    facts = d.drop_duplicates(["sid", "p"])[["sid", "p", "actual"]]
    if hist is not None and len(hist):
        facts = pd.concat([facts, hist[["sid", "p", "actual"]]], ignore_index=True).drop_duplicates(["sid", "p"], keep="first")
    facts = facts.sort_values(["sid", "p"])
    info["_facts"] = facts
    cases = d.groupby(["sid", "oid"], sort=True)["p"].min().reset_index().rename(columns={"p": "cstart"})
    sc = np.full(len(cases), np.nan)
    src = np.empty(len(cases), dtype=object)
    hl = np.zeros(len(cases))
    state = np.full(len(cases), np.nan)
    mom = np.full(len(cases), np.nan)
    zsh = np.full(len(cases), np.nan)
    L = max(m, 2)
    fg = dict(tuple(facts.groupby("sid")))
    cg = cases.groupby("sid").indices
    minp = TH["min_scale_pairs"]
    for s, idx in cg.items():
        f = fg[s]
        pos = f["p"].to_numpy()
        y = f["actual"].to_numpy(float)

        def pairs(lag):
            j = np.searchsorted(pos, pos - lag)
            j = np.clip(j, 0, len(pos) - 1)
            ok = pos[j] == pos - lag
            return pos[ok], np.abs(y[ok] - y[j[ok]])

        pp, dd = pairs(m)
        cs = np.concatenate([[0], np.cumsum(dd)])
        all_seas = dd.mean() if len(dd) >= minp else np.nan
        p1, d1 = pairs(1)
        all_lag1 = d1.mean() if len(d1) >= minp else np.nan
        mabs = np.mean(np.abs(y)) if len(y) else np.nan
        for i in idx:
            c = cases["cstart"].iat[i]
            k = np.searchsorted(pp, c, side="left")
            v, s_ = np.nan, None
            if k >= minp and cs[k] > 0:
                v, s_ = cs[k] / k, "history before the origin"
            elif np.isfinite(all_seas) and all_seas > 0:
                v, s_ = all_seas, "all facts of the series (no history before the origin)"
            elif np.isfinite(all_lag1) and all_lag1 > 0:
                v, s_ = all_lag1, "all facts, lag 1 (too few seasonal pairs)"
            elif np.isfinite(mabs) and mabs > 0:
                v, s_ = mabs, "mean |actual| (constant series)"
            sc[i], src[i] = v, s_
            kh = np.searchsorted(pos, c, side="left")
            hl[i] = kh
            if kh >= 1 and np.isfinite(v) and v > 0:
                last = y[kh - 1]
                rec = y[max(0, kh - L):kh]
                if kh >= L:
                    state[i] = (last - rec.mean()) / v
                if kh >= 2 * L:
                    mom[i] = (rec.mean() - y[kh - 2 * L:kh - L].mean()) / v
                zsh[i] = np.mean(y[:kh] == 0)
    cases["scale"], cases["scale_src"] = sc, src
    cases["hist_len"], cases["state_at_origin"], cases["momentum_at_origin"] = hl, state, mom
    cases["zero_share_hist"] = zsh
    d = d.merge(cases, on=["sid", "oid"], how="left")
    bad = ~(d["scale"] > 0)
    if bad.any():
        info["dropped"]["scale undefined (constant zero series)"] = int(bad.sum())
        d = d[~bad].copy()
    vc = d.drop_duplicates(["sid", "oid"])["scale_src"].value_counts(normalize=True)
    info["scale_sources"] = {k: float(v) for k, v in vc.items()}
    info["scale_season"] = m
    return d.reset_index(drop=True)


def errors(d, info):
    d["err"] = d["forecast"] - d["actual"]
    d["serr"] = d["err"] / d["scale"]
    d["sgn"] = np.sign(d["err"]).astype(float)
    a = d["serr"].abs().to_numpy()
    raw = a.copy()
    # corrected absolute error: in units of what is usual for this series, this step and this forecast level
    w = a.copy()
    sm = pd.Series(w).groupby(d["sid"].to_numpy()).transform("mean").to_numpy()
    w = np.where(sm > 0, w / np.where(sm > 0, sm, 1), 1.0)
    st = pd.Series(w).groupby(d["step"].to_numpy()).transform("mean").to_numpy()
    w = np.where(st > 0, w / np.where(st > 0, st, 1), 1.0)
    fm = d.groupby("sid")["forecast"].transform(lambda x: np.mean(np.abs(x))).to_numpy()
    v = np.where(fm > 0, d["forecast"].to_numpy() / np.where(fm > 0, fm, 1), 1.0)
    try:
        vb = pd.qcut(pd.Series(v).rank(method="first"), TH["level_bins"], labels=False).to_numpy()
    except ValueError:
        vb = np.zeros(len(v), int)
    lm = pd.Series(w).groupby(vb).transform("mean").to_numpy()
    w = np.where(lm > 0, w / np.where(lm > 0, lm, 1), 1.0)
    d["w"] = w
    d["abs_serr"] = raw
    d["abs_err"] = d["err"].abs()
    qs = sorted([c for c in d.columns if c.startswith("q|")], key=lambda c: float(c[2:]))
    info["quantile_levels"] = [float(c[2:]) for c in qs]
    if len(qs) >= 2:
        lo, hi = qs[0], qs[-1]
        d["miss"] = ((d["actual"] < d[lo]) | (d["actual"] > d[hi])).astype(float)
        info["interval"] = (float(lo[2:]), float(hi[2:]))
    return d


def split_early_late(d, info):
    O = info["n_origins"]
    if O < 2:
        d["sub"] = 0
        info["n_early"], info["n_late"] = O, 0
        return d
    ne = int(min(O - 1, max(1, round(TH["early_share"] * O))))
    d["sub"] = (d["oid"] >= ne).astype(int)
    info["n_early"], info["n_late"] = ne, O - ne
    return d


# ----------------------------------------------------------------------------- traits
@dataclass
class Trait:
    name: str
    codes: np.ndarray
    bins: list
    unit: str           # series / case / point
    perm: str           # series, case_origin, case_all, date, day, step_case, origin_block
    stats: tuple        # subset of ('bias', 'abs', 'miss')
    source: str         # calendar, event, step, covariate, group, history, forecast
    alias: list = field(default_factory=list)
    skip_bins: tuple = ()   # bins not tested on their own (the 'off' value of an event: mirror of the rest)


def _isnum(v):
    try:
        float(v)
        return float(v).is_integer()
    except (TypeError, ValueError):
        return False


def _fmt(x):
    if not np.isfinite(x):
        return "nan"
    a = abs(x)
    if a >= 100 or a == 0:
        return f"{x:.0f}"
    if a >= 1:
        return f"{x:.3g}"
    return f"{x:.2g}"


def bin_values(x, force_cat=False, within=None, force_num=False):
    """-> (codes with -1 = left out, labels) or None when fewer than 2 usable bins."""
    s = pd.Series(x)
    n = len(s)
    mr = TH["min_bin_rows"]
    is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    if is_num and not force_cat:
        vals = s.dropna()
        integer = len(vals) and (vals % 1 == 0).all()
        if integer and vals.nunique() <= TH["max_cat_levels"] and not force_num:
            force_cat = True
    if not is_num or force_cat:
        lab = s.map(lambda v: None if pd.isna(v) else (str(int(v)) if isinstance(v, (float, np.floating)) and float(v).is_integer() else str(v)))
        vc = lab.value_counts()
        small = set(vc[vc < mr].index)
        if small:
            lab = lab.where(~lab.isin(small), "other")
            if (lab == "other").sum() < mr:
                lab = lab.where(lab != "other", None)
        try:
            order = sorted(lab.dropna().unique(), key=lambda z: (z == "other", float(z)))
        except ValueError:
            order = sorted(lab.dropna().unique(), key=lambda z: (z == "other", z))
        if len(order) < 2:
            return None
        codes = pd.Categorical(lab, categories=order).codes.astype(np.int32)
        return codes, list(order)
    v = s.astype(float)
    vc = v.value_counts(normalize=True)
    if within is None and len(vc) and vc.iloc[0] > 1.0 / TH["numeric_bins"] and v.nunique() > 2:
        # one value holds many rows (e.g. 'full history'): its own bin, quantile bins for the rest
        top = vc.index[0]
        rest = v.where(v != top)
        sub = bin_values(rest, force_num=True) if rest.notna().sum() >= 2 * mr else None
        codes = np.full(n, -1, np.int32)
        labels = [_fmt(top)]
        codes[(v == top).to_numpy()] = 0
        if sub is not None:
            sc, sl = sub
            codes = np.where(sc >= 0, sc + 1, codes).astype(np.int32)
            labels += sl
        if len(labels) < 2:
            return None
        cnt = np.bincount(codes[codes >= 0], minlength=len(labels))
        if (cnt >= mr).sum() < 2:
            return None
        return codes, labels
    if within is not None:
        r = v.groupby(within).rank(pct=True)
        q = np.minimum((r * TH["numeric_bins"]).fillna(-1).to_numpy(), TH["numeric_bins"] - 1e-9)
        codes = np.where(r.notna(), np.floor(q), -1).astype(np.int32)
        labels = [f"q{i + 1}of{TH['numeric_bins']}" for i in range(TH["numeric_bins"])]
        return codes, labels
    try:
        qb, edges = pd.qcut(v, TH["numeric_bins"], retbins=True, duplicates="drop", labels=False)
    except ValueError:
        return None
    if len(edges) < 3:
        return None
    codes = qb.fillna(-1).astype(np.int32).to_numpy()
    labels = []
    for i in range(len(edges) - 1):
        vi = v.to_numpy()[codes == i]
        labels.append(f"{_fmt(np.nanmin(vi))}..{_fmt(np.nanmax(vi))}" if len(vi) else f"{_fmt(edges[i])}..{_fmt(edges[i + 1])}")
    cnt = np.bincount(codes[codes >= 0], minlength=len(labels))
    if (cnt >= mr).sum() < 2:
        return None
    codes = np.where((codes >= 0) & (cnt[np.maximum(codes, 0)] >= mr), codes, -1).astype(np.int32)
    return codes, labels


def level_of(d, x):
    """series / case / origin_only / date / point."""
    x = pd.Series(np.asarray(x)).reset_index(drop=True)
    xx = x.astype(str).where(x.notna(), "<na>")
    if xx.groupby(d["sid"].to_numpy()).nunique().max() == 1:
        return "series"
    case_const = xx.groupby([d["sid"].to_numpy(), d["oid"].to_numpy()]).nunique().max() == 1
    if case_const:
        if xx.groupby(d["oid"].to_numpy()).nunique().max() == 1:
            return "origin_only"
        return "case"
    if xx.groupby(d["p"].to_numpy()).nunique().max() == 1:
        return "date"
    return "point"


def calendar(d, info):
    out = {}
    if info["time_kind"] != "dt":
        return out
    t = pd.to_datetime(d["t"])
    span_days = (t.max() - t.min()).total_seconds() / 86400
    span_days += info.get("_step_days", 0)
    lab = info["freq"]
    sub_daily = lab not in ("day", "week", "month", "quarter", "year") and not lab.endswith("days")
    k = TH["min_cycles_calendar"]
    if sub_daily and span_days >= k:
        out["hour"] = (t.dt.hour + t.dt.minute / 60.0, "date")
    if (sub_daily or lab == "day") and span_days >= 7 * k:
        out["weekday"] = (t.dt.day_of_week, "day" if sub_daily else "date")
    if lab == "day" and span_days >= 30 * k:
        out["day_of_month"] = (t.dt.day, "date")
    if lab in ("day", "week", "month") and span_days >= 365 * k:
        out["month"] = (t.dt.month, "date")
    if lab == "quarter" and span_days >= 365 * k:
        out["quarter"] = (t.dt.quarter, "date")
    return out


def event_pos(d, x, off):
    """day before / event / day after / other, per series on the time grid."""
    on = pd.Series(np.asarray(x)).astype(str).ne(str(off)).to_numpy() & pd.notna(np.asarray(x))
    key = pd.DataFrame({"sid": d["sid"].to_numpy(), "p": d["p"].to_numpy(), "on": on})
    u = key.groupby(["sid", "p"])["on"].max()
    idx = pd.MultiIndex.from_arrays([d["sid"].to_numpy(), d["p"].to_numpy() + 1])
    nxt = u.reindex(idx).fillna(False).to_numpy().astype(bool)
    idx2 = pd.MultiIndex.from_arrays([d["sid"].to_numpy(), d["p"].to_numpy() - 1])
    prv = u.reindex(idx2).fillna(False).to_numpy().astype(bool)
    return np.select([on, nxt, prv], ["on", "before", "after"], "other")


def build_traits(d, info, cand_cols, raw, notes):
    """cand_cols: candidate covariate / key columns (names in raw); raw: original input frame (rows via d._row)."""
    traits = []
    skipped = {}
    groups = {}

    def add(name, x, unit, perm, stats, source, force_cat=False, within=None, force_num=False):
        b = bin_values(x, force_cat=force_cat, within=within, force_num=force_num)
        if b is None:
            skipped[name] = "fewer than 2 bins with enough rows"
            return None
        tr = Trait(name, b[0], b[1], unit, perm, stats, source)
        traits.append(tr)
        return tr

    S, O = info["n_series"], info["n_origins"]
    case_perm = "case_origin" if S >= 3 else "case_all"
    pt_perm = "origin_block"
    # horizon step
    if info["horizon"] >= 2:
        add("step", d["step"].to_numpy(), "point", "step_origin", ("bias",), "step", force_cat=d["step"].nunique() <= TH["max_cat_levels"])
    # calendar
    for nm, (x, perm) in calendar(d, info).items():
        # day of month keeps every day as its own bin (up to 31): effects such as pay days sit on single days and
        # disappear in 5 quantile bins (review: planted days 1, 2, 15, 16 were smeared over bins 1..6 and 13..17)
        add(nm, x.to_numpy(), "point", perm, ("bias", "abs", "miss"), "calendar",
            force_cat=(nm in ("weekday", "month", "quarter", "hour") and pd.Series(x).nunique() <= TH["max_cat_levels"])
            or (nm == "day_of_month" and pd.Series(x).nunique() <= TH["max_dom_levels"]))
    # forecast level inside the series (calibration: over- / under-reaction)
    add("forecast_level_in_series", d["forecast"].to_numpy(), "point", pt_perm, ("bias", "miss"), "forecast",
        within=d["sid"].to_numpy())
    # history at the origin (facts before the window, from this table)
    # history length relative to the longest series at the same origin (raw length only encodes the window)
    mx = d.groupby("oid")["hist_len"].transform("max").to_numpy(float)
    d["hist_vs_longest"] = np.where(mx > 0, d["hist_len"].to_numpy(float) / np.where(mx > 0, mx, 1), np.nan)
    hist_cols = [("hist_vs_longest", "history length at the origin vs the longest series then (facts in this table)"),
                 ("state_at_origin", "last fact vs recent mean at the origin"),
                 ("momentum_at_origin", "recent change at the origin")]
    if (d["actual"] == 0).mean() > 0.01:
        hist_cols.append(("zero_share_hist", "share of zeros before the origin"))
    for c, _ in hist_cols:
        x = d[c].to_numpy(float)
        if np.isfinite(x).sum() < 2 * TH["min_bin_rows"]:
            continue
        lv = level_of(d, x)
        if lv == "origin_only":
            skipped[c] = "same for all series in an origin (only encodes the window)"
            continue
        if lv == "series":
            add(c, x, "series", "series", ("bias",), "history", force_num=True)
        else:
            add(c, x, "case", case_perm, ("bias", "abs", "miss"), "history", force_num=True)
    for c in [c for c in d.columns if str(c).endswith("_share_before_origin")]:
        x = d[c].to_numpy(float)
        if np.isfinite(x).sum() >= 2 * TH["min_bin_rows"] and level_of(d, x) == "case":
            add(c, x, "case", case_perm, ("bias", "abs", "miss"), "history", force_num=True)
    if "last_year_move" in d.columns:
        add("last_year_move", d["last_year_move"].to_numpy(float), "point", pt_perm, ("bias", "abs", "miss"), "history",
            force_num=True)
    # windows per series (series seen in fewer windows)
    nw = d.groupby("sid")["oid"].transform("nunique").to_numpy()
    if len(np.unique(nw)) > 1:
        add("windows_of_series", nw, "series", "series", ("bias",), "history")
    # input columns
    for c in cand_cols:
        x = raw[c].to_numpy()[d["_row"].to_numpy()]
        lv = level_of(d, x)
        xs = pd.Series(x)
        is_num = pd.api.types.is_numeric_dtype(xs) and not pd.api.types.is_bool_dtype(xs)
        if lv == "origin_only":
            skipped[c] = "same for all series in an origin (only encodes the window)"
            continue
        if lv == "series":
            tr = add(c, x, "series", "series", ("bias",), "group" if not is_num else "covariate")
            if tr is not None and not is_num and 2 <= len(tr.bins) <= TH["max_group_levels"]:
                groups[c] = tr
            continue
        if lv == "case":
            add(c, x, "case", case_perm, ("bias", "abs", "miss"), "covariate")
            continue
        perm = "date" if lv == "date" else pt_perm
        # event-like: one dominant 'off' value
        vc = xs.astype(str).value_counts(normalize=True)
        nun = xs.nunique()
        if nun <= TH["max_cat_levels"] and vc.iloc[0] >= 0.5 and (not is_num or nun <= 10):
            off = vc.index[0]
            ev = event_pos(d, x, off)
            tr = add(c + "_pos", ev, "point", perm, ("bias", "abs", "miss"), "event", force_cat=True)
            if tr is not None:
                tr.skip_bins = ("other",)
            if nun > 2:
                tr2 = add(c, x, "point", perm, ("bias", "abs", "miss"), "event", force_cat=True)
                if tr2 is not None:
                    tr2.skip_bins = (str(off), str(int(float(off))) if _isnum(off) else str(off))
            continue
        add(c, x, "point", perm, ("bias", "abs", "miss"), "covariate")
    if 3 <= S <= TH["max_group_levels"] and not groups:
        groups["series"] = None
    # same partition = one trait with two names (e.g. step and weekday when origins move by a whole week)
    seen = {}
    keep = []
    for tr in traits:
        c = tr.codes
        key = hashlib.md5(pd.factorize(c)[0].astype(np.int32).tobytes()).hexdigest()
        if key in seen:
            seen[key].alias.append(tr.name)
            continue
        seen[key] = tr
        keep.append(tr)
    if "miss" not in d.columns:
        for tr in keep:
            tr.stats = tuple(s for s in tr.stats if s != "miss")
    return keep, groups, skipped
