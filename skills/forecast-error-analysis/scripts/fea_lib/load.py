"""Read one backtest table and work out which column plays which role.

Roles: series key, origin, horizon step, time of the forecast point, actual, point forecast, quantiles,
grouping keys (constant within a series), covariates, columns left out (after the fact / derived from the error).
Every guess is written to `notes` so the report can say how the input was understood.
"""
import re

import numpy as np
import pandas as pd

SYN = {
    "series": ["series", "series_id", "unique_id", "id", "item_id", "sku", "ts_id", "key", "turbine", "turbine_id",
               "country", "meter", "meter_id", "building", "building_id", "site", "site_id", "node", "store_item",
               "location", "station", "asset", "entity"],
    "origin": ["origin", "cutoff", "cut", "forecast_origin", "origin_date", "origin_time", "forecast_date",
               "issue_date", "issue_time", "run_date", "reference_date", "reference_time", "as_of", "asof",
               "fcst_origin", "base_date", "forecast_start", "init_time", "t0"],
    "origin_weak": ["window", "window_id", "fold", "split", "backtest_window"],
    "step": ["step", "h", "horizon", "lead", "lead_time", "leadtime", "ahead", "steps_ahead", "horizon_step", "fh"],
    "date": ["date", "ds", "timestamp", "time", "datetime", "target_date", "valid_time", "period", "week", "month",
             "day", "hour", "target_time", "dt", "date_time"],
    "actual": ["actual", "y", "y_true", "fact", "observed", "target_value", "truth", "obs", "actuals",
               "y_actual", "real", "value", "target"],
    "forecast": ["forecast", "yhat", "y_hat", "y_pred", "pred", "prediction", "predicted", "fcst", "point",
                 "point_forecast", "forecast_mean", "mean"],
}
AFTER_TOKENS = {"obs", "observed", "actual", "actuals", "real", "realized", "realised", "measured", "true", "fact",
                "truth"}
ERR_TOKENS = {"err", "error", "errors", "resid", "residual", "residuals", "ape", "mape", "mae", "mse", "rmse", "mase",
              "smape", "loss", "gap", "pinball", "crps", "wql", "sape"}
IGNORE_NAMES = {"window_weight", "weight", "weights", "target", "model", "method", "run", "fold_weight"}


TZ_SUFFIX = r"(?<=\d)\s?(?:Z|UTC|[+-]\d{2}:?\d{2})$"   # after the seconds / minutes of a time stamp


def tokens(name):
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(name))
    return [t for t in re.split(r"[^a-z0-9]+", s.lower()) if t]


def quantile_level(name):
    n = str(name).lower().strip()
    if n == "median":
        return 0.5
    m = (re.fullmatch(r"(?:q|quantile|p|forecast|fcst|pred|yhat|y_pred)[_\-|:]?(\d+(?:\.\d+)?)", n)
         or re.fullmatch(r"(0?\.\d+)", n))
    if not m:
        return None
    s = m.group(1)
    v = float(s)
    if "." in s:
        lev = v if v < 1 else v / 100
    elif v < 100:
        lev = v / 100
    elif v < 1000:
        lev = v / 1000
    else:
        return None
    return lev if 0 < lev < 1 else None


def _isoweek(st):
    st2 = st.str.replace(r"^(\d{4})-?W(\d{1,2})$", r"\1-W\2", regex=True) + "-1"
    return pd.to_datetime(st2, format="%G-W%V-%u", errors="coerce")


def parse_time(s):
    """-> (values, kind) with kind 'dt' (datetime64) or 'num' (ordered numbers)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        v = pd.to_datetime(s)
        if getattr(v.dt, "tz", None) is not None:
            # local wall-clock time, not UTC: a daily stamp 00:00+01:00 is 23:00 of the day before in UTC, which
            # moved every weekday and day of month by one
            v = v.dt.tz_localize(None)
        return v, "dt"
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        v = s.astype(float)
        vv = v.dropna()
        if len(vv) and (vv % 1 == 0).all():
            iv = vv.astype("int64")
            if iv.between(19000101, 21001231).all():
                dt = pd.to_datetime(v.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
                if dt.notna().mean() > 0.99:
                    return dt, "dt"
            if iv.between(190001, 210053).all() and (iv % 100).between(1, 53).all():
                y, k = (v // 100), (v % 100)
                if (iv % 100).max() <= 12:
                    dt = pd.to_datetime(dict(year=y, month=k, day=1), errors="coerce")
                else:
                    dt = _isoweek(y.astype("Int64").astype(str) + "-W" + k.astype("Int64").astype(str))
                if dt.notna().mean() > 0.99:
                    return dt, "dt"
        return v, "num"
    st = s.astype(str).str.strip()
    num = pd.to_numeric(st, errors="coerce")
    if num.notna().mean() > 0.99:
        return parse_time(num)
    if st.str.fullmatch(r"\d{4}-?W\d{1,2}").mean() > 0.99:
        dt = _isoweek(st)
        if dt.notna().mean() > 0.99:
            return dt, "dt"
    # UTC offsets at the end of the stamp are dropped: the local wall-clock time is kept (calendar traits follow
    # the local day; with different offsets in one column, summer time, pandas refuses to parse at all)
    if st.str.contains(TZ_SUFFIX, regex=True).mean() > 0.99:
        st = st.str.replace(TZ_SUFFIX, "", regex=True)
    try:
        dt = pd.to_datetime(st, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        dt = pd.to_datetime(st, errors="coerce")
    if dt.notna().mean() > 0.99:
        if getattr(dt.dt, "tz", None) is not None:
            dt = dt.dt.tz_localize(None)
        return dt, "dt"
    cats = sorted(st.unique())
    return pd.Series(pd.Categorical(st, categories=cats).codes, index=s.index).astype(float), "num"


def looks_time(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if s.dtype == object:
        sample = s.dropna().astype(str).head(200)
        if len(sample) == 0:
            return False
        try:
            dt = pd.to_datetime(sample, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            dt = pd.to_datetime(sample, errors="coerce")
        return dt.notna().mean() > 0.95 and not pd.to_numeric(sample, errors="coerce").notna().all()
    return False


def find(cols_low, names, avail):
    for n in names:
        if n in cols_low and cols_low[n] in avail:
            return cols_low[n]
    return None


def detect_roles(df, args):
    notes = []
    cols = list(df.columns)
    cols_low = {}
    for c in cols:
        cols_low.setdefault(str(c).lower(), c)
    avail = set(cols)
    R = {}

    def take(role, explicit, names, pred=None):
        if explicit:
            if explicit not in df.columns:
                raise SystemExit(f"--{role} {explicit}: no such column; columns: {cols}")
            R[role] = explicit
            notes.append(f"{role}: '{explicit}' (flag)")
        else:
            c = find(cols_low, names, avail)
            if c is not None and pred is not None and not pred(df[c]):
                c = None
            R[role] = c
            if c is not None:
                notes.append(f"{role}: '{c}' (by name)")
        if R[role] is not None:
            avail.discard(R[role])

    isnum = lambda s: pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    # quantiles first (they look like forecasts)
    qcols = {}
    if args.quantiles:
        for c in args.quantiles.split(","):
            lev = quantile_level(c)
            if c not in df.columns or lev is None:
                raise SystemExit(f"--quantiles: cannot read a level from '{c}' (use names like q10, q0.9)")
            qcols[c] = lev
    else:
        for c in cols:
            lev = quantile_level(c)
            if lev is not None and isnum(df[c]):
                qcols[c] = lev
    for c in qcols:
        avail.discard(c)
    take("forecast", args.forecast, SYN["forecast"], isnum)
    if R["forecast"] is None and qcols:
        lv = min(qcols, key=lambda c: abs(qcols[c] - 0.5))
        R["forecast"] = lv
        notes.append(f"forecast: no point-forecast column, the quantile '{lv}' (level {qcols[lv]:g}) is used as the "
                     f"point forecast")
    take("actual", args.actual, SYN["actual"], isnum)
    take("step", args.step, SYN["step"], isnum)
    take("origin", args.origin, SYN["origin"])
    if R["origin"] is None:
        take("origin", None, SYN["origin_weak"])
    take("date", args.date, SYN["date"])
    if R["date"] is None:
        for c in list(avail):
            if looks_time(df[c]):
                R["date"] = c
                avail.discard(c)
                notes.append(f"date: '{c}' (looks like time)")
                break
    if R["actual"] is None or R["forecast"] is None:
        raise SystemExit("cannot find the actual and the forecast columns: pass --actual COL --forecast COL "
                         f"(columns: {cols})")
    R["quantiles"] = dict(sorted(qcols.items(), key=lambda kv: kv[1]))
    if R["quantiles"]:
        notes.append("quantiles: " + ", ".join(f"'{c}'={v:g}" for c, v in R["quantiles"].items()))
    return R, avail, notes


def classify_rest(df, R, avail, args, notes):
    """Split the remaining columns into after-the-fact / error-derived (left out), and candidate keys/covariates."""
    left_out = {}
    excl = set((args.exclude or "").split(",")) - {""}
    after = set((args.after_fact or "").split(",")) - {""}
    keep_cov = set((args.covariates or "").split(",")) - {""}
    rest = []
    for c in sorted(avail, key=lambda x: list(df.columns).index(x)):
        tk = set(tokens(c))
        if c in excl:
            left_out[c] = "excluded by flag"
        elif c in after or (c not in keep_cov and tk & AFTER_TOKENS):
            left_out[c] = "observed after the fact (not known at the origin)"
        elif c not in keep_cov and tk & ERR_TOKENS:
            left_out[c] = "derived from the error"
        elif str(c).lower() in IGNORE_NAMES and c not in keep_cov:
            left_out[c] = "bookkeeping column"
        elif df[c].nunique(dropna=True) < 2:
            left_out[c] = "one value only"
        else:
            rest.append(c)
    # data-driven guard: columns equal (or almost) to the actual or to the error
    a = pd.to_numeric(df[R["actual"]], errors="coerce")
    f = pd.to_numeric(df[R["forecast"]], errors="coerce")
    e = f - a
    samp = np.random.default_rng(0).choice(len(df), size=min(len(df), 20000), replace=False)
    for c in list(rest):
        x = df[c]
        if not (pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x)):
            continue
        xs = x.iloc[samp].astype(float)
        for nm, ref in (("the actual", a), ("the error", e), ("the absolute error", e.abs())):
            rs = ref.iloc[samp]
            ok = xs.notna() & rs.notna()
            if ok.sum() > 10 and xs[ok].std() > 0 and rs[ok].std() > 0:
                rho = np.corrcoef(xs[ok].rank(), rs[ok].rank())[0, 1]
                if abs(rho) > 0.995:
                    left_out[c] = f"almost equal to {nm} (rank correlation {rho:.3f})"
                    rest.remove(c)
                    break
    if left_out:
        notes.append("left out: " + "; ".join(f"'{k}' ({v})" for k, v in left_out.items()))
    return rest, left_out


def choose_series(df, R, rest, args, notes):
    if args.series:
        for c in args.series:
            if c not in df.columns:
                raise SystemExit(f"--series {c}: no such column")
        notes.append(f"series: {args.series} (flag)")
        return list(args.series)
    tkey = [k for k in (R["origin"], R["step"] if R["step"] else R["date"]) if k]
    if not tkey:
        tkey = [R["date"]] if R["date"] else []
    def unique_with(keys):
        return not df.duplicated(subset=keys + tkey).any()
    named = [c for c in rest if str(c).lower() in SYN["series"]]
    for c in named:
        if unique_with([c]):
            notes.append(f"series: '{c}' (by name; with origin and step it identifies a row)")
            return [c]
    if tkey and unique_with([]):
        notes.append("series: none (origin and step identify every row: one series)")
        return []
    n = len(df)
    def keyish(c):
        x = df[c]
        if pd.api.types.is_float_dtype(x) and not (x.dropna() % 1 == 0).all():
            return False
        k = x.nunique()
        return 1 < k < n and k <= max(2, n // 2)
    cand = [c for c in rest if keyish(c)]
    strc = [c for c in cand if not pd.api.types.is_numeric_dtype(df[c])] + [c for c in cand if pd.api.types.is_numeric_dtype(df[c])]
    for c in strc:
        if unique_with([c]):
            notes.append(f"series: '{c}' (with origin and step it identifies a row)")
            return [c]
    import itertools
    for r in (2, 3):
        for combo in itertools.combinations(strc[:8], r):
            if unique_with(list(combo)):
                notes.append(f"series: {list(combo)} together (with origin and step they identify a row)")
                return list(combo)
    notes.append("series: could not find a key that identifies rows; of duplicate series/origin/time rows the first is kept")
    return [c for c in strc if not pd.api.types.is_numeric_dtype(df[c])][:1]
