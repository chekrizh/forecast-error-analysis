"""Section 5: worst and best cases with numbers that hint at what happened (no verdicts)."""
import numpy as np
import pandas as pd

from .config import THRESHOLDS as TH


def tfmt(t):
    try:
        t = pd.Timestamp(t)
        return t.strftime("%Y-%m-%d") if (t.hour, t.minute, t.second) == (0, 0, 0) else t.strftime("%Y-%m-%d %H:%M")
    except (ValueError, TypeError):
        return str(t)


def case_table(d):
    x = d.assign(under=(d["err"] < 0).astype(float), zero=(d["actual"] == 0).astype(float))
    g = x.groupby(["sid", "oid"], sort=False)
    c = g.agg(series=("series", "first"), origin=("origin_label", "first"), mase=("abs_serr", "mean"),
              median_serr=("serr", "median"), under=("under", "mean"), n=("serr", "size"), zero=("zero", "mean"),
              act_std=("actual", "std"), scale=("scale", "first"), raw=("abs_err", "sum")).reset_index()
    return c


def shift_hint(x, H):
    """best time shift of the forecast inside the window (in steps) and the scaled MAE at it."""
    x = x.sort_values("p")
    f, a, sc = x["forecast"].to_numpy(), x["actual"].to_numpy(), x["scale"].iloc[0]
    L = int(min(3, max(0, len(x) // 3)))
    best = (0, float(np.mean(np.abs(f - a)) / sc))
    for lag in range(-L, L + 1):
        if lag == 0:
            continue
        if lag > 0:
            e = np.abs(f[:-lag] - a[lag:])
        else:
            e = np.abs(f[-lag:] - a[:lag])
        if len(e) >= max(2, len(x) // 2):
            v = float(np.mean(e) / sc)
            if v < best[1]:
                best = (lag, v)
    return best


def hints(d, info, group_cols):
    out = {}
    c = case_table(d)
    q1, q3 = c["mase"].quantile([0.25, 0.75])
    fence = q3 + 1.5 * (q3 - q1)
    nst = int((c["mase"] > fence).sum())
    k = int(np.clip(nst, TH["hint_min"], TH["hint_max"]))
    k = min(k, len(c))
    out["cases_total"] = int(len(c))
    out["cases_above_fence"] = nst
    out["fence"] = float(fence)
    out["case_mase_quantiles"] = {f"p{int(p * 100)}": float(v) for p, v in c["mase"].quantile([.5, .9, .99]).items()}
    worst = c.sort_values("mase", ascending=False).head(k)
    gsr = d.drop_duplicates("sid").set_index("sid")
    rows = []
    for _, r in worst.iterrows():
        x = d[(d["sid"] == r["sid"]) & (d["oid"] == r["oid"])]
        lag, v = shift_hint(x, info["horizon"])
        top = x.loc[x["abs_serr"].idxmax()]
        row = dict(series=r["series"], origin=r["origin"], case_mase=float(r["mase"]), median_serr=float(r["median_serr"]),
                   share_under=float(r["under"]), points=int(r["n"]),
                   level_offset=float(np.median((x["actual"] - x["forecast"]) / x["scale"])),
                   best_shift_steps=int(lag), mase_at_best_shift=float(v), zero_share_actual=float(r["zero"]),
                   worst_point=tfmt(top["t"]), worst_point_serr=float(top["serr"]),
                   hist_len=float(x["hist_len"].iloc[0]), scale_source=str(x["scale_src"].iloc[0]))
        for gcol in group_cols:
            if gcol in gsr.columns:
                row[gcol] = str(gsr.loc[r["sid"], gcol])
        rows.append(row)
    out["worst_cases"] = rows
    triv = (c["zero"] >= 1) | (c["act_std"].fillna(0) <= TH["const_rel"] * c["scale"])
    out["trivial_cases_share"] = float(triv.mean())
    best = c[~triv].sort_values("mase").head(3)
    out["best_cases"] = [dict(series=r["series"], origin=r["origin"], case_mase=float(r["mase"]),
                              median_serr=float(r["median_serr"])) for _, r in best.iterrows()]
    # concentration
    s = d.groupby("sid")["abs_serr"].sum().sort_values(ascending=False)
    ns = max(1, int(np.ceil(0.1 * len(s))))
    dd = d.groupby("p")["abs_serr"].sum().sort_values(ascending=False)
    nd = max(1, int(np.ceil(0.1 * len(dd))))
    sr = d.groupby("sid")["abs_err"].sum().sort_values(ascending=False)
    out["concentration"] = dict(worst10pct_series_share_scaled=float(s.iloc[:ns].sum() / s.sum()),
                                worst10pct_series_share_raw=float(sr.iloc[:ns].sum() / sr.sum()) if sr.sum() > 0 else None,
                                worst10pct_dates_share_scaled=float(dd.iloc[:nd].sum() / dd.sum()),
                                n_series=int(len(s)), n_dates=int(len(dd)))
    ws = d.groupby("sid").agg(series=("series", "first"), mase=("abs_serr", "mean"), med=("serr", "median"),
                              windows=("oid", "nunique")).sort_values("mase", ascending=False).head(5)
    out["worst_series"] = [dict(series=r["series"], mase=float(r["mase"]), median_serr=float(r["med"]),
                                windows=int(r["windows"])) for _, r in ws.iterrows()]
    # where the case-level variance sits
    tot = ((c["mase"] - c["mase"].mean()) ** 2).sum()
    if tot > 0 and len(c) > 2:
        bs = (c.groupby("sid")["mase"].transform("mean") - c["mase"].mean()) ** 2
        bo = (c.groupby("oid")["mase"].transform("mean") - c["mase"].mean()) ** 2
        out["case_variance_share"] = dict(by_series=float(bs.sum() / tot), by_origin=float(bo.sum() / tot))
    po = d.groupby("oid").agg(origin=("origin_label", "first"), mase=("abs_serr", "mean"), med=("serr", "median"))
    out["per_origin"] = [dict(origin=r["origin"], mase=float(r["mase"]), median_serr=float(r["med"]))
                         for _, r in po.iterrows()]
    return out
