"""All checks. Each check returns Test records with the observed z-score on all / early / late origins and the
z-scores of the same statistic on shuffled data (R repeats), so that one status rule can treat them all."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as sst

from .config import THRESHOLDS as TH
from .engine import child_rng

NAN = float("nan")


@dataclass
class Test:
    id: str
    family: str
    kind: str
    title: str
    sided: str                 # 'two' or 'up'
    disc: str                  # 'early' (found on early origins, confirmed on late) or 'all'
    z_all: float
    z_early: float
    z_late: float
    null_all: np.ndarray
    null_early: np.ndarray
    null_late: np.ndarray
    info: dict = field(default_factory=dict)
    robust_fn: object = None   # (direction) -> list of (check name, ok, detail)
    conf_fn: object = None     # () -> (ok or None, detail), for disc == 'all'
    numbers_fn: object = None  # () -> dict of descriptive numbers
    status_fn: object = None   # optional own status rule
    status: str = "clean"
    failed: list = field(default_factory=list)
    checks: dict = field(default_factory=dict)


def _tfmt(t):
    try:
        t = pd.Timestamp(t)
        return t.strftime("%Y-%m-%d") if (t.hour, t.minute, t.second) == (0, 0, 0) else t.strftime("%Y-%m-%d %H:%M")
    except (ValueError, TypeError):
        return str(t)


def q95(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, 1 - TH["alpha"])) if len(x) else NAN


def zscore(obs, null):
    mu = np.nanmean(null, axis=0)
    sd = np.nanstd(null, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (obs - mu) / sd
        zn = (null - mu) / sd
    bad = ~(sd > 1e-12)
    # a shuffled statistic that hardly ever changes (e.g. every error has the same sign) has no scale to measure
    # against: such a check is not tested instead of getting a huge z from a tiny spread
    with np.errstate(invalid="ignore"):
        fin = np.isfinite(null)
        med = np.nanmedian(np.where(fin, null, np.nan), axis=0)
        same = (np.isclose(null, med[None], rtol=0, atol=1e-12) & fin).sum(0) / np.maximum(fin.sum(0), 1)
    bad = bad | (same > TH["max_null_ties"]) | (fin.sum(0) < TH["min_null_draws"] * null.shape[0])
    z = np.where(bad, np.nan, z)
    zn = np.where(bad[None], np.nan, zn)
    return z, zn, mu, sd


def t_to_z(t, df):
    if not np.isfinite(t) or df < 1:
        return NAN
    p = sst.t.cdf(t, df)
    p = min(max(p, 1e-15), 1 - 1e-15)
    return float(sst.norm.ppf(p))


# ============================================================================ slices
def run_slices(ctx, traits, groups, d):
    tests = []
    for tr in traits:
        tests += slice_trait(ctx, tr, None, None, d)
    # input columns (covariates) are crossed with the grouping keys too: 'hot days in one region only' is the same
    # kind of hidden defect as 'Mondays in a few families' (review: the planted heat effect sat in one region)
    point_tr = [t for t in traits if t.unit == "point" and t.source in ("calendar", "event", "step", "covariate")]
    for gk, gtr in groups.items():
        if gtr is None:
            gs = np.arange(ctx.S)
            glabels = list(d.drop_duplicates("sid").sort_values("sid")["series"])
        else:
            gs = np.full(ctx.S, -1, dtype=np.int64)
            gs[ctx.sid] = gtr.codes
            glabels = gtr.bins
        if (gs >= 0).sum() < 3:
            continue
        for tr in point_tr:
            tests += slice_trait(ctx, tr, (gk, gs, glabels), None, d)
    return tests


def slice_trait(ctx, tr, group, _unused, d):
    K = len(tr.bins)
    c = tr.codes
    fk = ctx.faker(c, tr.perm)
    if fk is None:
        return []
    if group is not None:
        gk, gs, glabels = group
        G = len(glabels)
        g_rows = gs[ctx.sid]
        stats = tuple(s for s in tr.stats if s != "miss")
    else:
        gk, gs, glabels, G, g_rows = None, None, None, 1, None
        stats = tr.stats
    stats = tuple(s for s in stats if not (s == "miss" and ctx.miss is None))
    if not stats:
        return []
    name = tr.name + (f" x {gk}" if gk else "")
    rng = child_rng(ctx.seed, "slice:" + name)
    obs = ctx.binstats(c, K, g_rows, G, stats=stats)
    R = ctx.R
    nulls = {st: np.empty((R, 3, G * K)) for st in stats}
    for r in range(R):
        fc = fk(rng)
        fg = rng.permutation(gs)[ctx.sid] if gs is not None else None
        res = ctx.binstats(fc, K, fg, G, stats=stats)
        for st in stats:
            nulls[st][r] = res[st]
    out = []
    mr = TH["min_bin_rows"]
    for st in stats:
        z, zn, mu, sd = zscore(obs[st], nulls[st])
        for j in range(G * K):
            if not np.isfinite(z[0, j]) or obs["n"][0, j] < mr:
                continue
            gi, bi = divmod(j, K)
            if tr.bins[bi] in tr.skip_bins:
                continue
            gl = glabels[gi] if gk else None
            label = (f"{tr.name} = {tr.bins[bi]}" + (f" inside {gk} = {gl}" if gk else ""))
            if tr.alias:
                label += " (same as " + ", ".join(tr.alias) + ")"
            sided = "two" if st == "bias" else "up"
            t = Test(id=f"{st}:{name}:{j}", family="cell" if gk else "slice", kind=st, title=label, sided=sided,
                     disc="early", z_all=float(z[0, j]), z_early=float(z[1, j]), z_late=float(z[2, j]),
                     null_all=zn[:, 0, j], null_early=zn[:, 1, j], null_late=zn[:, 2, j],
                     info=dict(trait=tr.name, alias=tr.alias, bin=tr.bins[bi], unit=tr.unit, perm=tr.perm,
                               source=tr.source, group=gk, group_level=gl, stat=st,
                               obs=float(obs[st][0, j]), null_mean=float(mu[0, j])))
            t.robust_fn = _slice_robust(ctx, tr, c, K, g_rows, G, j, st, mu[0, j], sd[0, j], zn[:, 0, j])
            t.numbers_fn = _slice_numbers(ctx, d, c, bi, g_rows, gi, tr, st, obs[st][0, j])
            out.append(t)
    return out


def _slice_robust(ctx, tr, c, K, g_rows, G, j, st, mu, sd, zn_all):
    def fn(direction):
        gi, bi = divmod(j, K)
        inbin = (c == bi) if g_rows is None else ((c == bi) & (g_rows == gi))
        ing = np.ones(ctx.n, bool) if g_rows is None else (g_rows == gi)
        wv = {"bias": ctx.sgn, "abs": ctx.w, "miss": ctx.miss}[st]
        okc = (c >= 0) & ing
        tot_n, tot_w = okc.sum(), wv[okc].sum()
        nb, wb = inbin.sum(), wv[inbin].sum()
        if st == "abs":
            contrib = wv - tot_w / max(tot_n, 1)
        else:
            rest = (tot_w - wb) / max(tot_n - nb, 1)
            contrib = direction * (wv - rest)
        thr = q95(direction * zn_all)
        res = []
        units = [("without the worst series", ctx.sid, ctx.S), ("without the worst origin", ctx.oid, ctx.O)]
        if tr.unit == "point":
            units.append(("without the worst date", ctx.did, int(ctx.did.max()) + 1))
        for nm, unit, nu in units:
            if nu < 2:
                continue
            cb = np.bincount(unit[inbin], weights=contrib[inbin], minlength=nu)
            present = np.bincount(unit[inbin], minlength=nu) > 0
            if present.sum() == 0:
                continue
            cb[~present] = -np.inf
            worst = int(np.argmax(cb))
            mask = unit != worst
            r = ctx.binstats(c, K, g_rows, G, mask=mask, stats=(st,))
            v = r[st][0, j]
            zz = (v - mu) / sd if sd > 0 else NAN
            ok = bool(np.isfinite(zz) and direction * zz > thr)
            res.append((nm, ok, dict(unit=int(worst), z=float(zz) if np.isfinite(zz) else None)))
        return res
    return fn


def _mase(d, mask=None, fc=None):
    a = d["abs_serr"] if fc is None else (fc - d["actual"]).abs() / d["scale"]
    return float(a.groupby(d["sid"]).mean().mean())


def _slice_numbers(ctx, d, c, bi, g_rows, gi, tr, st, obsval):
    def fn():
        inbin = (c == bi) if g_rows is None else ((c == bi) & (g_rows == gi))
        ref = (c >= 0) if g_rows is None else ((c >= 0) & (g_rows == gi))
        x = d[inbin]
        r = d[ref]
        out = dict(rows=int(inbin.sum()), share_rows=float(inbin.sum() / max(ref.sum(), 1)),
                   share_raw_err=float(x["abs_err"].sum() / max(r["abs_err"].sum(), 1e-300)),
                   share_scaled_err=float(x["abs_serr"].sum() / max(r["abs_serr"].sum(), 1e-300)),
                   median_serr=float(x["serr"].median()), median_serr_rest=float(d[ref & ~inbin]["serr"].median()),
                   share_under=float((x["err"] < 0).mean()), share_under_rest=float((d[ref & ~inbin]["err"] < 0).mean()),
                   mean_serr=float(x["serr"].mean()),
                   series=int(x["sid"].nunique()), origins=int(x["oid"].nunique()), dates=int(x["p"].nunique()))
        out["lift_scaled"] = out["share_scaled_err"] / out["share_rows"] if out["share_rows"] > 0 else NAN
        if st == "abs":
            out["lift_corrected"] = float(obsval)
        if st == "miss":
            out["miss_rate"] = float(x["miss"].mean())
            out["miss_rate_rest"] = float(d[ref & ~inbin]["miss"].mean())
        if st == "bias":
            med = x["serr"].median()
            fc = d["forecast"].copy()
            fc[inbin] = fc[inbin] - med * d.loc[inbin, "scale"]
            out["mase_before"] = _mase(d)
            out["mase_after_removing_median_bias"] = _mase(d, fc=fc)
        return out
    return fn


# ============================================================================ time / series checks
def _blocks(ctx, mask):
    """origin blocks if enough origins in the row set, else dates."""
    no = len(np.unique(ctx.oid[mask]))
    return (ctx.oid, "origins") if no >= TH["min_blocks_t"] else (ctx.did, "dates")


def _block_t(values, block, mask):
    if mask.sum() == 0:
        return NAN, 0
    b = block[mask]
    v = values[mask]
    nb = np.bincount(b)
    sb = np.bincount(b, weights=v)
    ok = nb > 0
    m = sb[ok] / nb[ok]
    B = len(m)
    if B < 2:
        return NAN, 0
    sd = m.std(ddof=1)
    if sd <= 0:
        return (np.inf * np.sign(m.mean()) if m.mean() != 0 else NAN), B - 1
    return float(m.mean() / (sd / np.sqrt(B))), B - 1


def block_t_test(ctx, values, tid, title, kind, extra_info=None, numbers=None):
    rng = child_rng(ctx.seed, tid)
    zs = []
    # overlapping windows: the same dates sit in several origins, so origin blocks are not independent; then only
    # steps up to the stride are used (every date once), as in the other checks across origins
    base = _short_rows(ctx) if ctx.info.get("overlap") else np.ones(ctx.n, bool)
    used = []
    for s in (None, 0, 1):
        mask = base if s is None else (base & (ctx.sub == s))
        if s == 1 and not ctx.has_late:
            zs.append(NAN)
            continue
        blk, bn = _blocks(ctx, mask)
        used.append(bn)
        t, df = _block_t(values, blk, mask)
        zs.append(t_to_z(t, df) if np.isfinite(t) else (8.0 * np.sign(t) if t == t and t != 0 else NAN))
    R = ctx.R
    nul = rng.standard_normal((3, R))
    blk_all, bname = _blocks(ctx, base)
    t = Test(id=tid, family="time", kind=kind, title=title, sided="two", disc="early", z_all=zs[0], z_early=zs[1],
             z_late=zs[2], null_all=nul[0], null_early=nul[1], null_late=nul[2],
             info=dict(blocks=bname, steps_used="up to the stride" if ctx.info.get("overlap") else "all",
                       **(extra_info or {})))

    def robust(direction):
        res = []
        if "dates" in used:
            # fewer than 3 origins in the early or the late part: single dates stand in as blocks, and neighbouring
            # dates are not independent, so the t-test is too sure of itself -> never 'established' on that
            res.append((f"{TH['min_blocks_t']}+ origins in the early and in the late part (dates used as blocks)",
                        False, dict(blocks=used)))
        for nm, unit, nu in (("without the worst series", ctx.sid, ctx.S), ("without the worst origin", ctx.oid, ctx.O)):
            if nu < 2:
                continue
            cb = np.bincount(unit[base], weights=direction * values[base], minlength=nu)
            worst = int(np.argmax(cb))
            mask = base & (unit != worst)
            blk, _ = _blocks(ctx, mask)
            tt, df = _block_t(values, blk, mask)
            zz = t_to_z(tt, df)
            res.append((nm, bool(np.isfinite(zz) and direction * zz > q95(direction * nul[0])), dict(unit=worst, z=zz)))
        return res
    t.robust_fn = robust
    t.numbers_fn = numbers
    return t


def overall_bias(ctx, d):
    def numbers():
        return dict(median_serr=float(d["serr"].median()), share_under=float((d["err"] < 0).mean()),
                    mean_serr=float(d["serr"].mean()), rows=len(d), series=int(d["sid"].nunique()),
                    origins=int(d["oid"].nunique()),
                    mase_before=_mase(d), mase_after_removing_median_bias=_mase(
                        d, fc=d["forecast"] - d["serr"].median() * d["scale"]))
    return block_t_test(ctx, ctx.sgn, "overall_bias", "overall sign of the error (all rows)", "overall",
                        numbers=numbers)


def coverage(ctx, d):
    out = []
    for lev in ctx.info.get("quantile_levels", []):
        col = f"q|{lev:g}"
        ind = (d["actual"].to_numpy() < d[col].to_numpy()).astype(float) - lev

        def numbers(col=col, lev=lev):
            below = (d["actual"] < d[col]).mean()
            return dict(level=lev, share_actual_below=float(below), rows=len(d), series=int(d["sid"].nunique()),
                        origins=int(d["oid"].nunique()))
        out.append(block_t_test(ctx, ind, f"coverage:{lev:g}", f"coverage of quantile {lev:g} (share of actual below it)",
                                "coverage", extra_info=dict(level=lev), numbers=numbers))
    return out


def horizon_trend(ctx, d):
    if ctx.H < 3:
        return []
    k = ctx.kidx.astype(float)
    s = ctx.sgn
    rng = child_rng(ctx.seed, "trend")
    fk = ctx.faker(ctx.kidx.astype(np.int32), "step_shift")
    if fk is None:
        return []
    def corr_sub(kk):
        out = []
        for m in (np.ones(ctx.n, bool), ctx.sub == 0, ctx.sub == 1):
            if m.sum() < 3:
                out.append(NAN)
                continue
            a, b = kk[m], s[m]
            sa, sb = a.std(), b.std()
            out.append(float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb)) if sa > 0 and sb > 0 else NAN)
        return np.array(out)
    obs = corr_sub(k)
    nul = np.array([corr_sub(fk(rng).astype(float)) for _ in range(ctx.R)])
    z, zn, mu, sd = zscore(obs, nul)
    if not np.isfinite(z[0]):
        return []
    def robust(direction):
        res = []
        for nm, unit, nu in (("without the worst series", ctx.sid, ctx.S), ("without the worst origin", ctx.oid, ctx.O)):
            if nu < 2:
                continue
            cb = np.bincount(unit, weights=direction * (k - k.mean()) * s, minlength=nu)
            worst = int(np.argmax(cb))
            m = unit != worst
            a, b = k[m], s[m]
            v = ((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std()) if a.std() > 0 and b.std() > 0 else NAN
            zz = (v - mu[0]) / sd[0]
            res.append((nm, bool(np.isfinite(zz) and direction * zz > q95(direction * zn[:, 0])), dict(unit=worst, z=float(zz))))
        return res
    def numbers():
        g = d.groupby("step")["serr"]
        med = g.median()
        return dict(corr_step_sign=float(obs[0]), median_serr_first_step=float(med.iloc[0]),
                    median_serr_last_step=float(med.iloc[-1]),
                    share_under_first=float((d[d["step"] == med.index[0]]["err"] < 0).mean()),
                    share_under_last=float((d[d["step"] == med.index[-1]]["err"] < 0).mean()),
                    rows=len(d), series=int(d["sid"].nunique()), origins=int(d["oid"].nunique()))
    t = Test(id="trend", family="time", kind="trend", title="signed error changes along the horizon (step vs sign)",
             sided="two", disc="early", z_all=float(z[0]), z_early=float(z[1]), z_late=float(z[2]),
             null_all=zn[:, 0], null_early=zn[:, 1], null_late=zn[:, 2], robust_fn=robust, numbers_fn=numbers)
    return [t]


def _short_rows(ctx):
    """steps not longer than the spacing between origins: each (series, date) appears once."""
    stride = ctx.info["stride"]
    return ctx.kidx < max(1, min(stride, ctx.H))


def runs(ctx, d):
    m = _short_rows(ctx)
    O = ctx.O
    if O < TH["min_origins_runs"]:
        return []
    seq = pd.factorize(ctx.sid[m].astype(np.int64) * ctx.H + ctx.kidx[m])[0]
    X = np.full((seq.max() + 1, O), np.nan)
    X[seq, ctx.oid[m]] = ctx.sgn[m]
    seq_sid = np.zeros(seq.max() + 1, int)
    seq_sid[seq] = ctx.sid[m]
    ne = ctx.info["n_early"]
    col_sets = [np.arange(O), np.arange(ne), np.arange(ne, O)]

    def stat(Xc, per_series=False):
        if Xc.shape[1] < TH["min_origins_runs"]:
            return NAN if not per_series else None
        mu = np.nanmean(Xc, axis=1, keepdims=True)
        Y = np.nan_to_num(Xc - mu)
        num = (Y[:, 1:] * Y[:, :-1]).sum(1)
        den = (Y * Y).sum(1)
        if per_series:
            return num, den
        return float(num.sum() / den.sum()) if den.sum() > 0 else NAN

    obs = np.array([stat(X[:, cs]) for cs in col_sets])
    rng = child_rng(ctx.seed, "runs")
    nul = np.empty((ctx.R, 3))
    for r in range(ctx.R):
        for i, cs in enumerate(col_sets):
            nul[r, i] = stat(X[:, rng.permutation(cs)]) if len(cs) >= TH["min_origins_runs"] else NAN
    z, zn, mu, sd = zscore(obs, nul)
    if not np.isfinite(z[0]):
        return []

    def robust(direction):
        if ctx.S < 2:
            return []
        num, den = stat(X, per_series=True)
        cb = np.bincount(seq_sid, weights=direction * num, minlength=ctx.S)
        worst = int(np.argmax(cb))
        keep = seq_sid != worst
        v = stat(X[keep])
        zz = (v - mu[0]) / sd[0]
        return [("without the worst series", bool(np.isfinite(zz) and direction * zz > q95(direction * zn[:, 0])),
                 dict(unit=worst, z=float(zz)))]

    def numbers():
        return dict(lag1_sign_corr=float(obs[0]), shuffled_mean=float(np.nanmean(nul[:, 0])),
                    steps_used=int(min(ctx.info["stride"], ctx.H)), sequences=int(X.shape[0]), origins=O,
                    series=ctx.S)
    t = Test(id="runs", family="time", kind="runs",
             title=f"same sign in consecutive origins at a fixed step (steps 1..{min(ctx.info['stride'], ctx.H)})",
             sided="two", disc="early", z_all=float(z[0]), z_early=float(z[1]), z_late=float(z[2]),
             null_all=zn[:, 0], null_early=zn[:, 1], null_late=zn[:, 2], robust_fn=robust, numbers_fn=numbers)
    return [t]


def cross_series_subset(ctx):
    """deterministic subset of series ids for the cross-series checks."""
    import hashlib
    labels = ctx.d.drop_duplicates("sid").sort_values("sid")["series"].astype(str).to_numpy()
    if ctx.S <= TH["max_series_cross"]:
        return np.arange(ctx.S)
    h = np.array([hashlib.md5(x.encode()).hexdigest() for x in labels])
    return np.sort(np.argsort(h)[:TH["max_series_cross"]])


def common_dates(ctx, d, hints):
    m = _short_rows(ctx)
    keep = cross_series_subset(ctx)
    if len(keep) < 3:
        return []
    ms = m & np.isin(ctx.sid, keep)
    smap = -np.ones(ctx.S, int)
    smap[keep] = np.arange(len(keep))
    dates, dcode = np.unique(ctx.did[ms], return_inverse=True)
    D = len(dates)
    if D < 10:
        return []
    X = np.zeros((len(keep), D))
    M = np.zeros((len(keep), D), bool)
    rs = smap[ctx.sid[ms]]
    X[rs, dcode] = ctx.sgn[ms]
    M[rs, dcode] = True
    # which subset each date belongs to (steps <= stride: one origin per date and series; take the majority)
    dsub = np.zeros(D)
    np.add.at(dsub, dcode, ctx.sub[ms])
    cnt = np.bincount(dcode, minlength=D)
    dsub = (dsub / np.maximum(cnt, 1)) > 0.5
    col_sets = [np.ones(D, bool), ~dsub, dsub]

    def Q(Xm):
        col = Xm.sum(0)
        out = []
        for cs in col_sets:
            den = (Xm[:, cs] ** 2).sum()
            out.append(float((col[cs] ** 2).sum() / den - 1) if den > 0 and cs.sum() >= 10 else NAN)
        return np.array(out)

    obs = Q(X)
    rng = child_rng(ctx.seed, "common_dates")
    nul = np.empty((ctx.R, 3))
    hot_null = np.empty(ctx.R)
    ar = np.arange(D)
    for r in range(ctx.R):
        off = rng.integers(D, size=len(keep))
        idx = (ar[None, :] + off[:, None]) % D
        Xs = np.take_along_axis(X, idx, 1)
        nul[r] = Q(Xs)
        den = np.sqrt((Xs ** 2).sum(0))
        u = np.where(den > 0, Xs.sum(0) / np.where(den > 0, den, 1), 0)
        hot_null[r] = np.abs(u).max()
    z, zn, mu, sd = zscore(obs, nul)
    den = np.sqrt((X ** 2).sum(0))
    u = np.where(den > 0, X.sum(0) / np.where(den > 0, den, 1), 0)
    thr = q95(hot_null)
    hot = np.where(np.abs(u) > thr)[0]
    # with few series the shuffled maximum already equals the largest possible value (all series agree), so
    # no date can ever exceed it. Then count the dates where all series agree against the same count on
    # shuffled data, and list them when there are more than chance gives.
    min_ser = max(3, int(np.ceil(0.5 * len(keep))))

    def all_agree(Xm, Mm):
        ss = (Xm ** 2).sum(0)
        return (Mm.sum(0) >= min_ser) & (ss > 0) & (np.abs(Xm.sum(0)) >= ss - 1e-9)

    unanimous = all_agree(X, M)
    hot_mode, n_unan, unan_null95 = "above the shuffled maximum", int(unanimous.sum()), None
    if len(hot) == 0 and thr >= np.sqrt(len(keep)) - 1e-9:
        cnt_null = np.empty(ctx.R)
        rng2 = child_rng(ctx.seed, "common_dates:unanimous")
        for r in range(ctx.R):
            off = rng2.integers(D, size=len(keep))
            idx = (ar[None, :] + off[:, None]) % D
            cnt_null[r] = all_agree(np.take_along_axis(X, idx, 1), np.take_along_axis(M, idx, 1)).sum()
        unan_null95 = float(q95(cnt_null))
        hot_mode = "all series agree (more such dates than on shuffled data)"
        if n_unan > unan_null95:
            hot = np.where(unanimous)[0]
    p_of_code = np.unique(d["p"].to_numpy())
    tmap = d.drop_duplicates("p").set_index("p")["t"]
    hot_list = []
    for i in hot[np.argsort(-np.abs(u[hot]), kind="stable")][:10]:
        p = p_of_code[dates[i]]
        col = X[:, i][M[:, i]]
        hot_list.append(dict(date=_tfmt(tmap.loc[p]), series=int(M[:, i].sum()), share_under=float((col < 0).mean()),
                             share_over=float((col > 0).mean()), u=float(u[i])))
    hints["hot_dates"] = dict(threshold=float(thr), dates=hot_list, n_hot=int(len(hot)), series_used=int(len(keep)),
                              mode=hot_mode, unanimous_dates=n_unan, unanimous_shuffled_p95=unan_null95)
    if not np.isfinite(z[0]):
        return []

    def robust(direction):
        res = []
        col = X.sum(0)
        worst_d = int(np.argmax(col ** 2 - (X ** 2).sum(0)))
        Xd = X.copy()
        Xd[:, worst_d] = 0
        v = Q(Xd)[0]
        zz = (v - mu[0]) / sd[0]
        res.append(("without the worst date", bool(np.isfinite(zz) and zz > q95(zn[:, 0])), dict(z=float(zz))))
        contrib = (X * (col[None, :] - X)).sum(1)
        ws = int(np.argmax(contrib))
        Xs = np.delete(X, ws, axis=0)
        v = Q(Xs)[0]
        zz = (v - mu[0]) / sd[0]
        res.append(("without the worst series", bool(np.isfinite(zz) and zz > q95(zn[:, 0])), dict(z=float(zz))))
        return res

    def numbers():
        return dict(excess_cross_series_sign_agreement=float(obs[0]), shuffled_mean=float(np.nanmean(nul[:, 0])),
                    dates=int(D), series=int(len(keep)), hot_dates=int(len(hot)))
    t = Test(id="common_dates", family="time", kind="common",
             title="many series wrong in the same direction on the same dates (steps up to the stride)",
             sided="up", disc="early", z_all=float(z[0]), z_early=float(z[1]), z_late=float(z[2]),
             null_all=zn[:, 0], null_early=zn[:, 1], null_late=zn[:, 2], robust_fn=robust, numbers_fn=numbers)
    return [t]


def series_bias(ctx, d):
    """per series: t-test of the signed error over origin blocks (steps up to the stride)."""
    if ctx.S < 2:
        return []
    keep = cross_series_subset(ctx)
    m = _short_rows(ctx)
    rng = child_rng(ctx.seed, "series_bias")
    labels = d.drop_duplicates("sid").sort_values("sid")["series"].astype(str).to_numpy()
    # block means per (series, origin)
    key = ctx.sid[m].astype(np.int64) * ctx.O + ctx.oid[m]
    nb = np.bincount(key, minlength=ctx.S * ctx.O).reshape(ctx.S, ctx.O)
    sb = np.bincount(key, weights=ctx.sgn[m], minlength=ctx.S * ctx.O).reshape(ctx.S, ctx.O)
    with np.errstate(invalid="ignore", divide="ignore"):
        B = np.where(nb > 0, sb / nb, np.nan)
    ne = ctx.info["n_early"]
    out = []
    R = ctx.R

    def tz(row):
        v = row[np.isfinite(row)]
        if len(v) < TH["min_blocks_t"]:
            return NAN
        sd = v.std(ddof=1)
        if sd == 0:
            return 8.0 * np.sign(v.mean()) if v.mean() != 0 else NAN
        return t_to_z(v.mean() / (sd / np.sqrt(len(v))), len(v) - 1)

    def tz_late(row):
        v = row[np.isfinite(row)]
        if len(v) < 2:
            return NAN
        sd = v.std(ddof=1)
        if sd == 0:
            return 8.0 * np.sign(v.mean()) if v.mean() != 0 else NAN
        return t_to_z(v.mean() / (sd / np.sqrt(len(v))), len(v) - 1)

    for s in keep:
        za, ze = tz(B[s]), tz(B[s, :ne])
        zl = tz_late(B[s, ne:]) if ctx.has_late else NAN
        if not np.isfinite(za) and not np.isfinite(ze):
            continue
        nul = rng.standard_normal((3, R))

        def robust(direction, s=s, nul=nul):
            row = B[s]
            fin = np.where(np.isfinite(row))[0]
            if len(fin) < 2:
                return []
            worst = fin[np.argmax(direction * row[fin])]
            r2 = row.copy()
            r2[worst] = np.nan
            zz = tz(r2)
            return [("without the worst origin", bool(np.isfinite(zz) and direction * zz > q95(direction * nul[0])),
                     dict(unit=int(worst), z=zz))]

        def numbers(s=s):
            x = d[d["sid"] == s]
            return dict(series_label=labels[s], median_serr=float(x["serr"].median()),
                        share_under=float((x["err"] < 0).mean()), rows=len(x), origins=int(x["oid"].nunique()),
                        same_sign_origins=float(np.nanmean(np.sign(B[s][np.isfinite(B[s])]) == np.sign(np.nanmean(B[s])))),
                        series=1)
        out.append(Test(id=f"series_bias:{s}", family="series", kind="series_bias",
                        title=f"series {labels[s]}: error of one sign across origins",
                        sided="two", disc="early", z_all=za, z_early=ze, z_late=zl, null_all=nul[0],
                        null_early=nul[1], null_late=nul[2], info=dict(series=labels[s]), robust_fn=robust,
                        numbers_fn=numbers))
    return out


def _max_split_t(m, minseg=2):
    """m: (rows, blocks) block means with NaN; -> max |Welch-free pooled t| over splits, argmax split, sign."""
    R_, B = m.shape
    best = np.zeros(R_)
    arg = np.zeros(R_, int)
    sgn = np.zeros(R_)
    fin = np.isfinite(m)
    x = np.where(fin, m, 0.0)
    n_tot = fin.sum(1)
    s_tot = x.sum(1)
    q_tot = (x * x).sum(1)
    cn = np.cumsum(fin, 1)
    cs = np.cumsum(x, 1)
    cq = np.cumsum(x * x, 1)
    for k in range(B - 1):
        n1, s1, q1 = cn[:, k], cs[:, k], cq[:, k]
        n2, s2, q2 = n_tot - n1, s_tot - s1, q_tot - q1
        ok = (n1 >= minseg) & (n2 >= minseg)
        with np.errstate(invalid="ignore", divide="ignore"):
            m1, m2 = s1 / n1, s2 / n2
            ss = (q1 - n1 * m1 ** 2) + (q2 - n2 * m2 ** 2)
            sp = np.sqrt(ss / np.maximum(n1 + n2 - 2, 1))
            t = (m2 - m1) / (sp * np.sqrt(1 / n1 + 1 / n2))
        t = np.where(ok & np.isfinite(t), t, 0.0)
        dfree = np.maximum(n1 + n2 - 2, 1)
        p = np.clip(sst.t.cdf(t, dfree), 1e-15, 1 - 1e-15)
        t = np.where(ok, sst.norm.ppf(p), 0.0)  # each split on the normal scale: light tails for the maximum
        upd = np.abs(t) > best
        best = np.where(upd, np.abs(t), best)
        arg = np.where(upd, k, arg)
        sgn = np.where(upd, np.sign(t), sgn)
    return best, arg, sgn


def breaks(ctx, d):
    """per series: the split between origins with the largest change of the signed error (block means per window,
    max t over splits against the same statistic on simulated independent windows). Found on early origins,
    confirmed when the late windows differ from the early ones in the same direction."""
    keep = cross_series_subset(ctx)
    m = _short_rows(ctx)
    O, ne = ctx.O, ctx.info["n_early"]
    if O < 5:
        return []
    # normal scores of the scaled error inside each series (robust, but keeps the size of a shift)
    x = np.zeros(ctx.n)
    serr = ctx.d["serr"].to_numpy()
    rk = pd.Series(serr[m]).groupby(ctx.sid[m]).rank(method="average")
    cnt = pd.Series(serr[m]).groupby(ctx.sid[m]).transform("size")
    x[m] = sst.norm.ppf((rk / (cnt + 1)).to_numpy())
    key = ctx.sid[m].astype(np.int64) * O + ctx.oid[m]
    nb = np.bincount(key, minlength=ctx.S * O).reshape(ctx.S, O)
    sb = np.bincount(key, weights=x[m], minlength=ctx.S * O).reshape(ctx.S, O)
    with np.errstate(invalid="ignore", divide="ignore"):
        Bm = np.where(nb > 0, sb / np.maximum(nb, 1), np.nan)[keep]
    rng = child_rng(ctx.seed, "breaks")
    R = ctx.R
    labels = d.drop_duplicates("sid").sort_values("sid")["series"].astype(str).to_numpy()
    pos = {"all": slice(0, O), "early": slice(0, ne)}
    obs = {k: _max_split_t(Bm[:, v]) for k, v in pos.items()}
    # null: independent normal windows with the same missing pattern (t is scale-free)
    nul = {}
    for k, v in pos.items():
        pat = np.isfinite(Bm[:, v])
        arr = np.empty((R, len(keep)))
        for r in range(R):
            sim = rng.standard_normal(pat.shape)
            sim[~pat] = np.nan
            arr[r] = _max_split_t(sim)[0]
        nul[k] = arr
    za, zna, mua, sda = zscore(obs["all"][0], nul["all"])
    ze, zne, mue, sde = zscore(obs["early"][0], nul["early"])
    late_null = rng.standard_normal((R, len(keep)))
    out = []
    starts = d.groupby("oid")["t"].min()
    for i, s in enumerate(keep):
        if not (np.isfinite(za[i]) or np.isfinite(ze[i])):
            continue
        row = Bm[i]
        k_all = int(obs["all"][1][i])
        k_e = int(obs["early"][1][i])
        dir_e = obs["early"][2][i] if np.isfinite(ze[i]) and obs["early"][2][i] != 0 else (obs["all"][2][i] or 1.0)
        # late confirmation: late windows vs all early windows, one-sided in the direction found early
        # (comparing with the early windows before the break only would reuse the selection of the break)
        zl = NAN
        if ctx.has_late:
            e_, l_ = row[:ne][np.isfinite(row[:ne])], row[ne:][np.isfinite(row[ne:])]
            if len(e_) >= 2 and len(l_) >= 2:
                sp = np.sqrt(((e_ - e_.mean()) ** 2).sum() + ((l_ - l_.mean()) ** 2).sum()) / np.sqrt(len(e_) + len(l_) - 2)
                if sp > 0:
                    tt = (l_.mean() - e_.mean()) / (sp * np.sqrt(1 / len(e_) + 1 / len(l_)))
                    zl = t_to_z(tt, len(e_) + len(l_) - 2) * dir_e

        def robust(direction, i=i, row=row, k_e=k_e, dir_e=dir_e):
            er = row[:ne].copy()
            after = np.where(np.isfinite(er[k_e + 1:]))[0] + k_e + 1
            if len(after) < 1:
                return [("without the worst origin", False, dict(n=0))]
            worst = after[np.argmax(dir_e * er[after])]
            er[worst] = np.nan
            v = _max_split_t(er[None, :])[0][0]
            zz = (v - mue[i]) / sde[i] if sde[i] > 0 else NAN
            return [("without the worst origin", bool(np.isfinite(zz) and zz > q95(zne[:, i])),
                     dict(unit=int(worst), z=float(zz) if np.isfinite(zz) else None))]

        def numbers(s=s, k=k_all):
            x_ = d[d["sid"] == s]
            cut_t = starts.iloc[min(k + 1, O - 1)]
            after, before = x_[x_["t"] >= cut_t], x_[x_["t"] < cut_t]
            return dict(series_label=labels[s], break_at=_tfmt(cut_t),
                        median_serr_before=float(before["serr"].median()) if len(before) else NAN,
                        median_serr_after=float(after["serr"].median()) if len(after) else NAN,
                        share_under_after=float((after["serr"] < 0).mean()) if len(after) else NAN,
                        share_under_before=float((before["serr"] < 0).mean()) if len(before) else NAN,
                        origins_after=int(after["oid"].nunique()), rows=len(x_), series=1)
        out.append(Test(id=f"break:{s}", family="series", kind="break",
                        title=f"series {labels[s]}: signed error changes between windows", sided="up", disc="early",
                        z_all=float(za[i]), z_early=float(ze[i]), z_late=float(zl) if np.isfinite(zl) else NAN,
                        null_all=zna[:, i], null_early=zne[:, i], null_late=late_null[:, i],
                        info=dict(series=labels[s]), robust_fn=robust, numbers_fn=numbers))
    return out


def swaps(ctx, d):
    """does a series' forecast fit another series' actual better than its own (in early and in late windows)?"""
    keep = cross_series_subset(ctx)
    if len(keep) < 2:
        return []
    ms = np.isin(ctx.sid, keep)
    smap = -np.ones(ctx.S, int)
    smap[keep] = np.arange(len(keep))
    T = ctx.O * ctx.H
    Sk = len(keep)
    F = np.full((Sk, T), np.nan)
    Y = np.full((Sk, T), np.nan)
    pos = ctx.oid[ms] * ctx.H + ctx.kidx[ms]
    F[smap[ctx.sid[ms]], pos] = d["forecast"].to_numpy()[ms]
    Y[smap[ctx.sid[ms]], pos] = d["actual"].to_numpy()[ms]
    sc = d.groupby("sid")["scale"].median().reindex(keep).to_numpy()
    early_cols = (np.arange(T) // ctx.H) < ctx.info["n_early"]
    if not ctx.has_late:
        early_cols[:] = True

    def cross(cols):
        E = np.full((Sk, Sk), np.nan)
        Yc = Y[:, cols] / sc[:, None]
        for i in range(Sk):
            Fi = F[i, cols]
            with np.errstate(invalid="ignore"):
                Ai = np.abs(Fi[None, :] / sc[:, None] - Yc)
            cnt = np.isfinite(Ai).sum(1)
            E[i] = np.where(cnt > 0, np.nansum(Ai, 1) / np.maximum(cnt, 1), np.nan)
        return E

    E = cross(early_cols)
    diag = np.diag(E).copy()
    E2 = E.copy()
    np.fill_diagonal(E2, np.inf)
    E2 = np.where(np.isfinite(E2), E2, np.inf)
    j = np.argmin(E2, 1)
    pairs = []
    for i in range(Sk):
        jj = j[i]
        if E2[i, jj] < diag[i] and j[jj] == i and i < jj and E2[jj, i] < diag[jj]:
            pairs.append((i, jj))
    labels = d.drop_duplicates("sid").sort_values("sid")["series"].astype(str).to_numpy()
    out = []
    thr = float(sst.norm.ppf(1 - TH["alpha"] / max(Sk, 1)))
    for i, jj in pairs:
        def dvec(cols, i=i, jj=jj):
            own = np.abs(F[i, cols] - Y[i, cols]) / sc[i] + np.abs(F[jj, cols] - Y[jj, cols]) / sc[jj]
            swp = np.abs(F[i, cols] - Y[jj, cols]) / sc[jj] + np.abs(F[jj, cols] - Y[i, cols]) / sc[i]
            dd = own - swp
            return dd[np.isfinite(dd)]
        def zsf(dd):
            den = np.sqrt((dd ** 2).sum())
            return float(dd.sum() / den) if den > 0 else NAN
        ze = zsf(dvec(early_cols))
        zl = zsf(dvec(~early_cols)) if ctx.has_late else NAN
        za = zsf(dvec(np.ones(T, bool)))
        si, sj = labels[keep[i]], labels[keep[jj]]

        def st_fn(t, fw, ze=ze, zl=zl, thr=thr):
            failed = []
            if not (np.isfinite(zl) and zl > thr):
                failed.append("repeats on late origins (above the bound for all series)")
            if not (ze > thr):
                failed.append("found on early origins above the bound for all series")
            return ("established" if not failed else "to_confirm"), failed

        def numbers(i=i, jj=jj, si=si, sj=sj):
            return dict(series_a=si, series_b=sj, mase_own_a=float(diag[i]), mase_with_b_actual=float(E[i, jj]),
                        mase_own_b=float(diag[jj]), mase_with_a_actual=float(E[jj, i]), series=2)
        out.append(Test(id=f"swap:{si}:{sj}", family="series", kind="swap",
                        title=f"series {si} and {sj}: each forecast fits the other series better", sided="up",
                        disc="all", z_all=za, z_early=ze, z_late=zl, null_all=np.full(ctx.R, np.nan),
                        null_early=np.full(ctx.R, np.nan), null_late=np.full(ctx.R, np.nan),
                        info=dict(series=[si, sj], bound=thr), numbers_fn=numbers, status_fn=st_fn))
    return out
