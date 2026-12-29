"""Step 6: is there signal left in the errors? Boosting bad/good and a shallow tree on the sign of the error.
Both are fitted on early origins and scored on late origins, against the same models fitted on shuffled labels."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor

from .config import THRESHOLDS as TH
from .engine import child_rng
from .tests import Test, q95

NAN = float("nan")


def _features(ctx, traits, idx):
    cols, names, bins = [], [], []
    for tr in traits:
        if tr.perm in ("step_case", "step_origin") and tr.name != "step":
            continue
        v = tr.codes[idx].astype(float)
        v[v < 0] = np.nan
        cols.append(v)
        names.append(tr.name + ("=" + "=".join(tr.alias) if tr.alias else ""))
        bins.append(list(tr.bins))
    return (np.column_stack(cols) if cols else np.zeros((len(idx), 0))), names, bins


def _side(name, labels, th, left):
    """a split on the bin number, written with the bin labels (the models see bin numbers, not raw values)."""
    k = int(np.floor(th))
    part = labels[:k + 1] if left else labels[k + 1:]
    if not part:
        return f"{name} missing" if left else f"{name} present"
    if len(part) == 1:
        txt = f"{name} = {part[0]}"
    elif len(part) <= 4:
        txt = f"{name} in {{{', '.join(str(x) for x in part)}}}"
    else:
        txt = f"{name} in {{{part[0]} ... {part[-1]}}} ({len(part)} bins)"
    return txt + (" or missing" if left and th >= -0.5 and k >= 0 else "")


def error_models(ctx, d, traits):
    if not ctx.has_late:
        return [], {"skipped": "one origin only: no later windows to check the models on"}
    rng = child_rng(ctx.seed, "models")
    n = ctx.n
    idx = np.arange(n)
    if n > TH["model_max_rows"]:
        idx = np.sort(rng.choice(n, TH["model_max_rows"], replace=False))
    X, names, bins = _features(ctx, traits, idx)
    if X.shape[1] == 0:
        return [], {"skipped": "no traits"}
    sub = ctx.sub[idx]
    w = ctx.w[idx]
    s = ctx.sgn[idx]
    e, l = sub == 0, sub == 1
    info = {"rows": int(len(idx)), "traits": names}
    out = []
    import lightgbm as lgb
    q = TH["model_q"]

    def labels(m):
        lo, hi = np.quantile(w[m], [q, 1 - q])
        y = np.full(m.sum(), -1)
        y[w[m] >= hi] = 1
        y[w[m] <= lo] = 0
        if hi <= lo:
            y[:] = -1
        return y
    ye, yl = labels(e), labels(l)
    Xe, Xl = X[e][ye >= 0], X[l][yl >= 0]
    ye2, yl2 = ye[ye >= 0], yl[yl >= 0]
    RM = TH["model_reps"]
    if len(ye2) >= 100 and len(yl2) >= 50 and len(np.unique(ye2)) == 2 and len(np.unique(yl2)) == 2:
        def fit(y):
            m = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=15,
                                   min_child_samples=max(20, len(y) // 100), n_jobs=1, verbose=-1, random_state=0,
                                   deterministic=True, force_col_wise=True)
            m.fit(Xe, y)
            return m
        m = fit(ye2)
        auc = float(roc_auc_score(yl2, m.predict_proba(Xl)[:, 1]))
        imp = m.booster_.feature_importance("gain")
        imp = imp / imp.sum() if imp.sum() > 0 else imp
        nul = np.array([roc_auc_score(yl2, fit(rng.permutation(ye2)).predict_proba(Xl)[:, 1]) for _ in range(RM)])
        info["badgood"] = dict(auc_late=auc, shuffled_mean=float(nul.mean()), shuffled_max=float(nul.max()),
                               importance={nm: float(v) for nm, v in sorted(zip(names, imp), key=lambda kv: -kv[1])})
        top = [nm for nm, v in sorted(zip(names, imp), key=lambda kv: -kv[1])[:3] if v > 0]

        z = (auc - nul.mean()) / nul.std() if nul.std() > 0 else NAN

        def st(t, fw, auc=auc, nul=nul, z=z):
            failed = []
            bound = fw["early"][0]
            t.checks = dict(found_all=dict(z=z, bound=bound, ok=bool(z > bound)))
            if not auc > nul.max():
                failed.append("late AUC above the best of the shuffled-label models")
            if not z > bound:
                failed.append("late AUC z above the maximum of all shuffled checks")
            st_ = "established" if not failed else ("to_confirm" if auc > q95(nul) else "clean")
            return st_, failed
        out.append(Test(id="model:badgood", family="model", kind="badgood",
                        title="boosting bad vs good points (corrected absolute error), fitted early, scored late",
                        sided="up", disc="all", z_all=z, z_early=NAN, z_late=z, null_all=nul, null_early=nul,
                        null_late=nul, info=dict(top=top), status_fn=st,
                        numbers_fn=lambda auc=auc, nul=nul, top=top: dict(auc_late=auc, shuffled_mean=float(nul.mean()),
                                                shuffled_max=float(nul.max()),
                                                top_traits=", ".join(f"{k} {info['badgood']['importance'][k]:.2f}"
                                                                     for k in top))))
    else:
        info["badgood"] = "too few labelled rows"
    # signed tree
    ne, nl = int(e.sum()), int(l.sum())
    if ne >= 200 and nl >= 50:
        msl = max(30, int(TH["tree_min_leaf_share"] * ne))
        Xe_, Xl_ = np.nan_to_num(X[e], nan=-1), np.nan_to_num(X[l], nan=-1)
        se, sl = s[e], s[l]
        base = se.mean()

        def gain(y):
            t = DecisionTreeRegressor(max_depth=TH["tree_depth"], min_samples_leaf=msl, random_state=0).fit(Xe_, y)
            return float(np.mean((sl - base) ** 2) - np.mean((sl - t.predict(Xl_)) ** 2)), t
        g, tree = gain(se)
        nul = np.array([gain(rng.permutation(se))[0] for _ in range(RM)])
        rules = _rules(tree, names, bins, Xe_, Xl_, se, sl, ctx.d["serr"].to_numpy()[idx][e], ctx.d["serr"].to_numpy()[idx][l])
        info["tree"] = dict(gain_late=g, shuffled_mean=float(nul.mean()), shuffled_max=float(nul.max()), rules=rules)

        z = (g - nul.mean()) / nul.std() if nul.std() > 0 else NAN

        def st(t, fw, g=g, nul=nul, z=z):
            failed = []
            bound = fw["early"][0]
            t.checks = dict(found_all=dict(z=z, bound=bound, ok=bool(z > bound)))
            if not (g > 0 and g > nul.max()):
                failed.append("late gain above the best of the shuffled-target trees")
            if not z > bound:
                failed.append("late gain z above the maximum of all shuffled checks")
            st_ = "established" if not failed else ("to_confirm" if g > 0 and g > q95(nul) else "clean")
            return st_, failed
        best = [r for r in rules if r["holds_later"]]
        best = sorted(best, key=lambda r: -abs(r["mean_sign_late"]) * r["n_late"])[:2]
        out.append(Test(id="model:tree", family="model", kind="tree",
                        title="shallow tree on the sign of the error, fitted early, scored late", sided="up",
                        disc="all", z_all=z, z_early=NAN, z_late=z, null_all=nul, null_early=nul, null_late=nul,
                        status_fn=st,
                        numbers_fn=lambda g=g, nul=nul, best=best: dict(gain_late=g, shuffled_max=float(nul.max()),
                                                rules="; ".join(f"{r['rule']}: share under early {r['under_early']:.0%}, "
                                                                f"late {r['under_late']:.0%} ({r['n_late']} late rows)"
                                                                for r in best))))
    else:
        info["tree"] = "too few rows"
    return out, info


def _rules(tree, names, bins, Xe, Xl, se, sl, re, rl):
    tt = tree.tree_
    paths = {}

    def walk(nd, path):
        if tt.children_left[nd] == -1:
            paths[nd] = " and ".join(path) or "all rows"
            return
        f, th = names[tt.feature[nd]], tt.threshold[nd]
        has_missing = bool((Xe[:, tt.feature[nd]] < 0).any())
        lt = _side(f, bins[tt.feature[nd]], th, True)
        if not has_missing:
            lt = lt.replace(" or missing", "")
        walk(tt.children_left[nd], path + [lt])
        walk(tt.children_right[nd], path + [_side(f, bins[tt.feature[nd]], th, False)])
    walk(0, [])
    le, ll = tree.apply(Xe), tree.apply(Xl)
    out = []
    for leaf, rule in paths.items():
        me, ml = le == leaf, ll == leaf
        if me.sum() == 0:
            continue
        r = dict(rule=rule, n_early=int(me.sum()), n_late=int(ml.sum()),
                 mean_sign_early=float(se[me].mean()), mean_sign_late=float(sl[ml].mean()) if ml.any() else NAN,
                 under_early=float((se[me] < 0).mean()), under_late=float((sl[ml] < 0).mean()) if ml.any() else NAN,
                 median_serr_early=float(np.median(re[me])), median_serr_late=float(np.median(rl[ml])) if ml.any() else NAN)
        r["holds_later"] = bool(ml.any() and np.sign(r["mean_sign_early"]) == np.sign(r["mean_sign_late"])
                                and abs(r["mean_sign_early"]) > 0)
        out.append(r)
    return out
