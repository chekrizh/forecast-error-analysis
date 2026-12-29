"""One status rule for every check.

established = (1) found: on early origins above the 95th percentile of the MAXIMUM over all checks of the same
              set on shuffled data (or, for checks over all origins, the maximum over that set);
              (2) confirmed: on late origins above its own 95th percentile, same direction
              (for breaks: most windows after the break agree);
              (3) robust: stays above its own 95th percentile without the worst series / origin / date.
to confirm  = above its own 95th percentile on all origins, or (1) holds, but some check fails.
"""
import numpy as np

from .config import THRESHOLDS as TH
from .tests import q95

NAN = float("nan")


def _adj(z, sided):
    z = np.asarray(z, float)
    return np.abs(z) if sided == "two" else z


def skewed(t, attr):
    """shuffled z-scores with a tail no bell curve has in a few hundred draws (a statistic that takes a few
    values, tiny fake bins): the z of such a check cannot be compared with the others."""
    a = np.asarray(getattr(t, attr), float)
    a = a[np.isfinite(a)]
    return bool(len(a) and np.abs(a).max() > TH["null_tail_max"])


def family_thresholds(tests):
    out = {}
    # the maximum over ALL checks that have shuffled values on that row set (not only those found there);
    # checks with skewed shuffled values are left out of the maximum and can be 'to confirm' at most
    for disc, attr in (("early", "null_early"), ("all", "null_all")):
        arr = [_adj(getattr(t, attr), t.sided) for t in tests if t.status_fn is None and not skewed(t, attr)]
        arr = [a for a in arr if np.isfinite(a).any()]
        if not arr:
            out[disc] = (NAN, 0)
            continue
        M = np.vstack(arr)
        with np.errstate(all="ignore"):
            mx = np.nanmax(M, axis=0)
        out[disc] = (q95(mx), len(arr))
    return out


def assign(tests, has_late):
    fw = family_thresholds(tests)
    n_valid = 0
    for t in tests:
        if t.status_fn is not None:
            t.status, t.failed = t.status_fn(t, fw)
            continue
        n_valid += 1
        own = q95(_adj(t.null_all, t.sided))
        za = t.z_all
        cand = bool(np.isfinite(za) and _adj(za, t.sided) > own)
        failed, checks = [], {}
        if t.disc == "early":
            ze = t.z_early
            d = 1.0 if t.sided == "up" else float(np.sign(ze) if np.isfinite(ze) and ze != 0 else np.sign(za) or 1.0)
            thr = fw["early"][0]
            disc_ok = bool(np.isfinite(ze) and d * ze > thr)
            checks["found_early"] = dict(z=ze, bound=thr, ok=disc_ok)
            if not disc_ok:
                failed.append("found on early origins above the maximum of all shuffled checks")
            zl = t.z_late
            if not has_late or not np.isfinite(zl):
                conf_ok = False
                failed.append("repeats on late origins (no late data for it)")
            else:
                lthr = q95(d * np.asarray(t.null_late))
                conf_ok = bool(d * zl > lthr)
                checks["late"] = dict(z=zl, bound=lthr, ok=conf_ok)
                if not conf_ok:
                    failed.append("repeats on late origins")
        else:
            d = 1.0 if t.sided == "up" else float(np.sign(za) or 1.0)
            thr = fw["all"][0]
            disc_ok = bool(np.isfinite(za) and d * za > thr)
            checks["found_all"] = dict(z=za, bound=thr, ok=disc_ok)
            if not disc_ok:
                failed.append("above the maximum of all shuffled checks")
            if t.conf_fn is not None:
                conf_ok, detail = t.conf_fn()
                checks["confirm"] = dict(ok=bool(conf_ok), detail=detail)
                if not conf_ok:
                    failed.append("consistent in the windows after it")
        if skewed(t, "null_early" if t.disc == "early" else "null_all"):
            t.info["skewed_shuffles"] = True
            failed.append("shuffled values too skewed for a bound (few distinct values or tiny bins)")
        if (cand or disc_ok) and t.robust_fn is not None:
            for nm, ok, det in t.robust_fn(d):
                checks[nm] = dict(ok=ok, **det)
                if not ok:
                    failed.append(nm)
        t.checks = checks
        t.info["direction"] = d
        t.failed = failed
        if disc_ok and not failed:
            t.status = "established"
        elif cand or disc_ok:
            t.status = "to_confirm"
        else:
            t.status = "clean"
    return fw, n_valid
