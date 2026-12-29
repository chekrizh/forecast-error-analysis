"""Shared arrays and the shuffle machinery for slices (traits -> errors).

Every slice statistic is computed for three row sets at once: all origins, early origins, late origins.
Fake traits keep the structure of the real one: they are shuffled at the level where the trait varies
(whole series, cases inside the same origin, dates, days, steps inside a window, or whole origins for traits
that vary per series and date), so a fake bin has the size and the clustering of the real bin.
"""
import zlib

import numpy as np
import pandas as pd

from .config import THRESHOLDS as TH


def child_rng(seed, name):
    return np.random.default_rng([seed, zlib.crc32(name.encode())])


class Ctx:
    def __init__(self, d, info, seed):
        self.d = d
        self.info = info
        self.seed = seed
        self.n = len(d)
        self.sid = d["sid"].to_numpy()
        self.oid = d["oid"].to_numpy()
        self.S, self.O = int(self.sid.max()) + 1, int(self.oid.max()) + 1
        self.did = pd.factorize(d["p"], sort=True)[0]
        if info["time_kind"] == "dt":
            self.dayid = pd.factorize(pd.to_datetime(d["t"]).dt.floor("D"), sort=True)[0]
        else:
            self.dayid = self.did
        self.cid = (self.sid.astype(np.int64) * self.O + self.oid)
        self.cid = pd.factorize(self.cid, sort=True)[0]
        self.nc = int(self.cid.max()) + 1
        self.kidx = pd.factorize(d["step"], sort=True)[0]
        self.H = int(self.kidx.max()) + 1
        self.sub = d["sub"].to_numpy().astype(np.int64)
        self.has_late = info["n_late"] > 0
        self.sgn = d["sgn"].to_numpy(float)
        self.w = d["w"].to_numpy(float)
        self.miss = d["miss"].to_numpy(float) if "miss" in d.columns else None
        _, first = np.unique(self.cid, return_index=True)
        self.case_first = first
        self.case_origin = self.oid[first]
        self.case_sid = self.sid[first]
        self.R = TH["reps"]

    # ------------------------------------------------------------------ fake traits
    def faker(self, codes, perm):
        n = self.n
        if perm in ("series", "date", "day", "case_all"):
            unit = {"series": self.sid, "date": self.did, "day": self.dayid, "case_all": self.cid}[perm]
            _, first = np.unique(unit, return_index=True)
            lab = codes[first]
            if len(lab) < 2:
                return None
            if perm in ("date", "day"):
                # a trait that stays the same over a run of consecutive dates (month, quarter, binned day of
                # month, a slow covariate) is shuffled by whole runs: errors of neighbouring dates are linked, so
                # a fake bin made of scattered dates is far too quiet (review: 19 of 20 clean backtests got an
                # 'established' month). Runs of length 1 (weekday, hour) give the old per-date shuffle.
                start = np.concatenate([[True], lab[1:] != lab[:-1]])
                run = np.cumsum(start) - 1
                n_runs = int(run[-1]) + 1
                if n_runs < len(lab) / TH["run_min_mean_len"]:
                    if n_runs < 2:
                        return None
                    run_lab = lab[start]
                    return lambda rng: rng.permutation(run_lab)[run][unit]
            return lambda rng: rng.permutation(lab)[unit]
        if perm == "case_origin":
            lab = codes[self.case_first]
            co = self.case_origin
            base = np.argsort(co, kind="stable")
            cid = self.cid

            def f(rng):
                pr = np.lexsort((rng.random(len(co)), co))
                new = np.empty_like(lab)
                new[base] = lab[pr]
                return new[cid]
            return f
        if perm == "step_origin":
            # steps shuffled inside each origin with the same shuffle for every series: a fake step keeps whole
            # dates together, so errors shared by all series on a date do not look like a horizon effect
            lut = np.full(self.H, -1, dtype=codes.dtype)
            lut[self.kidx] = codes
            if self.H < 2:
                return None
            oid, k, O, H = self.oid, self.kidx, self.O, self.H
            if (lut[1:] == lut[:-1]).mean() >= 1 - 1.0 / TH["run_min_mean_len"]:
                # binned steps (bins of neighbouring steps): a fake bin must stay a block of neighbouring steps,
                # because errors along one horizon are linked -> a random cyclic shift of the steps per origin
                return lambda rng: lut[(k + rng.integers(H, size=O)[oid]) % H]
            return lambda rng: lut[np.argsort(rng.random((O, H)), axis=1)[oid, k]]
        if perm == "step_shift":
            # the step index itself, moved by a random cyclic shift inside each origin (same for every series):
            # keeps the order of the steps, so errors linked along the horizon do not look like a trend
            if self.H < 3:
                return None
            oid, k, O, H = self.oid, self.kidx, self.O, self.H
            return lambda rng: ((k + rng.integers(H, size=O)[oid]) % H).astype(codes.dtype)
        if perm == "step_case":
            order = np.lexsort((self.kidx, self.cid))
            lens = np.bincount(self.cid)
            if lens.max() < 2:
                return None
            if (lens == lens[0]).all():
                L = lens[0]
                M = codes[order].reshape(-1, L)

                def f(rng):
                    idx = np.argsort(rng.random(M.shape), axis=1)
                    out = np.empty(n, dtype=codes.dtype)
                    out[order] = np.take_along_axis(M, idx, 1).ravel()
                    return out
                return f
            base = np.argsort(self.cid, kind="stable")
            cid = self.cid

            def f(rng):
                pr = np.lexsort((rng.random(n), cid))
                out = np.empty(n, dtype=codes.dtype)
                out[base] = codes[pr]
                return out
            return f
        if perm == "origin_block":
            S, O, H = self.S, self.O, self.H
            shift = O < TH["min_origins_block"]
            if O == 1 and H == 1:
                return None
            if S * O * H <= max(5e7, 30 * n):
                T3 = np.full((S, O, H), -1, dtype=np.int32)
                T3[self.sid, self.oid, self.kidx] = codes
                sid, oid, k = self.sid, self.oid, self.kidx

                def f(rng):
                    pi = rng.permutation(O)
                    tau = int(rng.integers(H)) if shift else 0
                    return T3[sid, pi[oid], (k + tau) % H]
                return f
            T2 = np.full((self.nc, H), -1, dtype=np.int32)
            T2[self.cid, self.kidx] = codes
            cid, k = self.cid, self.kidx
            return lambda rng: T2[rng.permutation(self.nc)[cid], k]
        raise ValueError(perm)

    # ------------------------------------------------------------------ bin statistics
    def binstats(self, c, K, g=None, G=1, mask=None, stats=("bias", "abs", "miss")):
        ok = c >= 0
        cc = c
        if g is not None:
            ok = ok & (g >= 0)
            cc = g.astype(np.int64) * K + c
        if mask is not None:
            ok = ok & mask
        cc = cc[ok].astype(np.int64)
        sb = self.sub[ok]
        KK = G * K
        idx = cc + KK * sb
        n = np.bincount(idx, minlength=2 * KK).reshape(2, KK).astype(float)
        n3 = np.vstack([n.sum(0), n[0], n[1]])
        n3g = np.repeat(n3.reshape(3, G, K).sum(2), K, axis=1)
        res = {"n": n3}
        with np.errstate(divide="ignore", invalid="ignore"):
            for st in stats:
                wv = {"bias": self.sgn, "abs": self.w, "miss": self.miss}[st]
                if wv is None:
                    continue
                s = np.bincount(idx, weights=wv[ok], minlength=2 * KK).reshape(2, KK)
                s3 = np.vstack([s.sum(0), s[0], s[1]])
                s3g = np.repeat(s3.reshape(3, G, K).sum(2), K, axis=1)
                if st == "abs":
                    val = (s3 / s3g) / (n3 / n3g)
                else:
                    val = s3 / n3 - (s3g - s3) / (n3g - n3)
                # a bin with too few rows in a row set (all / early / late) has no usable statistic there, real or
                # fake: a fake bin of 2 rows gives wild values that would raise the bound for every check
                val[(n3 < TH["min_bin_rows"]) | (n3g - n3 < TH["min_bin_rows"])] = np.nan
                res[st] = val
        return res
