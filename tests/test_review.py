"""Small tests for the fixes and additions of the review. Run from the repository root: python -I -m pytest -q tests. Every test builds its own small backtest with a fixed seed."""
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "skills", "forecast-error-analysis", "scripts"))

import fea_report  # noqa: E402
from fea_lib import extras as X, models, prep  # noqa: E402
from fea_lib.config import THRESHOLDS as TH  # noqa: E402
from fea_lib.engine import Ctx  # noqa: E402
from fea_lib.load import parse_time  # noqa: E402

TMP = tempfile.mkdtemp(prefix="fea_test_")
import atexit, shutil  # noqa: E402
atexit.register(shutil.rmtree, TMP, True)


def make(S=8, O=8, H=14, stride=14, seed=0, start="2023-01-02", noise=0.05, effect=None, hist_days=120):
    """clean backtest: weekly profile, actual = forecast * (1 + noise); effect(df) may change the actual.
    Returns (backtest frame, history frame)."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start)
    n = hist_days + stride * (O - 1) + H
    rows, hist = [], []
    for s in range(S):
        level = 100.0 * (s + 1)
        prof = 1 + 0.3 * np.sin(2 * np.pi * (np.arange(n) % 7) / 7)
        y = level * prof * (1 + rng.normal(0, noise, n))
        for i in range(n):
            hist.append((f"s{s}", t0 + pd.Timedelta(days=i), y[i]))
        for o in range(O):
            for h in range(H):
                i = hist_days + o * stride + h
                rows.append((f"s{s}", t0 + pd.Timedelta(days=hist_days + o * stride - 1), t0 + pd.Timedelta(days=i), h + 1,
                             y[i], level * prof[i], "a" if s % 2 == 0 else "b"))
    df = pd.DataFrame(rows, columns=["id", "cut", "timestamp", "step", "actual", "forecast", "grp"])
    hs = pd.DataFrame(hist, columns=["id", "timestamp", "actual"])
    if effect is not None:
        df = effect(df)
        m = df.drop_duplicates(["id", "timestamp"]).set_index(["id", "timestamp"])["actual"]
        k = pd.MultiIndex.from_frame(hs[["id", "timestamp"]])
        hs["actual"] = np.where(k.isin(m.index), m.reindex(k).to_numpy(), hs["actual"])
    return df, hs


def run(df, name, extra=(), reps=60):
    p, out = os.path.join(TMP, name + ".csv"), os.path.join(TMP, name)
    df.to_csv(p, index=False)
    fea_report.main([p, "--out", out, "--quiet", "--reps", str(reps)] + list(extra))
    return json.load(open(out + "/report.json")), open(out + "/report.md").read()


def save(df, name):
    p = os.path.join(TMP, name + ".csv")
    df.to_csv(p, index=False)
    return p


# ------------------------------------------------------------------ fixes
def test_same_seed_same_report():
    df, _ = make()
    a, _ = run(df, "det1")
    b, _ = run(df, "det1")
    a["info"].pop("seconds"), b["info"].pop("seconds")
    assert a == b


def _ctx(df):
    """the Ctx of a frame, built the way fea_report does it."""
    class A:
        season = None
    notes = []
    from fea_lib import load
    args = fea_report.parse(["x", "--out", TMP])
    R, avail, _ = load.detect_roles(df, args)
    rest, _ = load.classify_rest(df, R, avail, args, notes)
    sc = load.choose_series(df, R, rest, args, notes)
    d, info = prep.build(df.reset_index(drop=True), R, sc, args, notes)
    info = prep.design(d, info)
    d = prep.scale_and_history(d, info, notes)
    info = prep.design(d, info)
    d = prep.split_early_late(prep.errors(d, info), info)
    return Ctx(d, info, 0), d, info


def test_month_is_shuffled_by_whole_runs():
    df, _ = make(S=3, O=10, H=30, stride=30, hist_days=30)
    ctx, d, info = _ctx(df)
    month = pd.to_datetime(d["t"]).dt.month.to_numpy().astype(np.int32)
    fk = ctx.faker(month, "date")
    fake = fk(np.random.default_rng(1))
    per_date = pd.Series(fake).groupby(ctx.did).first().to_numpy()
    real = pd.Series(month).groupby(ctx.did).first().to_numpy()
    runs = lambda v: int((v[1:] != v[:-1]).sum()) + 1
    assert runs(per_date) <= runs(real)            # fake months are still blocks of neighbouring dates
    # weekday (runs of length 1) keeps the per-date shuffle: many more runs than months
    wd = pd.to_datetime(d["t"]).dt.day_of_week.to_numpy().astype(np.int32)
    fw = ctx.faker(wd, "date")(np.random.default_rng(1))
    assert runs(pd.Series(fw).groupby(ctx.did).first().to_numpy()) > 5 * runs(real)


def test_binned_steps_are_shifted_as_blocks():
    df, _ = make(S=3, O=6, H=30, stride=30, hist_days=30)
    ctx, d, info = _ctx(df)
    codes = (ctx.kidx // 6).astype(np.int32)        # 5 bins of 6 neighbouring steps
    fake = ctx.faker(codes, "step_origin")(np.random.default_rng(2))
    one = fake[(ctx.sid == 0) & (ctx.oid == 0)]
    assert (one[1:] != one[:-1]).sum() <= 5         # still blocks (one more boundary from the wrap-around)
    assert np.array_equal(np.sort(np.bincount(one)), np.sort(np.bincount(codes[(ctx.sid == 0) & (ctx.oid == 0)])))


def test_clean_backtest_with_slow_errors_gets_no_established_calendar_slice():
    rng = np.random.default_rng(5)
    df, _ = make(S=6, O=12, H=61, stride=61, hist_days=0, noise=0.0, start="2021-04-30")
    days = np.sort(df["timestamp"].unique())
    common = np.zeros(len(days))
    for i in range(1, len(days)):
        common[i] = 0.97 * common[i - 1] + rng.normal(0, 0.25)
    off = df.groupby(["id", "cut"]).ngroup().map(dict(enumerate(rng.normal(0, 0.5, df.groupby(["id", "cut"]).ngroups))))
    e = pd.Series(common, index=days).reindex(df["timestamp"]).to_numpy() + off.to_numpy() + rng.normal(0, 0.5, len(df))
    df["actual"] = df["forecast"] * (1 + 0.05 * e)
    J, _ = run(df.drop(columns=["grp"]), "placebo_month", reps=100)
    est = [f["title"] for f in J["findings"] if f["status"] == "established"]
    assert not [t for t in est if t.startswith(("month", "weekday", "day_of_month", "step"))], est


def test_hot_dates_are_listed_with_few_series():
    def eff(df):
        hot = np.sort(df["timestamp"].unique())[[5, 10, 25, 40, 47, 60, 70, 82, 95, 101]]
        df.loc[df["timestamp"].isin(hot), "actual"] *= 1.6
        return df
    J, md = run(make(S=6, O=8, H=14, effect=eff)[0], "hot")
    hd = J["hints"]["hot_dates"]
    # 6 series: the old rule (above the shuffled maximum) could never list a date; now the 10 planted ones show
    assert hd["n_hot"] >= 10 and hd["unanimous_shuffled_p95"] is not None
    assert "Dates where many of 6 series miss" in md


def test_single_day_of_month_is_a_bin():
    def eff(df):
        df.loc[pd.to_datetime(df["timestamp"]).dt.day == 15, "actual"] *= 1.4
        return df
    J, _ = run(make(S=8, O=10, H=28, stride=28, effect=eff)[0], "dom")
    hit = [f for f in J["findings"] if f["info"].get("trait") == "day_of_month" and f["info"].get("bin") == "15"]
    assert hit and all(f["z_all"] < 0 for f in hit if f["kind"] == "bias")


def test_all_zero_actual_stops_with_a_message():
    df, _ = make(S=2, O=3)
    df["actual"] = 0.0
    try:
        run(df, "zeros")
    except SystemExit as e:
        assert "no usable rows" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_all_zero_series_in_the_middle_is_dropped_without_crash():
    df, _ = make(S=4, O=3)
    sids = sorted(df["id"].unique())
    df.loc[df["id"] == sids[1], "actual"] = 0.0   # not the last series: leaves a hole in the series codes
    rep, md = run(df, "zero_middle")
    assert md and rep  # before the fix: IndexError in the slice labels


def test_time_stamps_with_summer_time_offsets_keep_the_local_day():
    s = pd.Series(pd.date_range("2024-03-29", periods=5, freq="D", tz="Europe/Prague").astype(str))
    v, kind = parse_time(s)
    assert kind == "dt" and list(v.dt.day) == [29, 30, 31, 1, 2] and (v.dt.hour == 0).all()
    v2, _ = parse_time(pd.Series(pd.date_range("2024-03-29", periods=3, freq="D", tz="Europe/Prague")))
    assert (v2.dt.hour == 0).all()


def test_worst_case_table_has_matching_header_without_groups():
    _, md = run(make(S=4, O=4)[0].drop(columns=["grp"]), "nogroup")
    lines = md.split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("| series | origin | case MASE"))
    assert lines[i].count("|") == lines[i + 1].count("|") == lines[i + 2].count("|")


def test_tree_rules_are_written_with_bin_labels():
    assert models._side("temp", ["-4..11", "11..20", "20..30"], 0.5, True) == "temp = -4..11 or missing"
    assert models._side("temp", ["-4..11", "11..20", "20..30"], 0.5, False) == "temp in {11..20, 20..30}"
    assert models._side("region", ["north", "south"], -0.5, True) == "region missing"


# ------------------------------------------------------------------ additions
def test_stated_score_reproduced_and_not():
    df, hs = make(S=4, O=5)
    h = save(hs, "hist_score")
    J, md = run(df, "score0", ["--history", h])
    true = next(v["value"] for v in J["info"]["score_variants"] if v["metric"].startswith("mase (scale: lag 7") and v["averaging"] == "mean over series")
    J1, md1 = run(df, "score1", ["--history", h, "--stated-score", f"{true:.3f}"])
    assert J1["info"]["score_check"]["reproduced"] and "Stated score REPRODUCED" in md1
    J2, md2 = run(df, "score2", ["--history", h, "--stated-score", f"{true * 1.2:.3f}"])
    assert not J2["info"]["score_check"]["reproduced"] and "NOT REPRODUCED" in md2
    J3, md3 = run(df, "score3", ["--stated-score", f"{df.eval('abs(forecast - actual)').mean():.4f}", "--stated-metric", "mae"])
    assert J3["info"]["score_check"]["reproduced"]


def test_history_gives_the_textbook_mase_scale():
    df, hs = make(S=2, O=3, hist_days=60)
    J, _ = run(df, "hist_scale", ["--history", save(hs, "hist_scale_h")])
    assert J["info"]["scale_sources"] == {"history before the origin": 1.0}
    # by hand for series s0, first window
    y = hs[hs.id == "s0"].set_index("timestamp")["actual"]
    first = df[(df.id == "s0")].timestamp.min()
    past = y[y.index < first]
    scale = np.abs(past.to_numpy()[7:] - past.to_numpy()[:-7]).mean()
    w = df[(df.id == "s0") & (df.cut == df.cut.min())]
    mase_hand = (np.abs(w.forecast - w.actual) / scale).mean()
    assert abs(J["hints"]["per_origin"][0]["mase"] - 0) >= 0     # report ran
    ctx_rows = pd.read_csv(os.path.join(TMP, "hist_scale", "worst_points.csv"))
    assert len(ctx_rows) > 0
    # the first case of s0 in the hints or recomputed through the library
    notes = []
    from fea_lib import load
    args = fea_report.parse([save(df, "hs2"), "--out", TMP, "--history", save(hs, "hist_scale_h")])
    R, avail, _ = load.detect_roles(df, args)
    d, info = prep.build(df, R, ["id"], args, notes)
    info = prep.design(d, info)
    hist, _ = X.load_history(hs, args, R, ["id"], d, info, notes)
    d = prep.errors(prep.scale_and_history(d, info, notes, hist), prep.design(d, info))
    got = d[(d.series == "s0") & (d.oid == 0)]["abs_serr"].mean()
    assert abs(got - mase_hand) < 1e-9


def test_reference_forecast_same_and_different():
    df, _ = make(S=4, O=4)
    ref = df[["id", "cut", "timestamp", "step", "forecast"]].copy()
    J, md = run(df, "ref_same", ["--reference", save(ref, "ref_same_r")])
    assert J["info"]["reference"]["result"] == "ok" and J["info"]["reference"]["rows_equal"] == 1.0
    ref2 = ref.copy()
    ref2.loc[ref2.id == "s2", "forecast"] *= 1.05
    J, md = run(df, "ref_diff", ["--reference", save(ref2, "ref_diff_r")])
    r = J["info"]["reference"]
    assert r["result"] == "WARNING" and list(r["differs_by_series"]) == ["s2"] and "NOT the reference model's" in md


def _id(J, start):
    return next(r for r in J["info"]["identity"] if r["check"].startswith(start))


def test_identity_checks_flag_naive_copy_duplicate_and_negative():
    df, hs = make(S=4, O=4)
    h = save(hs, "idh")
    y = hs.set_index(["id", "timestamp"])["actual"]
    nv = df.copy()                                   # forecast = seasonal naive
    last = pd.to_datetime(nv["cut"])
    k = np.ceil((pd.to_datetime(nv["timestamp"]) - last).dt.days / 7).astype(int)
    nv["forecast"] = y.reindex(pd.MultiIndex.from_arrays([nv["id"], pd.to_datetime(nv["timestamp"]) - pd.to_timedelta(7 * k, unit="D")])).to_numpy()
    J, _ = run(nv, "id_naive", ["--history", h])
    assert _id(J, "forecast is not just the seasonal naive")["result"] == "WARNING"
    cp = df.copy(); cp["forecast"] = cp["actual"]
    J, _ = run(pd.concat([cp.iloc[:200], df.iloc[200:]]), "id_copy")
    assert _id(J, "forecast is not a copy")["result"] == "WARNING"
    du = df.copy(); du.loc[du.id == "s1", "forecast"] = du.loc[du.id == "s0", "forecast"].to_numpy()
    J, _ = run(du, "id_dup")
    assert _id(J, "every series has its own forecast")["result"] == "WARNING"
    ng = df.copy(); ng.loc[ng.index[:40], "forecast"] = -1.0
    J, _ = run(ng, "id_neg")
    assert _id(J, "forecast stays in the range")["result"] == "WARNING"
    J, _ = run(df, "id_clean", ["--history", h])
    assert all(r["result"] != "WARNING" for r in J["info"]["identity"]), J["info"]["identity"]


def test_overlap_is_measured_and_warned():
    df, _ = make(S=4, O=8, H=14, stride=7)
    J, md = run(df, "overlap")
    of = J["info"]["overlap_facts"]
    assert J["info"]["overlap"] and "WARNING, windows overlap" in md
    assert of["max_origins_per_date"] == 2 and abs(of["rows_per_series_date"] - 4 * 8 * 14 / (4 * 63)) < 1e-5
    assert of["pairs"] == 4 * 7 * 7 and of["revision_zero_share"] == 1.0   # the toy forecast ignores the origin
    assert _id(J, "the forecast of a date changes with the origin")["result"] == "WARNING"
    J2, md2 = run(make(S=4, O=8, H=14, stride=14)[0], "no_overlap")
    assert "WARNING, windows overlap" not in md2 and J2["info"]["overlap_facts"]["points_from_several_origins"] == 0


def test_slice_by_actual_is_shown_as_regression_to_the_mean():
    J, md = run(make(S=6, O=6, noise=0.1)[0], "actual_slice")     # a clean forecast
    a = J["info"]["actual_slice"]
    assert a["spread_actual"] > 0.3 and abs(a["spread_forecast"]) < 0.15
    assert abs(a["spread_actual"] - a["spread_clean_redraw"]) < 0.15
    assert "Do not conclude from a slice by the actual" in md


def test_covariate_is_sliced_inside_groups():
    def eff(df):
        rng = np.random.default_rng(3)
        day = {t: v for t, v in zip(np.sort(df["timestamp"].unique()), rng.normal(15, 8, df["timestamp"].nunique()))}
        df["temp"] = df["timestamp"].map(day) + rng.normal(0, 1, len(df))
        df.loc[(df.grp == "b") & (df.temp > 22), "actual"] *= 0.7
        return df
    J, _ = run(make(S=10, O=10, effect=eff)[0], "cov_cell")
    cells = [f for f in J["findings"] if f["info"].get("trait") == "temp" and f["info"].get("group") == "grp"]
    assert any(f["info"]["group_level"] == "b" for f in cells)


def test_declared_input_that_does_not_move_the_forecast():
    def eff(df):
        rng = np.random.default_rng(4)
        df["promo"] = (rng.random(len(df)) < 0.15).astype(int)
        df.loc[df.promo == 1, "actual"] *= 1.5
        return df
    J, md = run(make(S=6, O=6, effect=eff)[0], "resp", ["--model-inputs", "promo,price"])
    r = next(x for x in J["info"]["responses"] if x["input"] == "promo")
    assert r["fact_moves"] > 0.3 and abs(r["forecast_moves"]) < 0.01 and "does not move the forecast" in r["flag"]
    assert J["info"]["declared_missing"] == ["price"]


def test_history_traits_last_year_and_event_share():
    def eff(df):
        df["promo"] = ((pd.to_datetime(df["timestamp"]).dt.day % 9) == 0).astype(int)
        return df
    df, hs = make(S=4, O=4, hist_days=420, effect=eff)
    hs["promo"] = ((pd.to_datetime(hs["timestamp"]).dt.day % 9) == 0).astype(int)
    J, _ = run(df, "hist_traits", ["--history", save(hs, "hist_traits_h")])
    assert J["info"]["last_year_move"]["steps_per_year"] == 365
    assert J["info"]["history"]["event_columns"] == ["promo"] and J["info"]["event_history_window"] == 28


def test_gini():
    assert abs(X._gini([1, 1, 1, 1])) < 1e-12 and abs(X._gini([0, 0, 0, 1]) - 0.75) < 1e-12


def test_two_origins_cannot_establish_the_overall_sign():
    df, _ = make(S=6, O=2, H=28, stride=28)
    df["actual"] *= 1.1                                   # every point under-forecast
    J, _ = run(df, "two_origins")
    f = [x for x in J["findings"] if x["id"] == "overall_bias"]
    assert f and f[0]["status"] == "to_confirm" and any("dates used as blocks" in x for x in f[0]["failed"])


def test_constant_forecast_still_shows_the_weekday():
    # nearly every error has one sign: many sign checks have shuffled values with a few distinct values; they
    # must not raise the bound so far that the plain weekday miss of a flat forecast is lost
    # stride 31: with a stride that is a multiple of 7 the step IS the weekday, and the size of the error is
    # read after correcting for the step, so a weekday effect on the size cannot show at all (known limit)
    df, _ = make(S=8, O=9, H=28, stride=31)
    df["forecast"] = df.groupby("id")["actual"].transform("min") * 0.9
    J, _ = run(df, "flat", reps=200)
    est = [x for x in J["findings"] if x["status"] == "established" and x["info"].get("trait") == "weekday"]
    assert est, [(x["title"], x["status"]) for x in J["findings"][:5]]
    assert _id(J, "forecast moves inside a window")["result"] == "WARNING"


def test_real_month_effect_is_still_found():
    def eff(df):
        df.loc[pd.to_datetime(df["timestamp"]).dt.month == 7, "actual"] *= 1.25
        return df
    df, _ = make(S=8, O=18, H=61, stride=61, hist_days=0, start="2021-01-01", effect=eff)
    J, _ = run(df.drop(columns=["grp"]), "month_real", reps=200)
    hit = [x for x in J["findings"] if x["info"].get("trait") == "month" and x["info"].get("bin") == "7" and x["kind"] == "bias"]
    assert hit and hit[0]["z_all"] < 0 and hit[0]["status"] in ("established", "to_confirm"), hit


if __name__ == "__main__":
    fails = 0
    for k, v in sorted(globals().items()):
        if k.startswith("test_") and callable(v):
            try:
                v()
                print("ok  ", k)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", k, repr(e)[:300])
    sys.exit(1 if fails else 0)
