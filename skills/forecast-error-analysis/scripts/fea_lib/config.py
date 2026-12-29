"""All thresholds the report uses, in one place. They are printed in the report header.

Nothing here is tuned to a particular data set: every "is it bigger than chance" decision is made against
shuffled versions of the same data; these values only fix the level of the tests, sizes of bins and
budgets of time.
"""
VERSION = "fea-report 0.2.0"

THRESHOLDS = {
    "reps": 200,                 # shuffles per test (fixed seed)
    "alpha": 0.05,               # level: 'to confirm' = above the own 95th percentile; 'established' = above the
                                 # 95th percentile of the MAXIMUM over all tests of the same discovery set
    "early_share": 0.6,          # share of origins (earliest) used to find a finding; the rest confirm it
    "min_bin_rows": 8,           # a bin with fewer rows is merged into 'other' or dropped
    "numeric_bins": 5,           # numeric traits -> this many quantile bins
    "max_cat_levels": 24,        # integer traits with at most this many values are kept as categories
    "max_dom_levels": 31,        # day of month is kept day by day (a calendar month has at most 31)
    "max_group_levels": 30,      # grouping keys with more levels are not crossed with calendar traits
    "min_origins_block": 5,      # fewer origins: point traits are shuffled by whole origins + a cyclic step shift
    "min_origins_runs": 4,       # runs across origins need at least this many origins in a subset
    "min_blocks_t": 3,           # block t-tests (bias, coverage) need at least this many origins, else dates
    "min_scale_pairs": 3,        # seasonal differences needed before an origin for the scale from history
    "level_bins": 10,            # bins of the forecast level (within series) for the volume correction
    "model_max_rows": 40000,     # rows for the error models (deterministic subsample)
    "model_reps": 20,            # shuffled-label repeats for the error models
    "model_q": 0.2,              # bad / good = top / bottom share of the corrected absolute error
    "tree_depth": 3,
    "tree_min_leaf_share": 0.03,
    "max_rows": 500000,          # above this, a deterministic subsample of series (by hash of the id)
    "time_budget_s": 120,        # slices: shuffles are reduced (not below min_reps) to stay near this on one core
    "min_reps": 100,
    "max_series_cross": 300,     # series used in the cross-series checks (dates, swaps, breaks)
    "cp_consistency": 0.75,      # break: share of windows after it whose sign agrees
    "cp_min_post_origins": 2,    # break: windows after it
    "const_rel": 0.01,           # window counted as constant when std(actual) <= this x scale
    "hint_min": 5, "hint_max": 15,
    "max_report_findings": 10,
    "min_cycles_calendar": 2,    # a calendar trait is sliced only if the backtest covers 2+ of its cycles
    "identity_rel_tol": 1e-9,    # two numbers closer than this (relative) are 'the same' in the identity checks
    "identity_warn_share": 0.01, # an identity check warns when more than this share of rows / windows breaks it
    "identity_equal_warn": 0.2,  # forecast equal to the actual / to the naive in more rows than this = warning
                                 # (between identity_warn_share and this: a note; rounded counts coincide by chance)
    "identity_level_ratio": 3.0, # sum of forecast / sum of actual per series outside 1/3..3 = units look wrong
    "reference_rel_tol": 1e-6,   # forecast vs reference forecast: equal within this relative difference
    "response_min": 0.01,        # an input 'moves' the fact or the forecast when the relative change is above 1%
    "few_units": 20,             # protocol's rough guide: fewer series or origins behind a finding = 'to confirm'
    "worst_points_kept": 20,     # worst points saved with every run (worst_points.csv)
    "null_tail_max": 6.0,        # a shuffled z beyond this in a few hundred draws = not a bell curve (chance of
                                 # one such draw among 200 normal ones is below 1e-6): the check is kept out of the
                                 # common bound and cannot be 'established'
    "max_null_ties": 0.5,        # a check whose shuffled statistic equals its median in more than half of the
                                 # shuffles has no usable spread: not tested
    "min_null_draws": 0.5,       # a check needs a shuffled value in at least half of the shuffles (else: not tested)
    "run_min_mean_len": 1.5,     # a per-date trait whose values come in runs of this mean length or longer is
                                 # shuffled by whole runs (and binned steps by a cyclic shift), not date by date
}
