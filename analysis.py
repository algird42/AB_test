"""Statistics for the dashboard: power, SRM, CUPED, peeking, CATE, DiD, PSM, synthetic control."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

import data_gen as dg

Z975 = stats.norm.ppf(0.975)


# ---------------------------------------------------------------- design
def sample_size(p: float, mde: float, alpha: float = 0.05, power: float = 0.8, var_reduction: float = 0.0) -> float:
    """Per-group sample size for a two-sided z-test of proportions (MDE as an absolute share)."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    var = p * (1 - p) + (p + mde) * (1 - p - mde)
    return (za + zb) ** 2 * var * (1 - var_reduction) / mde**2


def srm_test(n_a: int, n_b: int, share_a: float = 0.5) -> float:
    total = n_a + n_b
    return stats.chisquare([n_a, n_b], [total * share_a, total * (1 - share_a)]).pvalue


def smd(df: pd.DataFrame, group_col: str, treat_value, weights=None) -> pd.DataFrame:
    """Standardized mean differences for covariates (categories -> dummies)."""
    X = pd.get_dummies(
        df[["segment", "platform", "region", "age", "pre_engagement"]],
        columns=["segment", "platform", "region"], dtype=float,
    )
    X = X.drop(columns=["segment_Returning", "platform_iOS"])
    t = (df[group_col] == treat_value).to_numpy()
    rows = []
    for c in X.columns:
        x = X[c].to_numpy()
        a, b = x[t], x[~t]
        wb = None if weights is None else weights[~t]
        mb = np.average(b, weights=wb)
        vb = np.average((b - mb) ** 2, weights=wb)
        pooled = np.sqrt((a.var() + b.var()) / 2)  # denominator is computed before weighting
        rows.append((c, (a.mean() - mb) / pooled if pooled > 0 else 0.0))
    nice = {"age": "Age", "pre_engagement": "Pre-test engagement", "segment_New": "New user",
            "platform_Android": "Android"}
    out = pd.DataFrame(rows, columns=["covariate", "smd"])
    out["covariate"] = out["covariate"].map(lambda c: nice.get(c, c.replace("region_", "Region: ")))
    return out


# ---------------------------------------------------------------- A/B result
def diff_ci(y_t: np.ndarray, y_c: np.ndarray) -> tuple[float, float, float, float]:
    """Absolute difference in means, SE, and lower/upper bounds of the 95% CI."""
    d = y_t.mean() - y_c.mean()
    se = np.sqrt(y_t.var(ddof=1) / len(y_t) + y_c.var(ddof=1) / len(y_c))
    return d, se, d - Z975 * se, d + Z975 * se


def metric_table(df: pd.DataFrame) -> pd.DataFrame:
    """Relative effect (%) with a delta-method 95% CI for every metric."""
    t = df["group"] == "Test"
    rows = []
    for col, meta in dg.METRICS.items():
        yt, yc = df.loc[t, col].to_numpy(float), df.loc[~t, col].to_numpy(float)
        mt, mc = yt.mean(), yc.mean()
        vt, vc = yt.var(ddof=1) / len(yt), yc.var(ddof=1) / len(yc)
        rel = mt / mc - 1
        se = np.sqrt(vt / mc**2 + mt**2 * vc / mc**4)
        p = 2 * stats.norm.sf(abs(rel / se))
        rows.append(dict(metric=col, name=meta["name"], kind=meta["kind"], good=meta["good"],
                         control=mc, test=mt, abs=mt - mc, rel=rel, lo=rel - Z975 * se, hi=rel + Z975 * se, p=p))
    return pd.DataFrame(rows)


def cuped(df: pd.DataFrame, y: str = "retention_d7") -> dict:
    """Naive estimate vs. CUPED regression on pre-test covariates."""
    d = df.assign(t=(df["group"] == "Test").astype(int))
    naive = smf.ols(f"{y} ~ t", d).fit(cov_type="HC1")
    # CUPED in regression form: theta-adjustment for pre-test covariates
    adj = smf.ols(f"{y} ~ t + pre_engagement + C(segment) + C(platform)", d).fit(cov_type="HC1")
    res = {}
    for name, m in [("Naive", naive), ("CUPED", adj)]:
        est, se = m.params["t"], m.bse["t"]
        res[name] = dict(est=est, se=se, lo=est - Z975 * se, hi=est + Z975 * se, p=m.pvalues["t"])
    res["reduction"] = 1 - res["CUPED"]["se"] / res["Naive"]["se"]
    res["var_reduction"] = 1 - (res["CUPED"]["se"] / res["Naive"]["se"]) ** 2
    return res


# ---------------------------------------------------------------- pitfalls
def peeking_sim(n_sims: int = 3000, days: int = 28, daily_n: int = 1000, p: float = 0.25,
                alpha: float = 0.05, seed: int = 7) -> pd.DataFrame:
    """A/A tests: share of tests where at least one daily check gave p < alpha."""
    rng = np.random.default_rng(seed)
    a = rng.binomial(daily_n, p, (n_sims, days)).cumsum(1)
    b = rng.binomial(daily_n, p, (n_sims, days)).cumsum(1)
    n = daily_n * np.arange(1, days + 1)
    pa, pb = a / n, b / n
    pp = (a + b) / (2 * n)
    z = (pa - pb) / np.sqrt(pp * (1 - pp) * 2 / n)
    sig = np.abs(z) > stats.norm.ppf(1 - alpha / 2)
    ever = np.maximum.accumulate(sig, axis=1).mean(0)
    fixed = sig.mean(0)
    return pd.DataFrame({"day": np.arange(1, days + 1), "peeking": ever, "fixed": fixed})


def novelty_effects(panel: pd.DataFrame) -> pd.DataFrame:
    d = panel.copy()
    d["effect"] = d["test"] - d["control"]
    se = np.sqrt(d["test"] * (1 - d["test"]) / d["n"] + d["control"] * (1 - d["control"]) / d["n"])
    d["lo"], d["hi"] = d["effect"] - Z975 * se, d["effect"] + Z975 * se
    return d


def multiple_tests(df: pd.DataFrame) -> pd.DataFrame:
    """p-values for all metrics x slices (all + 4 segments) with Bonferroni and BH corrections."""
    rows = []
    slices = [("All", df)] + [(f"{s} · {p}", g) for (s, p), g in df.groupby(["segment", "platform"])]
    for sname, g in slices:
        t = g["group"] == "Test"
        for col, meta in dg.METRICS.items():
            d, se, _, _ = diff_ci(g.loc[t, col].to_numpy(float), g.loc[~t, col].to_numpy(float))
            rows.append(dict(slice=sname, metric=meta["name"], p=2 * stats.norm.sf(abs(d / se)),
                             true_null=col in dg.NULL_METRICS))
    out = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    m = len(out)
    out["rank"] = np.arange(1, m + 1)
    out["bonf_thr"] = 0.05 / m
    out["bh_thr"] = 0.05 * out["rank"] / m
    passed = out["p"] <= out["bh_thr"]
    k = passed[passed].index.max() if passed.any() else -1
    out["sig_raw"] = out["p"] < 0.05
    out["sig_bonf"] = out["p"] < 0.05 / m
    out["sig_bh"] = out.index <= k
    return out


# ---------------------------------------------------------------- heterogeneity
def cate_segments(df: pd.DataFrame, y: str = "retention_d7") -> pd.DataFrame:
    rows = []
    groups = [("Segment × platform", ["segment", "platform"]), ("Region", ["region"])]
    for gname, cols in groups:
        for key, g in df.groupby(cols):
            key = key if isinstance(key, tuple) else (key,)
            t = g["group"] == "Test"
            d, se, lo, hi = diff_ci(g.loc[t, y].to_numpy(float), g.loc[~t, y].to_numpy(float))
            rows.append(dict(group=gname, label=" · ".join(map(str, key)), est=d, lo=lo, hi=hi,
                             n=len(g), true=g["_true_tau"].mean()))
    return pd.DataFrame(rows)


def uplift_curve(df: pd.DataFrame, y: str = "retention_d7", seed: int = 0, bins: int = 20) -> tuple[pd.DataFrame, float]:
    """S-learner (logistic regression with T x X interactions) fitted on half the data;
    cumulative uplift by prediction quantile on the other half."""
    rng = np.random.default_rng(seed)
    X = pd.get_dummies(df[["segment", "platform", "region"]], drop_first=True, dtype=float)
    X["pre_engagement"] = df["pre_engagement"]
    X["seg_plat"] = X["segment_Returning"] * X["platform_iOS"]
    t = (df["group"] == "Test").to_numpy()
    yv = df[y].to_numpy()

    def design(Xb, tv):
        return np.c_[Xb, tv, Xb * tv[:, None]]

    train = rng.random(len(df)) < 0.5
    Xa = X.to_numpy()
    m = LogisticRegression(max_iter=3000).fit(design(Xa[train], t[train].astype(float)), yv[train])
    te = ~train
    Xt = Xa[te]
    score = (m.predict_proba(design(Xt, np.ones(len(Xt))))[:, 1]
             - m.predict_proba(design(Xt, np.zeros(len(Xt))))[:, 1])
    order = np.argsort(-score, kind="stable")
    tt, yy = t[te][order], yv[te][order]
    n = len(order)
    rows = [(0.0, 0.0)]
    for k in range(1, bins + 1):
        c = int(n * k / bins)
        a, b = tt[:c], yy[:c]
        rows.append((k / bins, (b[a].mean() - b[~a].mean()) * c))
    curve = pd.DataFrame(rows, columns=["frac", "uplift"])
    total = curve["uplift"].iloc[-1]
    curve["random"] = curve["frac"] * total
    auuc = np.trapezoid(curve["uplift"] - curve["random"], curve["frac"]) / max(total, 1e-9)
    return curve, auuc


# ---------------------------------------------------------------- causal inference without an experiment
def did(panel: pd.DataFrame) -> dict:
    m = smf.ols("retention ~ post_treat + C(region) + C(week)", panel).fit(
        cov_type="cluster", cov_kwds={"groups": panel["region_id"]})
    est, se = m.params["post_treat"], m.bse["post_treat"]
    post = panel[panel["week"] >= dg.LAUNCH_WEEK]
    naive = post[post["treated"]]["retention"].mean() - post[~post["treated"]]["retention"].mean()
    return dict(est=est, se=se, lo=est - Z975 * se, hi=est + Z975 * se, naive_post=naive)


def did_trends(panel: pd.DataFrame) -> pd.DataFrame:
    g = panel.groupby(["week", "treated"])["retention"].mean().unstack()
    g.columns = ["control", "treated"]
    pre = g.loc[g.index < dg.LAUNCH_WEEK]
    g["counterfactual"] = g["control"] + (pre["treated"] - pre["control"]).mean()
    return g.reset_index()


def _sc_weights(Y0_pre: np.ndarray, y1_pre: np.ndarray) -> np.ndarray:
    k = Y0_pre.shape[1]
    res = optimize.minimize(
        lambda w: 1e4 * np.sum((y1_pre - Y0_pre @ w) ** 2), np.full(k, 1 / k), method="SLSQP",
        bounds=[(0, 1)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return res.x


def synthetic_control(panel: pd.DataFrame) -> dict:
    wide = panel.pivot(index="week", columns="region_id", values="retention")
    donors = [r for r in wide.columns if r >= dg.TREATED_REGIONS]
    pre = wide.index < dg.LAUNCH_WEEK

    # Demeaned SC: the launch region sits above every donor in level,
    # so we fit the shape of the series and take the level gap from the pre-launch period.
    def fit(target, pool):
        Y0 = wide[pool] - wide.loc[pre, pool].mean()
        y1 = wide[target] - wide.loc[pre, target].mean()
        w = _sc_weights(Y0.loc[pre].to_numpy(), y1.loc[pre].to_numpy())
        synth = Y0.to_numpy() @ w + wide.loc[pre, target].mean()
        gap = wide[target].to_numpy() - synth
        return w, synth, gap

    w, synth, gap = fit(dg.SC_TARGET, donors)
    est = gap[~pre].mean()
    # In-space placebo: each donor treated as "falsely treated"
    placebo = []
    for d in donors:
        _, _, g = fit(d, [x for x in donors if x != d])
        placebo.append(g[~pre].mean())
    placebo = np.array(placebo)
    se = placebo.std(ddof=1)
    p_rank = (np.sum(np.abs(placebo) >= abs(est)) + 1) / (len(placebo) + 1)
    weights = pd.Series(w, index=[f"Region {chr(65 + d)}" for d in donors]).sort_values(ascending=False)
    series = pd.DataFrame({"week": wide.index, "actual": wide[dg.SC_TARGET].to_numpy(), "synthetic": synth})
    return dict(est=est, se=se, lo=est - Z975 * se, hi=est + Z975 * se, p=p_rank,
                weights=weights, series=series, placebo=placebo)


def psm(obs: pd.DataFrame) -> dict:
    X = pd.get_dummies(obs[["segment", "platform", "region", "age", "pre_engagement"]], drop_first=True, dtype=float)
    t = obs["treated"].to_numpy().astype(bool)
    y = obs["retention_d7"].to_numpy(float)
    lr = LogisticRegression(max_iter=2000).fit(X, t)
    ps = lr.predict_proba(X)[:, 1]
    lps = np.log(ps / (1 - ps))
    caliper = 0.2 * lps.std()
    nn = NearestNeighbors(n_neighbors=1).fit(lps[~t].reshape(-1, 1))
    dist, idx = nn.kneighbors(lps[t].reshape(-1, 1))
    ok = dist[:, 0] <= caliper
    ctrl_idx = np.flatnonzero(~t)[idx[ok, 0]]
    tr_idx = np.flatnonzero(t)[ok]
    diffs = y[tr_idx] - y[ctrl_idx]
    est = diffs.mean()
    se = diffs.std(ddof=1) / np.sqrt(len(diffs))
    naive = y[t].mean() - y[~t].mean()
    nse = np.sqrt(y[t].var() / t.sum() + y[~t].var() / (~t).sum())
    # Balance before and after: control weight = number of times it was matched
    w = np.zeros(len(obs))
    np.add.at(w, ctrl_idx, 1)
    before = smd(obs, "treated", 1)
    matched = obs.iloc[np.r_[tr_idx, np.unique(ctrl_idx)]]
    w_m = np.r_[np.ones(len(tr_idx)), w[np.unique(ctrl_idx)]]
    after = smd(matched, "treated", 1, weights=w_m)
    ps_df = pd.concat([
        pd.DataFrame({"ps": ps[t], "group": "Took onboarding", "stage": "Before matching"}),
        pd.DataFrame({"ps": ps[~t], "group": "Did not take", "stage": "Before matching"}),
        pd.DataFrame({"ps": ps[tr_idx], "group": "Took onboarding", "stage": "After matching"}),
        pd.DataFrame({"ps": ps[ctrl_idx], "group": "Did not take", "stage": "After matching"}),
    ])
    return dict(est=est, se=se, lo=est - Z975 * se, hi=est + Z975 * se,
                naive=dict(est=naive, lo=naive - Z975 * nse, hi=naive + Z975 * nse),
                matched_share=ok.mean(), smd_before=before, smd_after=after, ps=ps_df)
