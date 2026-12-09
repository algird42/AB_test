"""Synthetic data for the "New onboarding: did it improve retention?" dashboard.

All true effects are defined here as constants, so every method on the dashboard
can be checked against the ground truth. The generator is deterministic for a fixed seed.

Worlds:
  1. experiment()      - randomized A/B test (60,000 users, 14 days of enrollment).
  2. novelty_panel()   - daily activity by days since exposure (novelty effect).
  3. region_panel()    - weekly retention in 20 regions; onboarding rolled out in 6 of them
                         without randomization (for diff-in-diff and synthetic control).
  4. observational()   - users choose to "take the tutorial" themselves (for PSM);
                         the choice depends on engagement -> confounding.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import norm

# ---------------------------------------------------------------- true parameters
# Effect of onboarding on Retention D7 (as a share) by segment, as set in the generator:
# it is added to each user's retention probability before clipping to [0.001, 0.999].
TAU = {
    ("New", "Android"): 0.040,
    ("New", "iOS"): 0.025,
    ("Returning", "Android"): 0.006,
    ("Returning", "iOS"): 0.002,
}
P_NEW = 0.45       # share of new users
P_ANDROID = 0.55   # share of Android

N_USERS = 60_000
N_DAYS = 14
REGIONS = ["North", "South", "Center", "West"]
BETA_Z = 1.3  # how strongly engagement drives retention (probit scale)
P_CLIP = (0.001, 0.999)  # retention probabilities are clipped to this range


def _weight(seg: str, plat: str) -> float:
    return (P_NEW if seg == "New" else 1 - P_NEW) * (P_ANDROID if plat == "Android" else 1 - P_ANDROID)


def _d7_index(new, android):
    """Probit index of Retention D7 without the latent engagement z:
    baseline ~20% for new and ~30% for returning users."""
    s = np.sqrt(1 + BETA_Z**2)
    return np.where(new, norm.ppf(0.20), norm.ppf(0.30)) * s - 0.05 * android


def expected_effect(new: bool, android: bool, tau: float) -> float:
    """Expected difference in Retention D7 (test minus control) for a segment, exactly as the
    generator produces it: E_z[clip(p0(z) + tau) - clip(p0(z))], z ~ N(0, 1).
    Clipping removes a little of the effect for the most engaged users (p0 close to 1),
    so the result is slightly smaller than tau."""
    a = float(_d7_index(new, android))

    def integrand(z: float) -> float:
        p0 = norm.cdf(a + BETA_Z * z)
        return (np.clip(p0 + tau, *P_CLIP) - np.clip(p0, *P_CLIP)) * norm.pdf(z)

    return quad(integrand, -10, 10, points=[-3, 0, 3], limit=200, epsabs=1e-13)[0]


# Ground truth that every method is checked against: what the generator actually delivers.
TRUE_TAU = {(seg, plat): expected_effect(seg == "New", plat == "Android", tau) for (seg, plat), tau in TAU.items()}
TRUE_ATE = sum(_weight(seg, plat) * t for (seg, plat), t in TRUE_TAU.items())
# The weighted sum of the effects as set (before clipping), for reference: 1.72725 pp vs. TRUE_ATE ~1.71655 pp.
NOMINAL_ATE = sum(_weight(seg, plat) * tau for (seg, plat), tau in TAU.items())


def _segment_tau(new: np.ndarray, android: np.ndarray, table: dict = TAU) -> np.ndarray:
    return np.where(
        new,
        np.where(android, table[("New", "Android")], table[("New", "iOS")]),
        np.where(android, table[("Returning", "Android")], table[("Returning", "iOS")]),
    )


def _users(rng: np.random.Generator, n: int) -> pd.DataFrame:
    new = rng.random(n) < P_NEW
    android = rng.random(n) < P_ANDROID
    z = rng.normal(size=n)  # latent engagement (unobserved)
    pre = np.clip(0.35 + 0.18 * z + rng.normal(0, 0.04, n), 0, 1)
    age = np.clip(rng.normal(31, 8, n) - 3 * new, 16, 70).round()
    region = rng.choice(REGIONS, n, p=[0.2, 0.3, 0.35, 0.15])
    return pd.DataFrame(
        {
            "segment": np.where(new, "New", "Returning"),
            "platform": np.where(android, "Android", "iOS"),
            "region": region,
            "age": age,
            "pre_engagement": pre.round(4),
            "_z": z,
        }
    )


def _outcomes(rng: np.random.Generator, df: pd.DataFrame, tau_d7: np.ndarray, treat: np.ndarray) -> pd.DataFrame:
    n = len(df)
    new = (df["segment"] == "New").to_numpy()
    android = (df["platform"] == "Android").to_numpy()
    z = df["_z"].to_numpy()
    s = np.sqrt(1 + BETA_Z**2)

    # Retention D7 (primary): baseline ~20% for new and ~30% for returning users
    p0 = norm.cdf(_d7_index(new, android) + BETA_Z * z)
    p = np.clip(p0 + tau_d7 * treat, *P_CLIP)
    ret_d7 = rng.random(n) < p

    # Retention D1 (secondary): effect is 1.5x larger
    alpha1 = np.where(new, norm.ppf(0.42), norm.ppf(0.55)) * s
    p1 = np.clip(norm.cdf(alpha1 + BETA_Z * z) + 1.5 * tau_d7 * treat, 0.001, 0.999)
    ret_d1 = rng.random(n) < p1

    # Sessions in 7 days (secondary): +4% for new users
    lam = np.exp(0.9 + 0.5 * z) * (1 + treat * np.where(new, 0.04, 0.005))
    sessions = rng.poisson(lam)

    # Subscription conversion (secondary): +0.2 pp, the test is underpowered for it
    conv = rng.random(n) < np.clip(0.03 + 0.01 * z + 0.002 * treat, 0, 1)

    # Guardrails: crashes - no effect, uninstalls - slightly fewer, tickets - no effect
    crash = rng.random(n) < 0.020
    uninstall = rng.random(n) < np.clip(0.10 - 0.02 * z - 0.004 * treat, 0, 1)
    tickets = rng.random(n) < 0.015

    return pd.DataFrame(
        {
            "retention_d7": ret_d7.astype(int),
            "retention_d1": ret_d1.astype(int),
            "sessions_d7": sessions,
            "conversion": conv.astype(int),
            "crash": crash.astype(int),
            "uninstall_d7": uninstall.astype(int),
            "support_ticket": tickets.astype(int),
        }
    )


# Metric metadata: display name, kind, and which direction is "good"
METRICS = {
    "retention_d7": dict(name="Retention D7", kind="Primary", good="up"),
    "retention_d1": dict(name="Retention D1", kind="Secondary", good="up"),
    "sessions_d7": dict(name="Sessions in 7 days", kind="Secondary", good="up"),
    "conversion": dict(name="Subscription conversion", kind="Secondary", good="up"),
    "crash": dict(name="Crash rate", kind="Guardrail", good="down"),
    "uninstall_d7": dict(name="Uninstalls in 7 days", kind="Guardrail", good="down"),
    "support_ticket": dict(name="Support tickets", kind="Guardrail", good="down"),
}
# Metrics whose true effect is zero in every segment
NULL_METRICS = {"crash", "support_ticket"}


def experiment(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = _users(rng, N_USERS)
    treat = (rng.random(N_USERS) < 0.5).astype(int)
    df["group"] = np.where(treat == 1, "Test", "Control")
    df["day"] = rng.integers(1, N_DAYS + 1, N_USERS)
    new, android = (df["segment"] == "New").to_numpy(), (df["platform"] == "Android").to_numpy()
    df["_true_tau"] = _segment_tau(new, android, TRUE_TAU)  # expected effect after clipping
    df = pd.concat([df, _outcomes(rng, df, _segment_tau(new, android), treat)], axis=1)
    return df


def novelty_panel(seed: int = 42, days: int = 28, n_per_group: int = 30_000) -> pd.DataFrame:
    """Share of active users on day t after seeing the onboarding."""
    rng = np.random.default_rng(seed + 1)
    t = np.arange(1, days + 1)
    base = 0.22 + 0.25 * np.exp(-(t - 1) / 6)
    long_run = 0.010
    novelty = 0.045 * np.exp(-(t - 1) / 3)
    true_eff = long_run + novelty
    c = rng.binomial(n_per_group, base)
    tr = rng.binomial(n_per_group, base + true_eff)
    return pd.DataFrame(
        {"day": t, "control": c / n_per_group, "test": tr / n_per_group, "n": n_per_group,
         "true_effect": true_eff, "long_run": long_run}
    )


# ---------------------------------------------------------------- observational worlds
N_REGIONS = 20
N_WEEKS = 16
LAUNCH_WEEK = 9          # first week after launch (weeks 9..16 are "post")
TREATED_REGIONS = 6      # regions 0..5 received onboarding
SC_TARGET = 0            # region used for synthetic control


def region_panel(seed: int = 42) -> pd.DataFrame:
    """Weekly Retention D7 of new cohorts by region. Factor model:
    y_rt = mu_r + lambda_r * f_t + tau * D_rt + noise.
    Launch regions were not chosen at random: their baseline retention is higher."""
    rng = np.random.default_rng(seed + 2)
    weeks = np.arange(1, N_WEEKS + 1)
    f = 0.02 * np.sin(weeks / 2.5) + 0.0015 * weeks  # seasonality + trend
    names = [f"Region {chr(65 + i)}" for i in range(N_REGIONS)]
    rows = []
    for r in range(N_REGIONS):
        treated = r < TREATED_REGIONS
        mu = 0.25 + (0.03 if treated else 0.0) + rng.normal(0, 0.012)
        lam = rng.uniform(0.7, 1.3)
        n = int(rng.integers(8_000, 20_000))
        for w, fw in zip(weeks, f):
            d = treated and w >= LAUNCH_WEEK
            p = mu + lam * fw + (TRUE_ATE if d else 0.0)
            y = rng.binomial(n, p) / n
            rows.append((names[r], r, treated, w, int(d), y, n))
    return pd.DataFrame(rows, columns=["region", "region_id", "treated", "week", "post_treat", "retention", "n"])


def observational(seed: int = 42, n: int = 30_000) -> pd.DataFrame:
    """Onboarding is optional: engaged and new users click "Take the tutorial" more often.
    The same effect TRUE_ATE is added to everyone's retention probability; after clipping,
    the expected effect among those who took the tutorial (the ATT that PSM estimates) is
    about 0.015 pp lower than TRUE_ATE, because engaged users self-select and hit the cap more often."""
    rng = np.random.default_rng(seed + 3)
    df = _users(rng, n)
    z = df["_z"].to_numpy()
    new = (df["segment"] == "New").to_numpy()
    logit = -0.6 + 0.6 * z + 0.6 * new - 0.01 * (df["age"].to_numpy() - 30)
    treat = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df["treated"] = treat
    out = _outcomes(rng, df, np.full(n, TRUE_ATE), treat)
    df["retention_d7"] = out["retention_d7"]
    return df


if __name__ == "__main__":
    e = experiment()
    print(f"TRUE_ATE = {TRUE_ATE*100:.5f} pp (nominal {NOMINAL_ATE*100:.5f} pp)")
    print(e.groupby("group")["retention_d7"].agg(["mean", "size"]))
    o = observational()
    print("obs naive:", o.groupby("treated")["retention_d7"].mean().diff().iloc[-1])
