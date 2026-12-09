"""The ground truth on the dashboard must equal what the generator actually produces."""
import numpy as np
import pytest
from scipy.stats import norm

import data_gen as dg


def _clipped_effect(df, tau: np.ndarray) -> np.ndarray:
    """Per-user expected effect: the same formula the generator uses in _outcomes()."""
    new = (df["segment"] == "New").to_numpy()
    android = (df["platform"] == "Android").to_numpy()
    p0 = norm.cdf(dg._d7_index(new, android) + dg.BETA_Z * df["_z"].to_numpy())
    return np.clip(p0 + tau, *dg.P_CLIP) - np.clip(p0, *dg.P_CLIP)


def test_true_ate_values():
    # Weighted sum of the effects as set vs. the expected difference after clipping
    assert dg.NOMINAL_ATE == pytest.approx(0.0172725, abs=1e-12)
    assert dg.TRUE_ATE == pytest.approx(0.0171655, abs=5e-8)
    assert dg.TRUE_ATE < dg.NOMINAL_ATE
    for key, tau in dg.TAU.items():
        assert 0 < dg.TRUE_TAU[key] <= tau


def test_true_ate_matches_generator_monte_carlo():
    # 2M simulated users of the A/B population; Monte Carlo SE of the mean is ~1e-5 pp-share units
    users = dg._users(np.random.default_rng(123), 2_000_000)
    new = (users["segment"] == "New").to_numpy()
    android = (users["platform"] == "Android").to_numpy()
    eff = _clipped_effect(users, dg._segment_tau(new, android))
    assert eff.mean() == pytest.approx(dg.TRUE_ATE, abs=3e-5)
    # ...and the nominal value is measurably off
    assert abs(eff.mean() - dg.NOMINAL_ATE) > 8e-5
    for (seg, plat), t in dg.TRUE_TAU.items():
        m = (users["segment"] == seg).to_numpy() & (users["platform"] == plat).to_numpy()
        assert eff[m].mean() == pytest.approx(t, abs=6e-5)


def test_experiment_true_tau_column_uses_expected_effects():
    e = dg.experiment(42)
    assert np.isin(e["_true_tau"].to_numpy(), list(dg.TRUE_TAU.values())).all()
    # Population average of the per-segment truth is TRUE_ATE up to sampling of segment shares
    assert e["_true_tau"].mean() == pytest.approx(dg.TRUE_ATE, abs=5e-4)


@pytest.mark.parametrize("seed", [7, 42])
def test_observational_world_truth_close_to_true_ate(seed):
    # PSM estimates the ATT. Engaged users self-select into the tutorial and clipping trims a bit more
    # of their effect, so the true ATT sits ~0.015 pp below TRUE_ATE: invisible next to a ~2 pp PSM CI.
    o = dg.observational(seed)
    eff = _clipped_effect(o, dg.TRUE_ATE)
    att = eff[o["treated"].to_numpy() == 1].mean()
    assert att == pytest.approx(dg.TRUE_ATE, abs=3e-4)
