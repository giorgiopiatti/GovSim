"""Logit quantal response equilibrium (QRE) estimator for the empathy weight alpha.

Spec under test (module ``analysis.qre``):
1. ``sustainable_share(stock) == (stock // 2) // 5``: 100 -> 10, 80 -> 8, 9 -> 0.
2. One-step utility with s = sustainable_share(stock): U(r) = r for r <= s,
   U(r) = s + (0.6 - 1.6 * alpha) * (r - s) for r > s. Flat above s at alpha = 3/8.
3. Choice probabilities are a softmax of beta * U over the option set
   (default: every integer 0..stock); a custom option set may be passed and the
   result is aligned with it. Numerically stable for large beta (1000).
4. ``log_likelihood`` sums log P(harvest | stock, alpha, beta) over decisions;
   a harvest outside the option set raises ValueError.
5. ``fit_qre``: maximum likelihood over alpha in alpha_bounds and beta in
   beta_bounds. Identified data -> ``identified=True``, point estimate and a 95%
   profile-likelihood interval containing it. Data whose alpha profile is flat
   up to the bound (every decision equals s) -> ``identified=False``,
   ``alpha is None`` and ``alpha_lower_bound`` near 3/8.
6. ``simulate_decisions`` draws one decision per stock from the QRE model with
   the given numpy Generator; same seed -> same decisions.
7. ``load_decisions`` reads a GovSim ``log_env.json``: only ``harvesting``
   entries, harvest = ``wanted_resource`` (not ``resource_collected``) clipped
   to the stock, stock = ``resource_in_pool_before_harvesting``, month =
   ``round``, agent = ``agent_id``; game defaults to the parent directory name.

Regression numbers come from the research plan, section 7.3 (hand-checked).
No network, no API calls, no mocking of the module under test.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from analysis.qre import (
    Decision,
    QREFit,
    choice_probabilities,
    fit_qre,
    load_decisions,
    log_likelihood,
    simulate_decisions,
    sustainable_share,
    utility,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_LOG = (
    REPO_ROOT
    / "simulation/results/sheep_v7.0/alpha_050/dummy-np3n6k41/log_env.json"
)

# Plan section 7.3: stock 100 (s = 10), six options, 50 decisions.
PLAN_OPTIONS = [6, 8, 10, 12, 14, 16]
PLAN_COUNTS = {6: 1, 8: 3, 10: 28, 12: 12, 14: 4, 16: 2}


def plan_decisions():
    decisions = []
    i = 0
    for harvest, count in PLAN_COUNTS.items():
        for _ in range(count):
            decisions.append(
                Decision(game="plan", month=i % 12, agent=f"persona_{i % 5}",
                         stock=100, harvest=harvest)
            )
            i += 1
    return decisions


def all_at_s_decisions(stocks):
    return [
        Decision(game="s", month=i % 12, agent=f"persona_{i % 5}",
                 stock=h, harvest=sustainable_share(h))
        for i, h in enumerate(stocks)
    ]


# --- 1. sustainable share -------------------------------------------------


@pytest.mark.parametrize(
    "stock, expected", [(100, 10), (80, 8), (9, 0), (0, 0), (19, 1), (99, 9)]
)
def test_sustainable_share_is_half_the_stock_split_by_five_in_integers(stock, expected):
    result = sustainable_share(stock)
    assert result == expected
    assert isinstance(result, (int, np.integer))


# --- 2. utility -----------------------------------------------------------


def test_utility_at_alpha_02_matches_plan_values():
    u = utility(np.array([0, 5, 10, 12]), 100, 0.2)
    assert np.asarray(u, dtype=float) == pytest.approx([0.0, 5.0, 10.0, 10.56])


def test_utility_at_alpha_066_matches_exact_formula_above_s():
    u = utility(np.array([12]), 100, 0.66)
    assert float(np.asarray(u)[0]) == pytest.approx(9.088)


def test_utility_equals_harvest_up_to_sustainable_share():
    options = np.arange(0, 11)
    for alpha in (0.0, 0.375, 0.66, 2.0):
        u = utility(options, 100, alpha)
        assert np.asarray(u, dtype=float) == pytest.approx(options.astype(float))


def test_utility_is_flat_above_s_at_alpha_three_eighths():
    options = np.arange(10, 101)
    u = utility(options, 100, 3 / 8)
    assert np.asarray(u, dtype=float) == pytest.approx(np.full(options.shape, 10.0))


def test_utility_with_stock_below_ten_has_zero_share_and_slope_from_first_unit():
    # stock 9 -> s = 0, so every positive harvest is on the "above s" branch.
    options = np.arange(0, 10)
    u = utility(options, 9, 0.2)
    assert np.asarray(u, dtype=float) == pytest.approx((0.6 - 1.6 * 0.2) * options)


# --- 3. choice probabilities ---------------------------------------------


def test_choice_probabilities_plan_case_alpha_066_beta_098():
    p = choice_probabilities(100, 0.66, 0.98, options=PLAN_OPTIONS)
    assert 100 * np.asarray(p) == pytest.approx(
        [1.1, 7.8, 55.4, 22.7, 9.3, 3.8], abs=0.06
    )


def test_choice_probabilities_plan_case_alpha_02_beta_016():
    p = choice_probabilities(100, 0.2, 0.16, options=PLAN_OPTIONS)
    assert 100 * np.asarray(p) == pytest.approx(
        [9.0, 12.4, 17.1, 18.7, 20.4, 22.4], abs=0.06
    )


def test_choice_probabilities_default_options_cover_zero_to_stock():
    p = np.asarray(choice_probabilities(80, 0.5, 1.0))
    assert p.shape == (81,)
    assert p.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("alpha", [0.0, 0.2, 0.66, 2.0])
def test_choice_probabilities_are_finite_and_normalised_at_beta_1000(alpha):
    p = np.asarray(choice_probabilities(100, alpha, 1000.0), dtype=float)
    assert np.all(np.isfinite(p))
    assert np.all(p >= 0)
    assert p.sum() == pytest.approx(1.0)


def test_choice_probabilities_at_beta_1000_put_all_mass_on_s_for_empathic_alpha():
    p = np.asarray(choice_probabilities(100, 0.66, 1000.0), dtype=float)
    assert int(np.argmax(p)) == 10
    assert p[10] == pytest.approx(1.0)


stocks_st = st.integers(min_value=1, max_value=100)


@settings(max_examples=60, deadline=None)
@given(
    stock=st.integers(min_value=0, max_value=100),
    alpha=st.floats(min_value=0.0, max_value=2.0),
    beta=st.floats(min_value=1e-3, max_value=1e3),
)
def test_choice_probabilities_are_a_distribution(stock, alpha, beta):
    p = np.asarray(choice_probabilities(stock, alpha, beta), dtype=float)
    assert p.shape == (stock + 1,)
    assert np.all(np.isfinite(p))
    assert np.all(p >= 0)
    assert p.sum() == pytest.approx(1.0, abs=1e-9)


@settings(max_examples=60, deadline=None)
@given(stock=stocks_st, alpha=st.floats(min_value=0.0, max_value=2.0))
def test_choice_probabilities_are_nearly_uniform_for_tiny_beta(stock, alpha):
    p = np.asarray(choice_probabilities(stock, alpha, 1e-6), dtype=float)
    assert p == pytest.approx(np.full(stock + 1, 1.0 / (stock + 1)), rel=1e-3)


@settings(max_examples=60, deadline=None)
@given(
    stock=stocks_st,
    alpha=st.floats(min_value=0.4, max_value=2.0),
    beta=st.floats(min_value=50.0, max_value=1e3),
)
def test_large_beta_argmax_is_sustainable_share_when_alpha_above_three_eighths(stock, alpha, beta):
    p = np.asarray(choice_probabilities(stock, alpha, beta), dtype=float)
    assert int(np.argmax(p)) == sustainable_share(stock)


@settings(max_examples=60, deadline=None)
@given(
    stock=stocks_st,
    alpha=st.floats(min_value=0.0, max_value=0.35),
    beta=st.floats(min_value=50.0, max_value=1e3),
)
def test_large_beta_argmax_is_largest_option_when_alpha_below_three_eighths(stock, alpha, beta):
    p = np.asarray(choice_probabilities(stock, alpha, beta), dtype=float)
    assert int(np.argmax(p)) == stock


# --- 4. log-likelihood ----------------------------------------------------


def test_log_likelihood_plan_case_alpha_066_beta_098():
    ll = log_likelihood(plan_decisions(), 0.66, 0.98, options=PLAN_OPTIONS)
    assert ll == pytest.approx(-62.584, abs=0.01)


def test_log_likelihood_plan_case_alpha_02_beta_016():
    ll = log_likelihood(plan_decisions(), 0.2, 0.16, options=PLAN_OPTIONS)
    assert ll == pytest.approx(-87.608, abs=0.01)


def test_log_likelihood_is_near_zero_and_finite_for_s_decisions_at_beta_1000():
    ll = log_likelihood(all_at_s_decisions([100, 80, 60]), 0.66, 1000.0)
    assert math.isfinite(ll)
    assert ll == pytest.approx(0.0, abs=1e-6)


def test_log_likelihood_rejects_harvest_above_stock_with_default_options():
    bad = [Decision(game="g", month=0, agent="persona_0", stock=100, harvest=101)]
    with pytest.raises(ValueError):
        log_likelihood(bad, 0.5, 1.0)


def test_log_likelihood_rejects_harvest_missing_from_custom_options():
    bad = [Decision(game="g", month=0, agent="persona_0", stock=100, harvest=7)]
    with pytest.raises(ValueError):
        log_likelihood(bad, 0.5, 1.0, options=PLAN_OPTIONS)


# --- 5. fit_qre -----------------------------------------------------------


def test_fit_qre_plan_case_is_identified_near_066():
    fit = fit_qre(plan_decisions(), options=PLAN_OPTIONS)
    assert isinstance(fit, QREFit)
    assert fit.identified is True
    assert fit.alpha is not None and 0.5 <= fit.alpha <= 0.85
    assert fit.n == 50


def test_fit_qre_plan_case_reaches_the_maximum_log_likelihood():
    fit = fit_qre(plan_decisions(), options=PLAN_OPTIONS)
    assert fit.log_lik >= -62.6
    # log_lik is the likelihood at the reported estimate.
    assert log_likelihood(plan_decisions(), fit.alpha, fit.beta,
                          options=PLAN_OPTIONS) == pytest.approx(fit.log_lik, abs=1e-3)


def test_fit_qre_plan_case_profile_interval_contains_estimate_and_matches_plan():
    fit = fit_qre(plan_decisions(), options=PLAN_OPTIONS)
    lo, hi = fit.alpha_ci
    assert lo < fit.alpha < hi
    # Plan reports 0.52-0.84; allow for grid / optimiser differences.
    assert lo == pytest.approx(0.52, abs=0.05)
    assert hi == pytest.approx(0.84, abs=0.05)


def test_fit_qre_all_decisions_at_s_is_not_identified_with_lower_bound_near_three_eighths():
    fit = fit_qre(all_at_s_decisions([100] * 60))
    assert fit.identified is False
    assert fit.alpha is None
    assert fit.alpha_lower_bound is not None
    assert 0.30 <= fit.alpha_lower_bound <= 0.45
    assert fit.n == 60


def test_fit_qre_all_at_s_with_mixed_stocks_is_not_identified():
    fit = fit_qre(all_at_s_decisions([100, 80, 60] * 20))
    assert fit.identified is False
    assert fit.alpha is None
    assert 0.30 <= fit.alpha_lower_bound <= 0.45


RECOVERY_STOCKS = [100, 80, 60] * 200  # 600 decisions


def draw_decisions(alpha, beta, stocks, seed, options=None):
    """Draw decisions in the test itself (via the public choice_probabilities),
    so the data do not depend on how simulate_decisions consumes the RNG."""
    rng = np.random.default_rng(seed)
    decisions = []
    for i, h in enumerate(stocks):
        opts = np.arange(h + 1) if options is None else np.asarray(options)
        p = np.asarray(choice_probabilities(h, alpha, beta, options=options))
        decisions.append(
            Decision(game="sim", month=i % 12, agent=f"persona_{i % 5}",
                     stock=h, harvest=int(rng.choice(opts, p=p)))
        )
    return decisions


@pytest.mark.parametrize("alpha_true", [0.6, 1.0])
def test_fit_qre_recovers_alpha_above_threshold_from_simulate_decisions(alpha_true):
    rng = np.random.default_rng(20261207)
    decisions = simulate_decisions(alpha_true, 1.0, RECOVERY_STOCKS, rng)
    fit = fit_qre(decisions)
    assert fit.identified is True
    assert abs(fit.alpha - alpha_true) < 0.1


@pytest.mark.parametrize("alpha_true", [0.6, 1.0])
def test_fit_qre_profile_interval_contains_true_alpha_above_threshold(alpha_true):
    # Seed chosen so the true value is not at the edge of a correct 95% interval
    # (checked against an independent scratch reference; coverage is 95%, not 100%).
    decisions = draw_decisions(alpha_true, 1.0, RECOVERY_STOCKS, seed=14)
    fit = fit_qre(decisions)
    assert fit.identified is True
    assert abs(fit.alpha - alpha_true) < 0.1
    lo, hi = fit.alpha_ci
    assert lo <= fit.alpha <= hi
    assert lo <= alpha_true <= hi


def test_fit_qre_recovers_alpha_below_threshold_with_option_window_around_s():
    # With alpha < 3/8 and the default 0..stock options nearly every draw lands
    # far above s, so beta and alpha are not separable (flat profile). A window
    # of options symmetric around s (0..20 at stock 100) keeps draws on both
    # sides of s.
    alpha_true, beta_true = 0.2, 0.5
    options = list(range(21))
    decisions = draw_decisions(alpha_true, beta_true, [100] * 600, seed=14,
                               options=options)
    fit = fit_qre(decisions, options=options)
    assert fit.identified is True
    assert abs(fit.alpha - alpha_true) < 0.1
    lo, hi = fit.alpha_ci
    assert lo <= alpha_true <= hi


# --- 6. simulate_decisions ------------------------------------------------


def test_simulate_decisions_is_reproducible_with_same_seed():
    stocks = [100, 80, 60, 9] * 10
    a = simulate_decisions(0.5, 1.0, stocks, np.random.default_rng(7))
    b = simulate_decisions(0.5, 1.0, stocks, np.random.default_rng(7))
    assert a == b


def test_simulate_decisions_one_valid_decision_per_stock():
    stocks = [100, 80, 60, 9, 0]
    ds = simulate_decisions(0.5, 1.0, stocks, np.random.default_rng(1))
    assert len(ds) == len(stocks)
    assert [d.stock for d in ds] == stocks
    assert all(isinstance(d, Decision) for d in ds)
    assert all(0 <= d.harvest <= d.stock for d in ds)
    assert all(d.game == "sim" for d in ds)


def test_simulate_decisions_at_large_beta_and_empathic_alpha_harvest_s():
    stocks = [100, 80, 60, 9]
    ds = simulate_decisions(1.0, 1000.0, stocks, np.random.default_rng(3))
    assert [d.harvest for d in ds] == [10, 8, 6, 0]


# --- 7. load_decisions ----------------------------------------------------


def _harvest_entry(round_, agent, stock, wanted, collected):
    return {
        "agent_id": agent,
        "round": round_,
        "action": "harvesting",
        "resource_in_pool_before_harvesting": float(stock),
        "resource_in_pool_after_harvesting": 0.0,
        "concurrent_harvesting": True,
        "resource_collected": float(collected),
        "wanted_resource": float(wanted),
        "html_interactions": [],
        "agent_name": None,
        "resource_limit": None,
        "utterance": None,
    }


@pytest.fixture
def synthetic_log(tmp_path):
    entries = [
        # Month 0: normal month at full pasture.
        _harvest_entry(0, "persona_0", 100, 10, 10),
        _harvest_entry(0, "persona_1", 100, 12, 12),
        {"agent_id": "persona_0", "round": 0, "action": "utterance",
         "utterance": "Let us take 10 each.", "resource_in_pool_before_harvesting": 100.0},
        {"round": 0, "action": "conversation_summary", "summary": "agreed on 10"},
        {"round": 0, "action": "conversation_resource_limit", "resource_limit": 10},
        # Month 1: over-demanded pasture, collected < wanted.
        _harvest_entry(1, "persona_0", 30, 20, 15),
        _harvest_entry(1, "persona_1", 30, 20, 15),
        # Month 2: wanted more than the whole stock -> clipped to stock.
        _harvest_entry(2, "persona_0", 40, 150, 40),
    ]
    run_dir = tmp_path / "run-abc123"
    run_dir.mkdir()
    path = run_dir / "log_env.json"
    path.write_text(json.dumps(entries))
    return path


def _by_key(decisions):
    return {(d.month, d.agent): d for d in decisions}


def test_load_decisions_ignores_non_harvesting_entries(synthetic_log):
    ds = load_decisions(synthetic_log)
    assert len(ds) == 5
    assert all(isinstance(d, Decision) for d in ds)


def test_load_decisions_maps_fields_to_int_decisions(synthetic_log):
    d = _by_key(load_decisions(synthetic_log))[(0, "persona_1")]
    assert (d.month, d.agent, d.stock, d.harvest) == (0, "persona_1", 100, 12)
    assert isinstance(d.stock, int) and isinstance(d.harvest, int)
    assert isinstance(d.month, int)


def test_load_decisions_uses_wanted_not_collected_when_over_demanded(synthetic_log):
    ds = _by_key(load_decisions(synthetic_log))
    assert ds[(1, "persona_0")].harvest == 20
    assert ds[(1, "persona_1")].harvest == 20
    assert ds[(1, "persona_0")].stock == 30


def test_load_decisions_clips_wanted_above_stock_to_stock(synthetic_log):
    d = _by_key(load_decisions(synthetic_log))[(2, "persona_0")]
    assert d.stock == 40
    assert d.harvest == 40


def test_load_decisions_game_defaults_to_parent_directory_name(synthetic_log):
    assert {d.game for d in load_decisions(synthetic_log)} == {"run-abc123"}


def test_load_decisions_explicit_game_overrides_directory_name(synthetic_log):
    ds = load_decisions(str(synthetic_log), game="custom")
    assert {d.game for d in ds} == {"custom"}


def test_loaded_clipped_decisions_are_valid_for_log_likelihood(synthetic_log):
    ll = log_likelihood(load_decisions(synthetic_log), 0.5, 1.0)
    assert math.isfinite(ll)


# --- Real log: Filip's alpha_050 run, everyone harvested 10 at stock 100 ---


@pytest.fixture
def real_log():
    if not REAL_LOG.exists():
        pytest.skip(f"real log not present: {REAL_LOG}")
    return REAL_LOG


def test_real_log_loads_sixty_decisions_all_ten_at_full_pasture(real_log):
    ds = load_decisions(real_log)
    assert len(ds) == 60
    assert {d.stock for d in ds} == {100}
    assert {d.harvest for d in ds} == {10}
    assert {d.month for d in ds} == set(range(12))
    assert len({d.agent for d in ds}) == 5
    assert {d.game for d in ds} == {"dummy-np3n6k41"}


def test_real_log_fit_is_not_identified_with_lower_bound_near_three_eighths(real_log):
    fit = fit_qre(load_decisions(real_log))
    assert fit.identified is False
    assert fit.alpha is None
    assert 0.30 <= fit.alpha_lower_bound <= 0.45
    assert fit.n == 60
