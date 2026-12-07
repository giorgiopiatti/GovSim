"""Adversarial runtime tests for analysis.qre (logit QRE estimator).

Each test asserts the behaviour a researcher needs for RQ3 (recovered alpha vs
set alpha). A failing test marks a weakness found by attack, not a style issue.
No network, no API calls, no mocking of the module under test.
"""

import numpy as np
import pytest

from analysis.qre import Decision, fit_qre, log_likelihood


def decisions_at_full_pasture(harvests):
    return [
        Decision(game="adv", month=i % 12, agent=f"persona_{i % 5}",
                 stock=100, harvest=h)
        for i, h in enumerate(harvests)
    ]


def profile_log_lik(decisions, alpha):
    """Max log-likelihood over beta at fixed alpha (fine log grid, public API only)."""
    betas = np.exp(np.linspace(np.log(1e-3), np.log(1e3), 4001))
    return max(log_likelihood(decisions, alpha, float(b)) for b in betas)


def test_unidentified_lower_bound_does_not_depend_on_alpha_search_upper_end():
    # Attack vector: real logs contain fallback harvests of 0 (parse failures ->
    # default) next to decisions at s. Below-s decisions force a small beta, the
    # profile then rises monotonically towards alpha_bounds[1], and the reported
    # "alpha >= bound" is measured from the value at the box edge. A lower bound
    # claimed in the paper must not move when the arbitrary search box is widened.
    # (Real log sheep_v7.0/alpha_100: set alpha 1.0, reported alpha >= 1.74.)
    # Arrange
    decisions = decisions_at_full_pasture([10] * 55 + [0] * 5)

    # Act
    narrow = fit_qre(decisions, alpha_bounds=(0.0, 2.0))
    wide = fit_qre(decisions, alpha_bounds=(0.0, 4.0))

    # Assert
    assert narrow.identified is False and wide.identified is False
    assert narrow.alpha_lower_bound == pytest.approx(wide.alpha_lower_bound, abs=0.1)


def test_fit_qre_rejects_an_empty_decision_list():
    # Attack vector: a run cut short before its first harvest, or a group filter
    # that matches nothing, yields []. A silent QREFit (beta at its upper bound,
    # "alpha in [0, 2]") looks like a genuine unidentified result in a results
    # table; the estimator should refuse instead.
    # Arrange
    decisions = []

    # Act / Assert
    with pytest.raises(ValueError):
        fit_qre(decisions)


def test_identified_interval_contains_alphas_whose_profile_is_within_cutoff():
    # Attack vector: no decision below s (typical LLM data: s or a bit above).
    # The profile jumps at the kink alpha = 3/8 (slope 0) and is flat just above
    # it; the interval end is linearly interpolated across the 0.005 grid cell
    # containing the kink, so the reported lower end can exclude alphas whose
    # profile log-likelihood equals the maximum.
    # Arrange
    decisions = decisions_at_full_pasture([10] * 45 + [12] * 8 + [14] * 2)
    fit = fit_qre(decisions)
    probe_alpha = 0.377

    # Act
    probe_ll = profile_log_lik(decisions, probe_alpha)

    # Assert
    assert fit.identified is True
    assert probe_ll >= fit.log_lik - 1.920729  # probe is inside the 95% region
    assert fit.alpha_ci[0] <= probe_alpha
