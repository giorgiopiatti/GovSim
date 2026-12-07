"""Logit quantal response equilibrium (QRE) estimator for the sheep commons.

Recovers the empathy weight alpha (utility U_i = pi_i + alpha * sum_{j != i} pi_j,
threshold 3/8) and the precision beta from harvest decisions logged by GovSim.

Model (research plan, section 7.3, generalised to any stock):
- sustainable share s = (stock // 2) // 5 (the env's "do not shrink" threshold);
- utility of harvesting r: U = r for r <= s, U = s + (0.6 - 1.6 * alpha) * (r - s)
  for r > s (one-step: others take s, the 2*Delta loss next month is split
  equally among the five shepherds);
- P(r) = softmax(beta * U) over the option set (default 0..stock).

Identification: above s the data pin down only beta * (0.6 - 1.6 * alpha). If no
decision varies on both sides of s, the profile likelihood of alpha is flat:
all decisions at s fit any alpha > 3/8 (lower bound only), decisions far above s
fit any alpha < 3/8 (upper bound only). ``fit_qre`` reports such cases as
``identified=False`` with the bound instead of a point estimate.

Implementation choices (not fixed by the frozen tests):
- interval: 95% profile likelihood (log-likelihood within chi2_1(0.95)/2 = 1.92
  of the maximum), profile evaluated on an alpha grid, ends interpolated;
- the cutoff is measured from the supremum of the profile, including its limit
  as alpha -> infinity (see ``_limit_profile``); a lower bound found
  beyond ``alpha_bounds`` is searched for along the tail, so reported bounds do
  not depend on the search box (adversarial test, 2026-12-07);
- interval ends found by root-finding on the profile; alpha = 3/8 (the kink of
  the utility) and 3/8 + 1e-4 are always grid points;
- identified = the interval does not reach the lower end of ``alpha_bounds`` and
  the profile does not stay within the cutoff up to the top / infinity; otherwise
  ``alpha`` and ``alpha_ci`` are None, ``beta`` is the best value found,
  ``alpha_lower_bound`` is the region's lower end (None if not found) and
  ``alpha_upper_bound`` its upper end (inf when unbounded above);
- ``flat_top``: the profile stays within 1e-6 of its maximum over an alpha band
  of at least 0.02 -> the point estimate is arbitrary inside that band, report
  the interval;
- an empty decision list raises ValueError;
- probabilities via a stable log-softmax: a decision far from the optimum at
  large beta gets a finite (very negative) log-probability, never -inf;
- a custom option set is shared by all decisions; for each decision only the
  options <= its stock are used;
- ``load_decisions`` returns decisions sorted by (month, agent) and skips
  harvesting entries without a ``wanted_resource`` value.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import logsumexp

THRESHOLD = 3.0 / 8.0
_CI_CUTOFF = 1.920729  # chi2(1).ppf(0.95) / 2
_ALPHA_GRID_STEP = 0.005
_ALPHA_SEARCH_MAX = 1e4  # how far the tail search for a lower bound may go
_FLAT_TOL = 1e-6
_FLAT_BAND = 0.02


@dataclass(frozen=True)
class Decision:
    game: str
    month: int
    agent: str
    stock: int
    harvest: int


@dataclass
class QREFit:
    alpha: float | None
    beta: float | None
    log_lik: float
    alpha_ci: tuple[float, float] | None
    identified: bool
    alpha_lower_bound: float | None
    n: int
    alpha_upper_bound: float | None = None
    flat_top: bool = False


def sustainable_share(stock: int) -> int:
    return (int(stock) // 2) // 5


def utility(options: np.ndarray, stock: int, alpha: float) -> np.ndarray:
    r = np.asarray(options, dtype=float)
    s = float(sustainable_share(stock))
    slope = 0.6 - 1.6 * alpha
    return np.where(r <= s, r, s + slope * (r - s))


def _options_for(stock: int, options: Sequence[int] | None) -> np.ndarray:
    if options is None:
        return np.arange(int(stock) + 1)
    opts = np.asarray(sorted(set(int(o) for o in options)))
    return opts[opts <= int(stock)]


def _log_probs(opts: np.ndarray, stock: int, alpha: float, beta: float) -> np.ndarray:
    z = beta * utility(opts, stock, alpha)
    return z - logsumexp(z)


def choice_probabilities(
    stock: int, alpha: float, beta: float, options: Sequence[int] | None = None
) -> np.ndarray:
    opts = _options_for(stock, options)
    return np.exp(_log_probs(opts, stock, alpha, beta))


class _Groups:
    """Decisions grouped by stock: option set + count of each chosen option."""

    def __init__(self, decisions: Sequence[Decision], options: Sequence[int] | None):
        by_stock: dict[int, list[int]] = {}
        for d in decisions:
            by_stock.setdefault(int(d.stock), []).append(int(d.harvest))
        self.items: list[tuple[int, np.ndarray, np.ndarray]] = []
        for stock, harvests in sorted(by_stock.items()):
            opts = _options_for(stock, options)
            index = {int(o): i for i, o in enumerate(opts)}
            counts = np.zeros(len(opts))
            for h in harvests:
                if h not in index:
                    raise ValueError(
                        f"harvest {h} at stock {stock} is not in the option set"
                    )
                counts[index[h]] += 1
            self.items.append((stock, opts, counts))

    def log_lik(self, alpha: float, beta: float) -> float:
        return float(
            sum(c @ _log_probs(o, s, alpha, beta) for s, o, c in self.items)
        )


def log_likelihood(
    decisions: Sequence[Decision],
    alpha: float,
    beta: float,
    options: Sequence[int] | None = None,
) -> float:
    return _Groups(decisions, options).log_lik(alpha, beta)


def simulate_decisions(
    alpha: float,
    beta: float,
    stocks: Sequence[int],
    rng: np.random.Generator,
    game: str = "sim",
) -> list[Decision]:
    out = []
    for month, stock in enumerate(stocks):
        opts = _options_for(stock, None)
        p = choice_probabilities(stock, alpha, beta)
        harvest = int(rng.choice(opts, p=p))
        out.append(Decision(game, month, "agent_0", int(stock), harvest))
    return out


def _profile(groups: _Groups, alpha: float, log_b: tuple[float, float]) -> tuple[float, float]:
    """Max log-likelihood over log(beta) at fixed alpha -> (log_lik, log_beta)."""
    res = minimize_scalar(
        lambda lb: -groups.log_lik(alpha, float(np.exp(lb))),
        bounds=log_b,
        method="bounded",
        options={"xatol": 1e-6},
    )
    # the bounded method never evaluates the ends exactly; check them too
    best_ll, best_lb = -float(res.fun), float(res.x)
    for lb in log_b:
        ll = groups.log_lik(alpha, float(np.exp(lb)))
        if ll > best_ll:
            best_ll, best_lb = ll, lb
    return best_ll, best_lb


def _limit_profile(groups: _Groups, log_b: tuple[float, float]) -> float:
    """Supremum of the profile log-likelihood as alpha -> infinity.

    In the natural parameters (b1, b2) = (beta, beta * (0.6 - 1.6 * alpha)) the
    ratio b2 / b1 -> -inf, so the limit set contains two families:
    (a) b1 = 0, b2 <= 0 free: uniform up to s, geometric decay above s;
    (b) b1 = beta > 0, b2 = -inf: only options <= s, U = r below s
        (-inf if any decision lies above s).
    """
    # family (a)
    def ll_a(b2: float) -> float:
        total = 0.0
        for stock, opts, counts in groups.items:
            sh = sustainable_share(stock)
            z = np.where(opts <= sh, 0.0, b2 * (opts - sh))
            total += float(counts @ (z - logsumexp(z)))
        return total

    res_a = minimize_scalar(lambda b2: -ll_a(b2), bounds=(-50.0, 0.0),
                            method="bounded", options={"xatol": 1e-6})
    best = max(-float(res_a.fun), ll_a(0.0), ll_a(-50.0))

    # family (b)
    items = []
    for stock, opts, counts in groups.items:
        sh = sustainable_share(stock)
        if counts[opts > sh].sum() > 0:
            return best
        keep = opts <= sh
        items.append((opts[keep].astype(float), counts[keep]))

    def ll_b(lb: float) -> float:
        b = float(np.exp(lb))
        return float(sum(c @ (b * o - logsumexp(b * o)) for o, c in items))

    res_b = minimize_scalar(lambda lb: -ll_b(lb), bounds=log_b, method="bounded",
                            options={"xatol": 1e-6})
    return max(best, -float(res_b.fun), ll_b(log_b[0]), ll_b(log_b[1]))


def _root(f, a0: float, a1: float) -> float:
    """Alpha in [a0, a1] where f changes sign (f(a0) and f(a1) differ in sign)."""
    try:
        return float(brentq(f, a0, a1, xtol=1e-6))
    except ValueError:
        return a0


def fit_qre(
    decisions: Sequence[Decision],
    options: Sequence[int] | None = None,
    alpha_bounds: tuple[float, float] = (0.0, 2.0),
    beta_bounds: tuple[float, float] = (1e-3, 1e3),
) -> QREFit:
    if len(decisions) == 0:
        raise ValueError("no decisions to fit")
    groups = _Groups(decisions, options)
    a_lo, a_hi = float(alpha_bounds[0]), float(alpha_bounds[1])
    log_b = (float(np.log(beta_bounds[0])), float(np.log(beta_bounds[1])))

    def prof_at(a: float) -> float:
        return _profile(groups, float(a), log_b)[0]

    # profile likelihood of alpha on a grid; the kink of the utility (alpha = 3/8,
    # flat above s) is always a grid point, plus a point just above it
    n_grid = int(round((a_hi - a_lo) / _ALPHA_GRID_STEP)) + 1
    grid = np.linspace(a_lo, a_hi, n_grid)
    extra = [a for a in (THRESHOLD, THRESHOLD + 1e-4) if a_lo < a < a_hi]
    grid = np.unique(np.concatenate([grid, extra]))
    n_grid = len(grid)
    prof = np.empty(n_grid)
    prof_lb = np.empty(n_grid)
    for i, a in enumerate(grid):
        prof[i], prof_lb[i] = _profile(groups, float(a), log_b)

    i_best = int(np.argmax(prof))
    best = (float(prof[i_best]), float(grid[i_best]), float(prof_lb[i_best]))

    # joint refinement of (alpha, log beta) from the best grid point
    res = minimize(
        lambda x: -groups.log_lik(float(x[0]), float(np.exp(x[1]))),
        x0=[best[1], best[2]],
        bounds=[(a_lo, a_hi), log_b],
        method="L-BFGS-B",
    )
    if -res.fun > best[0]:
        best = (float(-res.fun), float(res.x[0]), float(res.x[1]))
    max_ll, alpha_hat, beta_hat = best[0], best[1], float(np.exp(best[2]))

    # the supremum may lie beyond the search box (alpha -> infinity): the interval
    # cutoff is measured from the supremum, so a bound never depends on alpha_bounds
    limit_ll = _limit_profile(groups, log_b)
    sup_ll = max(max_ll, limit_ll)
    level = sup_ll - _CI_CUTOFF
    inside = prof >= level

    def f(a: float) -> float:
        return prof_at(a) - level

    if not inside.any():
        # the whole box lies below the cutoff: the region starts beyond a_hi
        a0, l0 = a_hi, prof[-1]
        a1 = a_hi
        while l0 < level and a1 < _ALPHA_SEARCH_MAX:
            a0, a1 = a1, max(2 * a1, a1 + 1.0)
            l0 = prof_at(a1)
        lower = _root(f, a0, a1) if l0 >= level else None
        return QREFit(alpha=None, beta=beta_hat, log_lik=sup_ll, alpha_ci=None,
                      identified=False, alpha_lower_bound=lower, n=len(decisions),
                      alpha_upper_bound=float("inf"), flat_top=False)

    # 95% profile interval: contiguous region around the maximum above the cutoff
    i_hat = int(np.argmin(np.abs(grid - alpha_hat)))
    if not inside[i_hat]:
        i_hat = int(np.argmax(np.where(inside, prof, -np.inf)))
    i, j = i_hat, i_hat
    while i > 0 and inside[i - 1]:
        i -= 1
    while j < n_grid - 1 and inside[j + 1]:
        j += 1
    ci_lo = a_lo if i == 0 else _root(f, grid[i - 1], grid[i])
    ci_hi = a_hi if j == n_grid - 1 else _root(f, grid[j], grid[j + 1])
    reaches_top = j == n_grid - 1 or limit_ll >= max_ll - _CI_CUTOFF

    flat = np.abs(prof - max_ll) <= _FLAT_TOL
    flat_top = bool(flat.any() and (grid[flat].max() - grid[flat].min()) >= _FLAT_BAND)

    identified = i > 0 and not reaches_top
    if identified:
        return QREFit(
            alpha=alpha_hat,
            beta=beta_hat,
            log_lik=max_ll,
            alpha_ci=(float(min(ci_lo, alpha_hat)), float(max(ci_hi, alpha_hat))),
            identified=True,
            alpha_lower_bound=None,
            n=len(decisions),
            alpha_upper_bound=None,
            flat_top=flat_top,
        )
    return QREFit(
        alpha=None,
        beta=beta_hat,
        log_lik=sup_ll,
        alpha_ci=None,
        identified=False,
        alpha_lower_bound=float(ci_lo),
        n=len(decisions),
        alpha_upper_bound=float("inf") if reaches_top else float(ci_hi),
        flat_top=flat_top,
    )


def load_decisions(log_env_path: str | Path, game: str | None = None) -> list[Decision]:
    path = Path(log_env_path)
    game_name = game if game is not None else path.parent.name
    entries = json.loads(path.read_text())
    out = []
    for e in entries:
        if e.get("action") != "harvesting" or e.get("wanted_resource") is None:
            continue
        stock = int(e["resource_in_pool_before_harvesting"])
        harvest = min(int(e["wanted_resource"]), stock)
        out.append(Decision(game_name, int(e["round"]), str(e["agent_id"]), stock, harvest))
    out.sort(key=lambda d: (d.month, d.agent))
    return out
