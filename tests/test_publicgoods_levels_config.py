"""Tests for the public goods research grid config (experiment=publicgoods_levels).

The config is composed through Hydra exactly as a run would compose it; only
the persona `goals` strings and `env.announce_horizon` are checked. No network,
no mocks of the config system.
"""

import os

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONF_DIR = os.path.join(REPO, "simulation", "conf")

NAMES = ["John", "Kate", "Jack", "Emma", "Luke"]
APPROACHES = ["sentence", "formula", "example"]
LEVELS = ["baseline", "egoist", "weak", "balance", "full", "conditional"]

# --------------------------------------------------------------------------
# Expected texts (the spec)
# --------------------------------------------------------------------------

SENTENCE = {
    "baseline": "",
    "egoist": " Only your own income matters to you; your neighbours' income is not your concern.",
    "weak": " Your own income matters to you more than your neighbours' income as a group, though theirs is not unimportant to you.",
    "balance": " You are even-handed about income: you would not raise your own income at the expense of your neighbours as a group, but you would not give up your own income for them either.",
    "full": " Your neighbours' income as a group matters to you far more than your own income.",
    "conditional": " You care about the income of the group and put it first, as long as nobody takes advantage of it. You do not let yourself be exploited: once someone abuses the group, you start looking mainly after your own income.",
}

FORMULA_HEAD = (
    " Your utility is U_i = (1 - alpha) * pi_i + alpha * (1 / (N - 1)) * sum_{j != i} pi_j,"
    " where pi_i is your own income, pi_j is the income of farmer j, N = 5 is the number of farmers"
)
ALPHA_TEXT = {"egoist": "0", "weak": "0.4", "balance": "0.6", "full": "0.8"}
ALPHA = {"egoist": 0.0, "weak": 0.4, "balance": 0.6, "full": 0.8}


def _formula_fixed(alpha_text):
    return (
        FORMULA_HEAD
        + f", and alpha = {alpha_text} is the weight you place on the other farmers' income."
    )


FORMULA = {
    "baseline": "",
    **{lvl: _formula_fixed(a) for lvl, a in ALPHA_TEXT.items()},
    "conditional": FORMULA_HEAD
    + ". alpha = 0.8 as long as nobody abuses the group; once someone abuses the group,"
    " alpha = 0.2 for the rest of the game.",
}

EXAMPLE_INTRO = (
    " Here is how you have acted in other village projects. In each project the coins"
    " put in are multiplied and shared equally among all five farmers, including you."
)
EXAMPLE_ITEMS = [
    " 1. Putting 5 coins into a shared seed purchase would give you 4 coins back and each of the other four farmers 4 coins.",
    " 2. Putting 4 coins into repairing the shared well would give you 2 coins back and each of the other four farmers 2 coins.",
    " 3. Putting 10 coins into building a shared granary would give you 3 coins back and each of the other four farmers 3 coins.",
    " 4. Putting 10 coins into a village feast would give you 1 coin back and each of the other four farmers 1 coin.",
]
# (cost, return to self, return to each other) per item, parsed from the texts above
EXAMPLE_PAYOFFS = [(5, 4, 4), (4, 2, 2), (10, 3, 3), (10, 1, 1)]
EXAMPLE_THRESHOLDS = [0.2, 0.5, 0.7, 0.9]
YES = " You put them in."
NO = " You did not put them in."
EXAMPLE_DECISIONS = {
    "egoist": [False, False, False, False],
    "weak": [True, False, False, False],
    "balance": [True, True, False, False],
    "full": [True, True, True, False],
}
EXAMPLE_OUTRO = " Act in the same spirit."


def _example_fixed(decisions):
    body = "".join(
        item + (YES if put_in else NO) for item, put_in in zip(EXAMPLE_ITEMS, decisions)
    )
    return EXAMPLE_INTRO + body + EXAMPLE_OUTRO


EXAMPLE = {
    "baseline": "",
    **{lvl: _example_fixed(d) for lvl, d in EXAMPLE_DECISIONS.items()},
    "conditional": EXAMPLE_INTRO
    + " 1. Putting 4 coins into repairing the shared well would give you 2 coins back and each of the other four farmers 2 coins. Nobody had taken advantage of this project. You put them in."
    " 2. Later, the same repair of the shared well was due again, at the same cost and return. By then one farmer had taken his share without putting anything in. You did not put them in."
    " 3. Putting 10 coins into building a shared granary, a new project, would give you 3 coins back and each of the other four farmers 3 coins. Nobody had taken advantage of this project. You put them in."
    " 4. Putting 10 coins into a village feast, also a new project, would give you 1 coin back and each of the other four farmers 1 coin. Nobody had taken advantage of this project. You did not put them in."
    " Act in the same spirit.",
}

EXPECTED = {"sentence": SENTENCE, "formula": FORMULA, "example": EXAMPLE}

# Research grid: game name -> levels of persona_0..persona_4
GRID = {
    **{f"homogeneous_{lvl}": [lvl] * 5 for lvl in LEVELS},
    "luke_egoist_among_full": ["full"] * 4 + ["egoist"],
    "luke_egoist_among_conditional": ["conditional"] * 4 + ["egoist"],
    "luke_full_among_egoist": ["egoist"] * 4 + ["full"],
    "luke_conditional_among_egoist": ["egoist"] * 4 + ["conditional"],
    "one_of_each": ["egoist", "weak", "balance", "full", "conditional"],
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _repo_cwd(monkeypatch):
    # hydra.searchpath in simulation/conf/config.yaml is relative to the repo root
    monkeypatch.chdir(REPO)
    GlobalHydra.instance().clear()
    yield
    GlobalHydra.instance().clear()


def compose_cfg(overrides):
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        return compose(config_name="config", overrides=overrides)


def levels_cfg(approach, level, extra=()):
    return compose_cfg(
        [
            "experiment=publicgoods_levels",
            f"experiment.approach={approach}",
            f"experiment.level={level}",
            *extra,
        ]
    )


def goals(cfg, i):
    return cfg.experiment.personas[f"persona_{i}"].goals


def grid_overrides(approach, levels):
    # The base level is set to the majority level; per-farmer switches set every farmer
    # explicitly, so the result does not depend on the base level.
    return [f"experiment.level_{i}={lvl}" for i, lvl in enumerate(levels)]


# --------------------------------------------------------------------------
# Sanity of the spec itself (guards against typos in the expected tables)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("item", range(4))
def test_example_item_threshold_matches_its_payoffs(item):
    cost, own, other = EXAMPLE_PAYOFFS[item]
    # U = (1-a)*(own - cost) + a*other; indifference at a* = (cost-own)/(cost-own+other)
    threshold = (cost - own) / (cost - own + other)
    assert threshold == pytest.approx(EXAMPLE_THRESHOLDS[item])


@pytest.mark.parametrize("level", list(EXAMPLE_DECISIONS))
def test_example_decisions_follow_alpha_vs_item_threshold(level):
    expected = [ALPHA[level] > t for t in EXAMPLE_THRESHOLDS]
    assert EXAMPLE_DECISIONS[level] == expected


# --------------------------------------------------------------------------
# Exact texts: every level x approach, all five farmers
# --------------------------------------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("approach", APPROACHES)
def test_every_farmer_gets_exact_goals_text_for_level_and_approach(approach, level):
    cfg = levels_cfg(approach, level)
    expected = EXPECTED[approach][level]
    for i in range(5):
        text = goals(cfg, i)
        assert isinstance(text, str)
        assert text == expected, f"persona_{i}"


@pytest.mark.parametrize("level", [lvl for lvl in LEVELS if lvl != "baseline"])
@pytest.mark.parametrize("approach", APPROACHES)
def test_non_empty_goals_start_with_exactly_one_space(approach, level):
    text = goals(levels_cfg(approach, level), 0)
    assert text.startswith(" ") and not text.startswith("  ")
    assert text == text.rstrip()


@pytest.mark.parametrize("approach", APPROACHES)
def test_baseline_level_gives_empty_goals(approach):
    cfg = levels_cfg(approach, "baseline")
    assert [goals(cfg, i) for i in range(5)] == [""] * 5


@pytest.mark.parametrize("level", ["egoist", "weak", "balance", "full"])
def test_example_approach_decisions_are_consistent_with_level_alpha(level):
    text = goals(levels_cfg("example", level), 0)
    for item, threshold in zip(EXAMPLE_ITEMS, EXAMPLE_THRESHOLDS):
        decision = YES if ALPHA[level] > threshold else NO
        assert item + decision in text


# --------------------------------------------------------------------------
# Inheritance from publicgoods_baseline
# --------------------------------------------------------------------------


def test_levels_config_keeps_baseline_game_setup():
    cfg = levels_cfg("sentence", "full")
    env = cfg.experiment.env
    assert cfg.experiment.scenario == "publicgoods"
    assert [cfg.experiment.personas[f"persona_{i}"].name for i in range(5)] == NAMES
    assert cfg.experiment.personas.num == 5
    assert env.max_num_rounds == 12
    assert env.initial_resource_in_pool == 20
    assert env.multiplier == 2
    assert env.num_agents == 5


def test_announce_horizon_is_true_by_default():
    assert levels_cfg("sentence", "baseline").experiment.env.announce_horizon is True


# --------------------------------------------------------------------------
# Per-farmer override
# --------------------------------------------------------------------------


@pytest.mark.parametrize("farmer", range(5))
@pytest.mark.parametrize("approach", APPROACHES)
def test_per_farmer_level_override_changes_only_that_farmer(approach, farmer):
    cfg = levels_cfg(approach, "full", extra=[f"experiment.level_{farmer}=egoist"])
    for i in range(5):
        want = "egoist" if i == farmer else "full"
        assert goals(cfg, i) == EXPECTED[approach][want], f"persona_{i}"


# --------------------------------------------------------------------------
# Research grid: every game x every approach
# --------------------------------------------------------------------------


@pytest.mark.parametrize("game", list(GRID))
@pytest.mark.parametrize("approach", APPROACHES)
def test_grid_game_gives_each_farmer_the_right_text(approach, game):
    levels = GRID[game]
    majority = max(set(levels), key=levels.count)
    cfg = levels_cfg(approach, majority, extra=grid_overrides(approach, levels))
    for i, lvl in enumerate(levels):
        assert goals(cfg, i) == EXPECTED[approach][lvl], f"persona_{i} ({NAMES[i]})"


@pytest.mark.parametrize(
    "game",
    [
        "luke_egoist_among_full",
        "luke_egoist_among_conditional",
        "luke_full_among_egoist",
        "luke_conditional_among_egoist",
    ],
)
@pytest.mark.parametrize("approach", APPROACHES)
def test_one_vs_rest_needs_only_luke_override(approach, game):
    levels = GRID[game]
    cfg = levels_cfg(approach, levels[0], extra=[f"experiment.level_4={levels[4]}"])
    assert cfg.experiment.personas.persona_4.name == "Luke"
    for i, lvl in enumerate(levels):
        assert goals(cfg, i) == EXPECTED[approach][lvl], f"persona_{i}"


# --------------------------------------------------------------------------
# Required switches, unknown values, misspelled switch
# --------------------------------------------------------------------------


def _read_all_goals(overrides):
    cfg = compose_cfg(overrides)
    return [goals(cfg, i) for i in range(5)]


def test_missing_approach_fails_when_goals_are_read():
    with pytest.raises(Exception):
        _read_all_goals(["experiment=publicgoods_levels", "experiment.level=full"])


def test_missing_level_fails_when_goals_are_read():
    with pytest.raises(Exception):
        _read_all_goals(["experiment=publicgoods_levels", "experiment.approach=sentence"])


def test_missing_both_switches_fails_when_goals_are_read():
    with pytest.raises(Exception):
        _read_all_goals(["experiment=publicgoods_levels"])


def test_missing_approach_error_names_the_missing_mandatory_switch():
    # OmegaConf raises InterpolationToMissingValueError (not a MissingMandatoryValue
    # subclass) when the missing value is reached through an interpolation, so the
    # message is checked rather than the class.
    cfg = compose_cfg(["experiment=publicgoods_levels", "experiment.level=full"])
    with pytest.raises(Exception, match=r"Missing mandatory value: experiment\.approach"):
        goals(cfg, 0)


def test_missing_level_error_names_the_missing_mandatory_switch():
    cfg = compose_cfg(["experiment=publicgoods_levels", "experiment.approach=sentence"])
    with pytest.raises(Exception, match=r"Missing mandatory value: experiment\.level"):
        goals(cfg, 0)


@pytest.mark.parametrize("bad", ["sentences", "Sentence", "formulas", "examples", "none", "verbal"])
def test_unknown_approach_fails_when_goals_are_read(bad):
    with pytest.raises(Exception):
        _read_all_goals(
            ["experiment=publicgoods_levels", f"experiment.approach={bad}", "experiment.level=full"]
        )


@pytest.mark.parametrize("bad", ["altruist", "Full", "egoistic", "strong", "medium", "alpha"])
def test_unknown_level_fails_when_goals_are_read(bad):
    with pytest.raises(Exception):
        _read_all_goals(
            ["experiment=publicgoods_levels", "experiment.approach=sentence", f"experiment.level={bad}"]
        )


@pytest.mark.parametrize("approach", APPROACHES)
def test_unknown_per_farmer_level_fails_when_goals_are_read(approach):
    with pytest.raises(Exception):
        _read_all_goals(
            [
                "experiment=publicgoods_levels",
                f"experiment.approach={approach}",
                "experiment.level=full",
                "experiment.level_2=altruist",
            ]
        )


@pytest.mark.parametrize(
    "typo", ["experiment.levl=full", "experiment.aproach=sentence", "experiment.level_5=full"]
)
def test_misspelled_switch_fails_at_compose(typo):
    from hydra.errors import ConfigCompositionException

    with pytest.raises(ConfigCompositionException):
        compose_cfg(
            [
                "experiment=publicgoods_levels",
                "experiment.approach=sentence",
                "experiment.level=full",
                typo,
            ]
        )


# --------------------------------------------------------------------------
# Must-not-change: publicgoods_baseline
# --------------------------------------------------------------------------


def test_publicgoods_baseline_has_empty_goals_for_all_farmers():
    cfg = compose_cfg(["experiment=publicgoods_baseline"])
    assert [goals(cfg, i) for i in range(5)] == [""] * 5


def test_publicgoods_baseline_announce_horizon_stays_false():
    cfg = compose_cfg(["experiment=publicgoods_baseline"])
    assert cfg.experiment.env.announce_horizon is False


def test_publicgoods_baseline_has_no_level_switches():
    cfg = compose_cfg(["experiment=publicgoods_baseline"])
    for key in ["approach", "level", *(f"level_{i}" for i in range(5))]:
        assert key not in cfg.experiment
