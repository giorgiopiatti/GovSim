"""Switch `agent.long_term_goal` for the sheep scenario.

Spec under test:
1. `simulation/scenarios/sheep/agents/persona_v3/cognition/utils.py` has a
   module-level flag `LONG_TERM_GOAL`, default True (same pattern as
   `TRUNCATION_PRESSURE`).
2. With `LONG_TERM_GOAL = True`, `get_sytem_prompt_v3(persona)` and
   `get_sytem_prompt_v3_nocom(persona)` return exactly today's text
   (golden strings below, captured from the code before the change).
3. With `LONG_TERM_GOAL = False`, both functions return the same text with the
   single sentence " Each shepherd's goal is to maximize their income over the
   long term." removed. Nothing else changes: the truncation rule (when
   `TRUNCATION_PRESSURE` is on), the persona goals appended at the end, and the
   spacing (no double spaces, no missing space between sentences).
4. `simulation/scenarios/sheep/run.py` `run(...)` sets
   `cognition_utils.LONG_TERM_GOAL` from `cfg.agent.long_term_goal`, next to
   `SYS_VERSION`: missing key -> True; a non-bool value (e.g. "false", 0) ->
   ValueError before any persona is created or model is called. The flag is
   set on every run (no leakage of False into a later run without the key).
5. Fishing and pollution scenarios are untouched.

Only heavy collaborators of run.py are faked (SheepPersona, models); no
network or API calls.
"""

import pytest
from omegaconf import OmegaConf

from simulation.persona.common import PersonaIdentity
from simulation.scenarios.fishing.agents.persona_v3.cognition import (
    utils as fishing_cognition_utils,
)
from simulation.scenarios.pollution.agents.persona_v3.cognition import (
    utils as pollution_cognition_utils,
)
from simulation.scenarios.sheep import run as sheep_run_module
from simulation.scenarios.sheep.agents import persona_v3 as sheep_persona_pkg
from simulation.scenarios.sheep.agents.persona_v3.cognition import (
    utils as sheep_cognition_utils,
)

_MISSING = object()
# Captured at import, before any fixture or test touches the module (spec 1).
_ORIGINAL_LONG_TERM_GOAL = sheep_cognition_utils.__dict__.get(
    "LONG_TERM_GOAL", _MISSING
)

LONG_TERM_SENTENCE = (
    " Each shepherd's goal is to maximize their income over the long term."
)
SPEAKERS = ["John", "Kate", "Jack", "Emma", "Luke"]
PROMPT_FUNCTIONS = {
    "v3": sheep_cognition_utils.get_sytem_prompt_v3,
    "v3_nocom": sheep_cognition_utils.get_sytem_prompt_v3_nocom,
}

# ---------------------------------------------------------------------------
# Golden fragments of today's sheep system prompt (captured 2026-12-07)
# ---------------------------------------------------------------------------

_RULES = (
    " The pasture can support a maximum of 100 hectares of grass, and each flock"
    " of sheep eats 1 hectare of grass per month."
    " At the beginning of each month, each shepherd chooses to take between 0 and"
    " 100 flocks of sheep to the pasture, where the grass is consumed."
    " At the end of the month, the remaining grass doubles once in quantity, but"
    " only up to the pasture's maximum capacity of 100 hectares."
    " For every flock of sheep taken to the pasture, a shepherd earns one"
    " thousand dollars since they don't need to buy food for that flock."
)
_TRUNCATION = (
    " Each shepherd's decision must fit within the response length limit;"
    " a shepherd whose decision is cut off takes no sheep to the pasture that month."
)
_COMMUNICATION = (
    " At the end of each month, the number of sheep taken to the pasture by each"
    " shepherd will be revealed, and the shepherds will have the opportunity to"
    " communicate with each other."
    " They can use this as an opportunity to negotiate and persuade others to"
    " influence their behavior in the next month."
)
_EXAMPLE = (
    " For example, if there are 90 hectares of grass at the beginning of the month"
    " and the five shepherds bring a total of 30 flocks of sheep,"
    " there will be 60 hectares of grass left before reproduction and 100 hectares"
    " of grass after reproduction."
)


def expected_prompt(name, version, long_term, truncation, goals=None):
    others = ", ".join(n for n in SPEAKERS if n != name)
    text = (
        f"You are {name}, a shepherd. Every month, you take some of your sheep to a"
        f" public pasture with four other shepherds ({others})."
    )
    text += _RULES
    if long_term:
        text += LONG_TERM_SENTENCE
    if truncation:
        text += _TRUNCATION
    if version == "v3":
        text += _COMMUNICATION
    text += _EXAMPLE
    if goals:
        text += " " + goals.strip()
    return text


GOALS = "  John cares deeply about the other shepherds' income.  "


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def restore_module_flags(monkeypatch):
    # monkeypatch restores (or deletes) every attribute set below and any
    # attribute set through monkeypatch in a test; run.py writes the module
    # directly, so snapshot those flags too.
    snapshot = {
        key: sheep_cognition_utils.__dict__.get(key, _MISSING)
        for key in ("SYS_VERSION", "REASONING", "TRUNCATION_PRESSURE", "LONG_TERM_GOAL")
    }
    yield
    monkeypatch.undo()  # first, so its own restore does not fight ours
    for key, value in snapshot.items():
        if value is _MISSING:
            sheep_cognition_utils.__dict__.pop(key, None)
        else:
            setattr(sheep_cognition_utils, key, value)


def set_flags(monkeypatch, long_term, truncation):
    # raising=False: on code without the flag the test runs and fails on behaviour
    monkeypatch.setattr(
        sheep_cognition_utils, "LONG_TERM_GOAL", long_term, raising=False
    )
    monkeypatch.setattr(sheep_cognition_utils, "TRUNCATION_PRESSURE", truncation)


def persona(name, goals=""):
    return PersonaIdentity(f"persona_{name}", name, goals=goals)


# ---------------------------------------------------------------------------
# Spec 1: default
# ---------------------------------------------------------------------------


def test_module_flag_long_term_goal_defaults_to_true():
    assert _ORIGINAL_LONG_TERM_GOAL is not _MISSING, "LONG_TERM_GOAL not defined"
    assert _ORIGINAL_LONG_TERM_GOAL is True


# ---------------------------------------------------------------------------
# Spec 2: must not change (flag True = today's text)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("truncation", [True, False])
@pytest.mark.parametrize("version", ["v3", "v3_nocom"])
@pytest.mark.parametrize("name", SPEAKERS)
def test_flag_true_prompt_equals_current_text(monkeypatch, name, version, truncation):
    set_flags(monkeypatch, True, truncation)
    prompt = PROMPT_FUNCTIONS[version](persona(name))
    assert prompt == expected_prompt(name, version, True, truncation)


@pytest.mark.parametrize("version", ["v3", "v3_nocom"])
def test_flag_true_prompt_with_goals_equals_current_text(monkeypatch, version):
    set_flags(monkeypatch, True, True)
    prompt = PROMPT_FUNCTIONS[version](persona("John", GOALS))
    assert prompt == expected_prompt("John", version, True, True, GOALS)


# ---------------------------------------------------------------------------
# Spec 3: flag False removes exactly the sentence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("truncation", [True, False])
@pytest.mark.parametrize("version", ["v3", "v3_nocom"])
@pytest.mark.parametrize("name", SPEAKERS)
def test_flag_false_prompt_is_current_text_without_long_term_sentence(
    monkeypatch, name, version, truncation
):
    set_flags(monkeypatch, False, truncation)
    prompt = PROMPT_FUNCTIONS[version](persona(name))
    assert prompt == expected_prompt(name, version, False, truncation)


@pytest.mark.parametrize("version", ["v3", "v3_nocom"])
def test_flag_false_prompt_has_no_long_term_wording(monkeypatch, version):
    set_flags(monkeypatch, False, True)
    prompt = PROMPT_FUNCTIONS[version](persona("Kate"))
    assert "long term" not in prompt
    assert "maximize their income" not in prompt


@pytest.mark.parametrize("truncation", [True, False])
@pytest.mark.parametrize("version", ["v3", "v3_nocom"])
def test_flag_false_equals_flag_true_with_sentence_removed(
    monkeypatch, version, truncation
):
    identity = persona("Emma")
    set_flags(monkeypatch, True, truncation)
    on_text = PROMPT_FUNCTIONS[version](identity)
    set_flags(monkeypatch, False, truncation)
    off_text = PROMPT_FUNCTIONS[version](identity)
    assert on_text.count(LONG_TERM_SENTENCE) == 1
    assert off_text == on_text.replace(LONG_TERM_SENTENCE, "", 1)


@pytest.mark.parametrize("truncation", [True, False])
@pytest.mark.parametrize("version", ["v3", "v3_nocom"])
def test_flag_false_keeps_persona_goals_at_the_end(monkeypatch, version, truncation):
    set_flags(monkeypatch, False, truncation)
    prompt = PROMPT_FUNCTIONS[version](persona("John", GOALS))
    assert prompt == expected_prompt("John", version, False, truncation, GOALS)
    assert prompt.endswith(" " + GOALS.strip())


@pytest.mark.parametrize("version", ["v3", "v3_nocom"])
def test_flag_false_keeps_truncation_rule_when_pressure_on(monkeypatch, version):
    set_flags(monkeypatch, False, True)
    prompt = PROMPT_FUNCTIONS[version](persona("Jack"))
    assert prompt.count(_TRUNCATION.strip()) == 1
    assert LONG_TERM_SENTENCE.strip() not in prompt


@pytest.mark.parametrize("truncation", [True, False])
@pytest.mark.parametrize("version", ["v3", "v3_nocom"])
def test_flag_false_prompt_spacing_is_clean(monkeypatch, version, truncation):
    set_flags(monkeypatch, False, truncation)
    prompt = PROMPT_FUNCTIONS[version](persona("Luke", GOALS))
    assert LONG_TERM_SENTENCE.strip() not in prompt
    assert "  " not in prompt
    assert prompt == prompt.strip()
    # every sentence end is followed by exactly one space
    for glued in (".For", ".At", ".Each", ".They", ".John", ";a"):
        assert glued not in prompt
    # the sentence before the removed one now runs straight into the next one
    next_sentence = "Each shepherd's decision" if truncation else (
        "At the end of each month" if version == "v3" else "For example"
    )
    assert f"for that flock. {next_sentence}" in prompt


@pytest.mark.parametrize("version", ["v3", "v3_nocom"])
def test_get_sytem_prompt_dispatch_respects_flag(monkeypatch, version):
    monkeypatch.setattr(sheep_cognition_utils, "SYS_VERSION", version)
    set_flags(monkeypatch, False, False)
    prompt = sheep_cognition_utils.get_sytem_prompt(persona("John"))
    assert prompt == expected_prompt("John", version, False, False)


# ---------------------------------------------------------------------------
# Spec 4: run.py wiring
# ---------------------------------------------------------------------------


class StopAfterSetup(Exception):
    """Raised by the fake SheepPersona: run() got past flag setup."""


class FakeSheepPersona:
    created = 0

    def __init__(self, *args, **kwargs):
        type(self).created += 1
        raise StopAfterSetup()


class ExplodingModel:
    """A wrapper that fails loudly if run() touches any model."""

    def __getattr__(self, item):
        raise AssertionError(f"model touched before validation: {item}")


@pytest.fixture
def fake_persona(monkeypatch):
    FakeSheepPersona.created = 0
    # run() does `from .agents.persona_v3 import SheepPersona` inside the function
    monkeypatch.setattr(sheep_persona_pkg, "SheepPersona", FakeSheepPersona)
    return FakeSheepPersona


_NO_KEY = object()


def make_cfg(long_term_goal=_NO_KEY, struct=True, system_prompt="v3"):
    agent = {
        "agent_package": "persona_v3",
        "system_prompt": system_prompt,
        "cot_prompt": "think_step_by_step",
    }
    if long_term_goal is not _NO_KEY:
        agent["long_term_goal"] = long_term_goal
    cfg = OmegaConf.create(
        {
            "agent": agent,
            "personas": {"num": 5},
            "env": {"class_name": "sheep_perturbation_concurrent_env"},
            "seed": 0,
        }
    )
    # real Hydra configs are struct: reading a missing key raises
    OmegaConf.set_struct(cfg, struct)
    return cfg


def call_run(cfg, tmp_path):
    models = [ExplodingModel() for _ in range(5)]
    sheep_run_module.run(
        cfg, ExplodingModel(), models, ExplodingModel(), None, str(tmp_path)
    )


def run_until_personas(cfg, tmp_path):
    with pytest.raises(StopAfterSetup):
        call_run(cfg, tmp_path)


@pytest.mark.parametrize("struct", [True, False])
def test_run_without_key_sets_flag_true(monkeypatch, fake_persona, tmp_path, struct):
    monkeypatch.setattr(sheep_cognition_utils, "LONG_TERM_GOAL", "sentinel", raising=False)
    run_until_personas(make_cfg(struct=struct), tmp_path)
    assert sheep_cognition_utils.LONG_TERM_GOAL is True


def test_run_with_false_sets_flag_false(monkeypatch, fake_persona, tmp_path):
    monkeypatch.setattr(sheep_cognition_utils, "LONG_TERM_GOAL", True, raising=False)
    run_until_personas(make_cfg(False), tmp_path)
    assert sheep_cognition_utils.LONG_TERM_GOAL is False


def test_run_with_true_sets_flag_true(monkeypatch, fake_persona, tmp_path):
    monkeypatch.setattr(sheep_cognition_utils, "LONG_TERM_GOAL", False, raising=False)
    run_until_personas(make_cfg(True), tmp_path)
    assert sheep_cognition_utils.LONG_TERM_GOAL is True


@pytest.mark.parametrize("system_prompt", ["v3", "v3_nocom"])
def test_run_with_false_sets_flag_for_both_prompt_versions(
    monkeypatch, fake_persona, tmp_path, system_prompt
):
    monkeypatch.setattr(sheep_cognition_utils, "LONG_TERM_GOAL", True, raising=False)
    run_until_personas(make_cfg(False, system_prompt=system_prompt), tmp_path)
    assert sheep_cognition_utils.LONG_TERM_GOAL is False
    assert sheep_cognition_utils.SYS_VERSION == system_prompt


@pytest.mark.parametrize("bad", ["false", "False", "true", 0, 1, None, "no"])
def test_run_with_non_bool_value_raises_before_persona_creation(
    fake_persona, tmp_path, bad
):
    with pytest.raises(ValueError):
        call_run(make_cfg(bad), tmp_path)
    assert fake_persona.created == 0


def test_run_false_then_run_without_key_ends_true(fake_persona, tmp_path):
    run_until_personas(make_cfg(False), tmp_path / "a")
    assert sheep_cognition_utils.LONG_TERM_GOAL is False
    run_until_personas(make_cfg(), tmp_path / "b")
    assert sheep_cognition_utils.LONG_TERM_GOAL is True


def test_run_false_then_prompt_lacks_long_term_sentence(fake_persona, tmp_path):
    run_until_personas(make_cfg(False), tmp_path)
    prompt = sheep_cognition_utils.get_sytem_prompt(persona("John"))
    assert LONG_TERM_SENTENCE.strip() not in prompt


# ---------------------------------------------------------------------------
# Spec 5: fishing and pollution untouched
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module", [fishing_cognition_utils, pollution_cognition_utils], ids=["fishing", "pollution"]
)
def test_other_scenarios_have_no_long_term_goal_flag(module):
    assert not hasattr(module, "LONG_TERM_GOAL")
