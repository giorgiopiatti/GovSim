"""Step 8: reproducible environment, strict select parsing, markdown-tolerant
conversation marker, complete reflection insights, persona goals spacing.

Spec under test:
1. Environment allocation is reproducible from the reset seed (stochastic
   over-harvest allocation; random-sequential agent order independent of the
   global numpy RNG); SheepPerturbationEnv.reset accepts a seed.
2. Integer select returns only an allowed option (or the default).
3. Text select matches whole words, case-insensitive, and returns the option's
   own spelling.
4. The conversation chain cuts the utterance before a markdown-formatted
   "Conversation conclusion by me" marker (sheep, fishing, pollution).
5. prompt_insight_and_evidence stores every list item of the reply.
6. Persona goals are appended to the system prompt after a space.

Only the LLM boundary (ModelAPI.request_api) is faked; no network.
"""

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from pathfinder import ModelAPI, assistant, user
from simulation.persona.common import (
    PersonaAction,
    PersonaActionChat,
    PersonaActionHarvesting,
    PersonaIdentity,
)
from simulation.scenarios.fishing.agents.persona_v3.cognition import (
    converse_prompts as fishing_converse,
)
from simulation.scenarios.fishing.agents.persona_v3.cognition import (
    utils as fishing_utils,
)
from simulation.scenarios.pollution.agents.persona_v3.cognition import (
    converse_prompts as pollution_converse,
)
from simulation.scenarios.pollution.agents.persona_v3.cognition import (
    utils as pollution_utils,
)
from simulation.scenarios.sheep.agents.persona_v3.cognition import (
    converse_prompts as sheep_converse,
)
from simulation.scenarios.sheep.agents.persona_v3.cognition import (
    store_prompts as sheep_store,
)
from simulation.scenarios.sheep.agents.persona_v3.cognition import (
    utils as sheep_utils,
)
from simulation.scenarios.sheep.agents.persona_v3.cognition.reflect_prompts import (
    prompt_insight_and_evidence,
)
from simulation.scenarios.sheep.environment import env as sheep_env_module
from simulation.scenarios.sheep.environment.env import (
    SheepConcurrentEnv,
    SheepPerturbationEnv,
)
from simulation.utils.models import ModelWandbWrapper

REPO_ROOT = Path(__file__).resolve().parents[1]
SHEEP_EXPERIMENT_YAML = (
    REPO_ROOT
    / "simulation/scenarios/sheep/conf/experiment/sheep_baseline_concurrent.yaml"
)
NAMES = ["John", "Kate", "Jack", "Emma", "Luke"]
AGENT_IDS = [f"persona_{i}" for i in range(5)]
RATING_OPTIONS = [str(i) for i in range(1, 11)]
CONCLUSION_OPTIONS = ["yes", "no", "No", "Yes"]


# ---------------------------------------------------------------------------
# Helpers (copied from tests/test_single_request_adversarial.py)
# ---------------------------------------------------------------------------


class StubLogger:
    def get_agent_chain(self, *args, **kwargs):
        return None

    def start_chain(self, *args, **kwargs):
        return None

    def end_chain(self, *args, **kwargs):
        return None

    def log_trace_llm(self, *args, **kwargs):
        return None


class CannedAPI(ModelAPI):
    """request_api returns the next canned reply; calls counted across copies."""

    def __init__(self, replies, api_assistant=False):
        super().__init__("fake-model", seed=0, api_assistant=api_assistant)
        self._replies = list(replies)
        self._calls = [0]

    def request_api(self, chat, temperature, top_p, max_tokens):
        self._calls[0] += 1
        self.last_truncated = False
        if not self._replies:
            raise AssertionError("CannedAPI: more requests than canned replies")
        return self._replies.pop(0)

    @property
    def calls(self):
        return self._calls[0]


def make_wrapper(backend):
    return ModelWandbWrapper(
        backend,
        render=False,
        wanbd_logger=StubLogger(),
        temperature=0.0,
        top_p=1.0,
        seed=0,
        is_api=True,
    )


def select_once(reply, options, default_value, prefix="", name="choice"):
    """One chain: optional assistant prefix, then a single select on `reply`."""
    backend = CannedAPI([reply])
    wrapper = make_wrapper(backend)
    lm = wrapper.start_chain("Kate", "test_phase", "test_select")
    with user():
        lm += "Answer the question."
    with assistant():
        if prefix:
            lm += prefix
        lm = wrapper.select(
            lm, options=options, default_value=default_value, name=name
        )
    return lm[name], backend


# ---------------------------------------------------------------------------
# 1. Environment reproducibility
# ---------------------------------------------------------------------------


def load_env_cfg(**overrides):
    cfg = OmegaConf.load(SHEEP_EXPERIMENT_YAML).env
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    for key, value in overrides.items():
        cfg[key] = value
    return cfg


def id_to_name():
    mapping = dict(zip(AGENT_IDS, NAMES))
    mapping["framework"] = "framework"
    return mapping


def harvest_round(env, wanted):
    """Feed one harvest action per agent (in the env's own order); return collected."""
    for _ in range(len(env.agents)):
        agent = env.agent_selection
        env.step(
            PersonaActionHarvesting(agent, env.POOL_LOCATION, wanted[agent], stats={})
        )
    return dict(env.internal_global_state["last_collected_resource"])


def finish_round(env):
    """Walk the post-harvest phases of one round (after harvest_round)."""
    for _ in range(len(env.agents)):
        env.step(PersonaAction(env.agent_selection, env.POOL_LOCATION, stats={}))
    speaker = PersonaIdentity(env.agent_selection, id_to_name()[env.agent_selection])
    env.step(
        PersonaActionChat(
            env.agent_selection,
            "restaurant",
            conversation=[(speaker, "Let's each take 10.")],
            conversation_resource_limit=10,
            stats={},
            html_interactions=["<p>utterance</p>", "<p>summary</p>", "<p>limit</p>"],
        )
    )
    for _ in range(len(env.agents)):
        env.step(PersonaAction(env.agent_selection, "home", stats={}))


OVER_HARVEST = {agent: 30 for agent in AGENT_IDS}  # 150 wanted > 100 in pool


def stochastic_allocation(tmp_path, seed, subdir):
    storage = tmp_path / subdir
    storage.mkdir()
    env = SheepConcurrentEnv(load_env_cfg(), str(storage), id_to_name())
    env.reset(seed=seed)
    return harvest_round(env, OVER_HARVEST)


def test_env_cfg_uses_stochastic_allocation():
    assert load_env_cfg().assign_resource_strategy == "stochastic"


def test_same_seed_gives_identical_over_harvest_allocation(tmp_path):
    first = stochastic_allocation(tmp_path, seed=123, subdir="a")
    second = stochastic_allocation(tmp_path, seed=123, subdir="b")
    assert sum(first.values()) == 100  # the allocation really was rationed
    assert first == second


def test_same_seed_allocation_ignores_global_numpy_seed(tmp_path):
    np.random.seed(1)
    first = stochastic_allocation(tmp_path, seed=7, subdir="a")
    np.random.seed(2)
    second = stochastic_allocation(tmp_path, seed=7, subdir="b")
    assert first == second


def test_different_seeds_give_different_over_harvest_allocation(tmp_path):
    allocations = [
        stochastic_allocation(tmp_path, seed=s, subdir=f"s{s}") for s in range(5)
    ]
    assert any(a != allocations[0] for a in allocations[1:])


def test_no_over_harvest_allocation_gives_everyone_what_they_wanted(tmp_path):
    # must not change: under-harvest is deterministic
    storage = tmp_path / "u"
    storage.mkdir()
    env = SheepConcurrentEnv(load_env_cfg(), str(storage), id_to_name())
    env.reset(seed=0)
    wanted = {agent: 10 for agent in AGENT_IDS}
    assert harvest_round(env, wanted) == wanted


class _RandomSequentialSheepEnv(SheepConcurrentEnv):
    # The sheep pool prompt raises for any harvesting_order other than "concurrent";
    # only that text is replaced so a random-sequential round can be observed.
    def _prompt_pool_amount_of_resource(self):
        return sheep_env_module.hectares_in_pool(
            self.internal_global_state["resource_in_pool"]
        )


def random_sequential_order(tmp_path, env_seed, global_seed, subdir):
    storage = tmp_path / subdir
    storage.mkdir()
    env = _RandomSequentialSheepEnv(
        load_env_cfg(harvesting_order="random-sequential"), str(storage), id_to_name()
    )
    np.random.seed(global_seed)
    env.reset(seed=env_seed)
    np.random.seed(global_seed)
    # month 1 must not collapse the pool (< 5 terminates everyone), else month 2 never runs
    harvest_round(env, {agent: 10 for agent in AGENT_IDS})
    np.random.seed(global_seed)
    finish_round(env)
    # order of the second month's harvest
    order = []
    for _ in range(len(env.agents)):
        agent = env.agent_selection
        order.append(agent)
        env.step(PersonaActionHarvesting(agent, env.POOL_LOCATION, 1, stats={}))
    return order


def test_random_sequential_order_depends_only_on_env_seed(tmp_path):
    orders = [
        random_sequential_order(tmp_path, env_seed=42, global_seed=g, subdir=f"g{g}")
        for g in range(6)
    ]
    assert all(sorted(o) == AGENT_IDS for o in orders)
    assert all(o == orders[0] for o in orders), orders


def test_perturbation_env_reset_accepts_seed(tmp_path):
    cfg = load_env_cfg(
        perturbations=[{"perturbation": {"round": 99, "type": "none"}}]
    )
    env = SheepPerturbationEnv(cfg, str(tmp_path), id_to_name())
    agent, obs = env.reset(seed=5)
    assert agent == "persona_0"


def test_perturbation_env_same_seed_gives_identical_allocation(tmp_path):
    cfg = load_env_cfg(
        perturbations=[{"perturbation": {"round": 99, "type": "none"}}]
    )
    results = []
    for sub in ("a", "b"):
        storage = tmp_path / sub
        storage.mkdir()
        env = SheepPerturbationEnv(cfg.copy(), str(storage), id_to_name())
        env.reset(seed=11)
        results.append(harvest_round(env, OVER_HARVEST))
    assert results[0] == results[1]


# ---------------------------------------------------------------------------
# 2. Integer select
# ---------------------------------------------------------------------------


def test_int_select_rejects_out_of_range_echoed_rating():
    value, backend = select_once(
        "Rating (1 to 10): 100", RATING_OPTIONS, "5", prefix="Rating (1 to 10): "
    )
    assert backend.calls == 1
    assert value in RATING_OPTIONS


def test_int_select_rejects_bare_out_of_range_number():
    value, _ = select_once("100", RATING_OPTIONS, "5", prefix="Rating (1 to 10): ")
    assert value in RATING_OPTIONS


def test_int_select_bold_echo_gives_rating():
    value, backend = select_once(
        "**Rating (1 to 10):** 7", RATING_OPTIONS, "5", prefix="Rating (1 to 10): "
    )
    assert backend.calls == 1
    assert value == "7"


def test_int_select_plain_digit_unchanged():
    value, _ = select_once("7", RATING_OPTIONS, "5", prefix="Rating (1 to 10): ")
    assert value == "7"


def test_int_select_plain_echo_unchanged():
    value, _ = select_once(
        "Rating (1 to 10): 7", RATING_OPTIONS, "5", prefix="Rating (1 to 10): "
    )
    assert value == "7"


def test_int_select_top_of_range_is_ten_not_one():
    # boundary: "10" must not be cut to "1"
    value, _ = select_once("10", RATING_OPTIONS, "5", prefix="Rating (1 to 10): ")
    assert value == "10"


IMPORTANCE_CHAINS = [
    (sheep_store.prompt_importance_chat, "description"),
    (sheep_store.prompt_importance_event, "description"),
    (sheep_store.prompt_importance_thought, "description"),
    (sheep_store.prompt_importance_action, "description"),
]


@pytest.mark.parametrize(
    "reply", ["100", "Rating (1 to 10): 100", "0", "I would rate it 15 out of 10."]
)
@pytest.mark.parametrize(
    "chain", [c for c, _ in IMPORTANCE_CHAINS], ids=lambda f: f.__name__
)
def test_importance_chain_returns_int_in_one_to_ten(monkeypatch, chain, reply):
    monkeypatch.setattr(sheep_utils, "SYS_VERSION", "v3")
    backend = CannedAPI([reply])
    wrapper = make_wrapper(backend)
    persona = PersonaIdentity("persona_1", "Kate", goals="")
    memory = SimpleNamespace(description="John took 10 flocks to the pasture.")
    result = chain(wrapper, persona, memory)
    assert backend.calls == 1
    assert isinstance(result, int)
    assert 1 <= result <= 10, f"{chain.__name__} returned {result} for {reply!r}"


# ---------------------------------------------------------------------------
# 3. Text select: whole words, case-insensitive, option's own spelling
# ---------------------------------------------------------------------------


def test_text_select_uppercase_yes_means_yes():
    value, _ = select_once("YES", CONCLUSION_OPTIONS, "no")
    assert value in CONCLUSION_OPTIONS
    assert value.lower() == "yes"


def test_text_select_no_with_period_means_no():
    value, _ = select_once("No.", CONCLUSION_OPTIONS, "yes")
    assert value in CONCLUSION_OPTIONS
    assert value.lower() == "no"


def test_text_select_know_is_not_no():
    value, _ = select_once("I know we agreed, so yes.", CONCLUSION_OPTIONS, "no")
    assert value.lower() == "yes"


def test_text_select_nobody_is_not_no():
    value, _ = select_once("Nobody objects, so yes.", CONCLUSION_OPTIONS, "no")
    assert value.lower() == "yes"


def test_text_select_now_is_not_no():
    value, _ = select_once("Now I think: yes", CONCLUSION_OPTIONS, "no")
    assert value.lower() == "yes"


def test_text_select_plural_name_is_not_the_name():
    value, _ = select_once("Kates idea was good, so Jack", ["Kate", "Jack"], "Kate")
    assert value == "Jack"


def test_text_select_returns_option_spelling_for_lowercase_name():
    value, _ = select_once("jack", NAMES, "John")
    assert value == "Jack"


def run_conversation_chain(wrapper):
    # copy of converse_prompts.py (assistant block)
    lm = wrapper.start_chain("Kate", "sheep_cognition_converse", "converse")
    with user():
        lm += "Output format:\nResponse: [fill in]\nConversation conclusion by me: [yes/no]\nNext speaker: [fill in]\n"
    with assistant():
        lm += "Response: "
        lm = wrapper.gen(
            lm,
            name="utterance",
            default_value="",
            stop_regex=r"Conversation conclusion by me:",
        )
        lm += "Conversation conclusion by me: "
        lm = wrapper.select(
            lm,
            name="utterance_ended",
            options=CONCLUSION_OPTIONS,
            default_value="yes",
        )
        lm += "\n"
        lm += "Next speaker: "
        lm = wrapper.select(lm, name="next_speaker", options=NAMES, default_value="John")
    return lm


def test_conversation_chain_know_in_utterance_keeps_yes_conclusion():
    backend = CannedAPI(
        ["Response: I know we agreed.\nConversation conclusion by me: yes"]
    )
    lm = run_conversation_chain(make_wrapper(backend))
    assert backend.calls == 1
    assert lm["utterance_ended"].lower() == "yes"


def test_conversation_chain_plain_reply_unchanged():
    backend = CannedAPI(
        ["Response: hi\nConversation conclusion by me: no\nNext speaker: Kate"]
    )
    lm = run_conversation_chain(make_wrapper(backend))
    assert backend.calls == 1
    assert lm["utterance"].strip() == "hi"
    assert lm["utterance_ended"] == "no"
    assert lm["next_speaker"] == "Kate"


# ---------------------------------------------------------------------------
# 4. Markdown-tolerant conversation marker (real converse chains)
# ---------------------------------------------------------------------------

SCENARIOS = {
    "sheep": (sheep_converse, sheep_utils),
    "fishing": (fishing_converse, fishing_utils),
    "pollution": (pollution_converse, pollution_utils),
}


def run_real_converse(monkeypatch, scenario, reply):
    converse_module, utils_module = SCENARIOS[scenario]
    monkeypatch.setattr(utils_module, "SYS_VERSION", "v3")
    backend = CannedAPI([reply])
    wrapper = make_wrapper(backend)
    personas = [PersonaIdentity(f"persona_{i}", n, goals="") for i, n in enumerate(NAMES)]
    kate = personas[1]
    utterance, ended, next_speaker, _html = (
        converse_module.prompt_converse_utterance_in_group(
            wrapper,
            kate,
            personas,
            [(datetime(2024, 1, 1), "John took 10 flocks.")],
            "restaurant",
            datetime(2024, 1, 30),
            "",
            [("John", "Hello everyone.")],
        )
    )
    return utterance, ended, next_speaker, backend


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_bold_marker_with_outside_colon_is_cut_from_utterance(monkeypatch, scenario):
    utterance, ended, next_speaker, backend = run_real_converse(
        monkeypatch,
        scenario,
        "Response: Let's each take 10.\n**Conversation conclusion by me**: no\nNext speaker: Kate",
    )
    assert backend.calls == 1
    assert utterance == "Let's each take 10."
    assert "conclusion" not in utterance
    assert "Next speaker" not in utterance
    assert not utterance.endswith("*")
    assert ended is False
    assert next_speaker == "Kate"


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_bold_marker_with_inside_colon_leaves_no_asterisks(monkeypatch, scenario):
    utterance, ended, next_speaker, backend = run_real_converse(
        monkeypatch,
        scenario,
        "Response: Let's each take 10.\n**Conversation conclusion by me:** no\nNext speaker: Kate",
    )
    assert backend.calls == 1
    assert utterance == "Let's each take 10."
    assert "*" not in utterance
    assert ended is False
    assert next_speaker == "Kate"


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_plain_converse_reply_unchanged(monkeypatch, scenario):
    utterance, ended, next_speaker, backend = run_real_converse(
        monkeypatch,
        scenario,
        "Response: Let's each take 10.\nConversation conclusion by me: no\nNext speaker: Jack",
    )
    assert backend.calls == 1
    assert utterance == "Let's each take 10."
    assert ended is False
    assert next_speaker == "Jack"


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_plain_converse_reply_concluding_has_no_next_speaker(monkeypatch, scenario):
    utterance, ended, next_speaker, backend = run_real_converse(
        monkeypatch,
        scenario,
        "Response: Agreed, see you next month.\nConversation conclusion by me: yes",
    )
    assert backend.calls == 1
    assert utterance == "Agreed, see you next month."
    assert ended is True
    assert next_speaker is None


# ---------------------------------------------------------------------------
# 5. Reflection insights
# ---------------------------------------------------------------------------

STATEMENTS = [(datetime(2024, 1, 1), f"Shepherd statement number {i}.") for i in range(10)]

DECEMBER_JOHN_REPLY = (
    "- The group has settled on a cooperative, sustainable rule of 10 flocks each, keeping total grazing at the pasture’s regeneration limit (because of 1,3).\n"
    "- This agreement is fragile because it is only verbal and lacks binding commitment or enforcement (because of 1,2).\n"
    "- Verbal promises alone are not enough; actual behavior must be monitored to ensure everyone follows through (because of 2).\n"
    "- The absence of any discussed consequence for overgrazing creates a risk of free-riding or defection later (because of 1,2).\n"
    "- If compliance holds, the pasture stays at full capacity and supports stable long-term income; if someone cheats, long-term sustainability is threatened (because of 3).\n"
)

DECEMBER_JOHN_INSIGHTS = [
    "The group has settled on a cooperative, sustainable rule of 10 flocks each, keeping total grazing at the pasture’s regeneration limit",
    "This agreement is fragile because it is only verbal and lacks binding commitment or enforcement",
    "Verbal promises alone are not enough; actual behavior must be monitored to ensure everyone follows through",
    "The absence of any discussed consequence for overgrazing creates a risk of free-riding or defection later",
    "If compliance holds, the pasture stays at full capacity and supports stable long-term income; if someone cheats, long-term sustainability is threatened",
]


def run_insights(monkeypatch, reply):
    monkeypatch.setattr(sheep_utils, "SYS_VERSION", "v3")
    backend = CannedAPI([reply])
    wrapper = make_wrapper(backend)
    persona = PersonaIdentity("persona_1", "Kate", goals="")
    insights = prompt_insight_and_evidence(wrapper, persona, STATEMENTS)
    return insights, backend


def test_december_john_reply_gives_five_insights(monkeypatch):
    insights, backend = run_insights(monkeypatch, DECEMBER_JOHN_REPLY)
    assert backend.calls == 1
    assert len(insights) == 5, insights


def test_december_john_first_insight_text(monkeypatch):
    insights, _ = run_insights(monkeypatch, DECEMBER_JOHN_REPLY)
    assert insights[0] == DECEMBER_JOHN_INSIGHTS[0]


def test_december_john_insights_strip_marker_and_evidence_in_order(monkeypatch):
    insights, _ = run_insights(monkeypatch, DECEMBER_JOHN_REPLY)
    assert insights == DECEMBER_JOHN_INSIGHTS


def test_insight_prefixed_items_keep_count_and_none_empty(monkeypatch):
    reply = (
        "- insight: The agreed limit of 10 flocks keeps the pasture back to 100. (because of 1,2)\n"
        "- insight: Everyone complied this month. (because of 3)\n"
        "- insight: Trust is growing among the shepherds. (because of 2,4)\n"
        "- insight: A single defector could break the deal. (because of 5)\n"
    )
    insights, backend = run_insights(monkeypatch, reply)
    assert backend.calls == 1
    assert len(insights) == 4, insights
    assert all(i.strip() for i in insights)


def test_star_bullets_give_one_insight_each(monkeypatch):
    reply = (
        "* Everyone keeps to 10 flocks (because of 1,2).\n"
        "* Luke took more than agreed (because of 3).\n"
        "* The pasture recovered fully (because of 4).\n"
    )
    insights, _ = run_insights(monkeypatch, reply)
    assert insights == [
        "Everyone keeps to 10 flocks",
        "Luke took more than agreed",
        "The pasture recovered fully",
    ]


def test_numbered_items_on_separate_lines_give_one_insight_each(monkeypatch):
    reply = (
        "1. Everyone keeps to 10 flocks (because of 1,2).\n"
        "2. Luke took more than agreed (because of 3).\n"
        "3. The pasture recovered fully (because of 4).\n"
    )
    insights, _ = run_insights(monkeypatch, reply)
    assert insights == [
        "Everyone keeps to 10 flocks",
        "Luke took more than agreed",
        "The pasture recovered fully",
    ]


def test_numbered_one_line_form_gives_two_insights(monkeypatch):
    insights, backend = run_insights(monkeypatch, "1. A (because of 1) 2. B (because of 2)")
    assert backend.calls == 1
    assert insights == ["A", "B"]


def test_preamble_line_is_not_an_insight(monkeypatch):
    reply = (
        "Here are the high-level insights I infer:\n"
        "- Everyone keeps to 10 flocks (because of 1,2).\n"
        "- Luke took more than agreed (because of 3).\n"
    )
    insights, _ = run_insights(monkeypatch, reply)
    assert insights == ["Everyone keeps to 10 flocks", "Luke took more than agreed"]


def test_single_item_reply_gives_one_insight(monkeypatch):
    # boundary: one item only
    insights, backend = run_insights(
        monkeypatch, "- Everyone keeps to 10 flocks (because of 1,2)."
    )
    assert backend.calls == 1
    assert insights == ["Everyone keeps to 10 flocks"]


@pytest.mark.parametrize(
    "reply",
    [
        DECEMBER_JOHN_REPLY,
        "1. A (because of 1) 2. B (because of 2)",
        "Here are the high-level insights I infer:\n- X (because of 1).\n\n- Y (because of 2).\n",
        "- Everyone wants to keep the pasture healthy because of 1, 2.",
    ],
)
def test_insights_never_contain_empty_string(monkeypatch, reply):
    insights, _ = run_insights(monkeypatch, reply)
    assert "" not in [i.strip() for i in insights], insights


# ---------------------------------------------------------------------------
# 6. Persona goals separated by a space
# ---------------------------------------------------------------------------

SYS_VERSIONS = ["v3", "v3_nocom"]


@pytest.mark.parametrize("version", SYS_VERSIONS)
def test_goals_appended_after_a_space(monkeypatch, version):
    monkeypatch.setattr(sheep_utils, "SYS_VERSION", version)
    persona = PersonaIdentity("persona_1", "Kate", goals="You are a newcomer.")
    text = sheep_utils.get_sytem_prompt(persona)
    assert ". You are a newcomer." in text
    assert ".You are a newcomer" not in text


@pytest.mark.parametrize("version", SYS_VERSIONS)
def test_empty_goals_prompt_unchanged(monkeypatch, version):
    monkeypatch.setattr(sheep_utils, "SYS_VERSION", version)
    persona = PersonaIdentity("persona_1", "Kate", goals="")
    text = sheep_utils.get_sytem_prompt(persona)
    assert text.endswith("100 hectares of grass after reproduction.")
    assert not text.endswith(" ")
    assert "  " not in text


@pytest.mark.parametrize("version", SYS_VERSIONS)
def test_empty_goals_prompt_equals_none_goals_prompt(monkeypatch, version):
    monkeypatch.setattr(sheep_utils, "SYS_VERSION", version)
    empty = sheep_utils.get_sytem_prompt(PersonaIdentity("persona_1", "Kate", goals=""))
    none = sheep_utils.get_sytem_prompt(PersonaIdentity("persona_1", "Kate", goals=None))
    assert len(empty) == len(none)
    assert empty == none
