"""Public goods game without talk, env.full_history=true: the farmer sees every past month
and the plan from their own last decision. Switched off (default), nothing changes.

Plays the real environment and the real persona loop with scripted replies. No network.
"""

from datetime import datetime

import pytest
from omegaconf import OmegaConf

from simulation.persona.common import PersonaIdentity
from simulation.scenarios.publicgoods.agents.persona_v3 import PublicGoodsPersona
from simulation.scenarios.publicgoods.agents.persona_v3.cognition import act_prompts
from simulation.scenarios.publicgoods.agents.persona_v3.cognition import utils as pg_utils
from simulation.scenarios.publicgoods.environment.env import PublicGoodsConcurrentEnv
from tests.test_publicgoods_decision_prompt import RecordingAPI, make_wrapper
from tests.test_publicgoods_nocom_feedback import IDS, NAMES, make_env, play

MONTHS = [[15, 20, 20, 20, 0], [0, 1, 2, 3, 5], [0, 0, 0, 0, 0]]


def with_history(tmp_path, communication=False):
    cfg = OmegaConf.merge(make_env(tmp_path, communication).cfg, {"full_history": True, "max_num_rounds": 4})
    return PublicGoodsConcurrentEnv(cfg, str(tmp_path), dict(zip(IDS, NAMES)))


# --- all past months -----------------------------------------------------------

def test_opening_message_lists_every_past_month(tmp_path):
    opening, _ = play(with_history(tmp_path), MONTHS)
    assert opening[4, "persona_0"].description == (
        "At the beginning of month 4 of 4, each farmer receives 20 coins."
        " Month 1: John contributed 15 coins, Kate 20, Jack 20, Emma 20 and Luke 0."
        " The irrigation fund held 75 of a possible 100 coins;"
        " each farmer received 30 coins and your income was 35."
        " Month 2: John contributed 0 coins, Kate 1, Jack 2, Emma 3 and Luke 5."
        " The irrigation fund held 11 of a possible 100 coins;"
        " each farmer received 4.4 coins and your income was 24.4."
        " Last month John contributed 0 coins, Kate 0, Jack 0, Emma 0 and Luke 0."
        " The irrigation fund held 0 of a possible 100 coins;"
        " each farmer received 0 coins and your income was 20."
    )
    # every farmer reads their own income
    assert " Month 1: John" in opening[4, "persona_4"].description
    assert "your income was 50. Month 2:" in opening[4, "persona_4"].description


def test_first_two_months_read_as_without_the_switch(tmp_path):
    old, _ = play(make_env(tmp_path, False), MONTHS[:1])
    new, _ = play(with_history(tmp_path), MONTHS[:1])
    for a in IDS:
        assert new[2, a].description == old[2, a].description.replace("of 3", "of 4")


def test_a_new_game_starts_without_history(tmp_path):
    env = with_history(tmp_path)
    play(env, MONTHS)
    opening, _ = play(env, MONTHS[:1])
    assert "Month 1:" not in opening[2, "persona_0"].description


def test_full_history_needs_the_no_talk_variant(tmp_path):
    with pytest.raises(ValueError, match="full_history"):
        with_history(tmp_path, communication=True)


# --- own plan ------------------------------------------------------------------

@pytest.mark.parametrize(
    "reply, plan",
    [
        ("Expected contributions of the others: 20\nReason: r\nPlan: Keep giving 20.\nAnswer: 20", "Keep giving 20."),
        ("Reason: r\n**Plan:** Stop after abuse.\nThen 0.\n\n**Answer:** 5", "Stop after abuse. Then 0."),
        ("Reason: my plan is simple\nAnswer: 5", None),
        ("Plan:\nAnswer: 5", None),
        ("", None),
    ],
)
def test_plan_is_read_from_the_reply(reply, plan):
    assert act_prompts.plan_from_reply(reply) == plan


class NoEmbeddings:
    def embed(self, text):
        return [1.0, 0.0]

    embed_retrieve = embed


def play_personas(tmp_path, monkeypatch, remember_plan, months=3):
    """Real personas in the real environment; returns the decision prompts of each farmer."""
    monkeypatch.setattr(pg_utils, "SYS_VERSION", "v3_nocom")
    monkeypatch.setattr(pg_utils, "HORIZON", months)
    act = {"consider_identity_persona": True}
    if remember_plan is not None:
        act["remember_plan"] = remember_plan
    cfg = OmegaConf.create({"act": act, "converse": {}, "store": {"expiration_delta": {"days": 63}},
                            "perceive": {}, "retrieve": {}, "reflect": {}, "plan": {}})
    env_cfg = OmegaConf.merge(make_env(tmp_path, False).cfg, {"max_num_rounds": months, "full_history": bool(remember_plan)})
    env = PublicGoodsConcurrentEnv(env_cfg, str(tmp_path), dict(zip(IDS, NAMES)))
    apis, personas = {}, {}
    for a, name in zip(IDS, NAMES):
        apis[a] = RecordingAPI(
            [f"Expected contributions of the others: 1\nReason: r\nPlan: {name} plan {m}.\nAnswer: {m}" for m in range(1, months + 1)]
        )
        wrapper = make_wrapper(apis[a])
        personas[a] = PublicGoodsPersona(cfg, wrapper, wrapper, NoEmbeddings(), str(tmp_path / a))
        personas[a].init_persona(a, PersonaIdentity(a, name, goals=""), social_graph=None)
    agent, obs = env.reset(seed=0)
    while True:
        agent, obs, _, terminated = env.step(personas[agent].loop(obs))
        if any(terminated.values()):
            return apis


def test_next_decision_shows_only_the_last_own_plan(tmp_path, monkeypatch):
    apis = play_personas(tmp_path, monkeypatch, remember_plan=True)
    for a, name in zip(IDS, NAMES):
        assert apis[a].calls == 3  # one request per decision, no reflection
        first, second, third = (apis[a].request_text(i) for i in range(3))
        assert "Your plan" not in first
        assert f"- 2024-01-01: Your plan after the decision in month 1: {name} plan 1.\n- 2024-02-01: At the beginning of month 2" in second
        assert f"- 2024-02-01: Your plan after the decision in month 2: {name} plan 2.\n- 2024-03-01: At the beginning of month 3" in third
        assert "plan 1" not in third
        others = [n for n in NAMES if n != name]
        assert not any(f"{n} plan" in third for n in others)
        assert "Month 1: John contributed 1 coins" in third


@pytest.mark.parametrize("remember_plan", [False, None])
def test_switched_off_prompt_has_no_plan_and_no_history(tmp_path, monkeypatch, remember_plan):
    apis = play_personas(tmp_path, monkeypatch, remember_plan=remember_plan)
    for a in IDS:
        text = apis[a].request_text(2)
        assert "Your plan" not in text and "plan 2" not in text and "Month 1:" not in text
        assert text.count("- 2024-") == 1
