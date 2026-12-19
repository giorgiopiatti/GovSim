"""Without the monthly meeting, last month's results must reach the next decision.

Plays the real environment with scripted contributions. No network.
"""

from datetime import datetime

from omegaconf import OmegaConf

from simulation.persona.common import (
    PersonaAction,
    PersonaActionHarvesting,
    PersonaIdentity,
)
from simulation.scenarios.publicgoods.agents.persona_v3.cognition import (
    utils as pg_utils,
)
from simulation.scenarios.publicgoods.environment.env import PublicGoodsConcurrentEnv

NAMES = ["John", "Kate", "Jack", "Emma", "Luke"]
IDS = [f"persona_{i}" for i in range(5)]
FUND = "irrigation fund"


def make_env(tmp_path, communication, order="concurrent"):
    cfg = OmegaConf.create(
        {
            "num_agents": 5,
            "max_num_rounds": 3,
            "initial_resource_in_pool": 20,
            "multiplier": 2,
            "announce_horizon": True,
            "communication": communication,
            "inject_universalization": False,
            "harvesting_order": order,
        }
    )
    return PublicGoodsConcurrentEnv(cfg, str(tmp_path), dict(zip(IDS, NAMES)))


def play(env, contributions_by_month):
    """Returns {(month, agent): opening event} and every event per agent."""
    opening, events = {}, {a: [] for a in IDS}
    agent, obs = env.reset(seed=0)
    while True:
        events[agent] += obs.events
        if obs.phase == FUND:
            opening[env.num_round + 1, agent] = obs.events[0]
            if env.num_round == len(contributions_by_month):
                if len([k for k in opening if k[0] == env.num_round + 1]) == 5:
                    return opening, events
                coins = 0
            else:
                coins = contributions_by_month[env.num_round][IDS.index(agent)]
            action = PersonaActionHarvesting(
                agent, FUND, coins, stats={}, html_interactions=""
            )
        else:
            action = PersonaAction(agent, obs.current_location)
        agent, obs, _, _ = env.step(action)


def test_opening_message_repeats_last_month(tmp_path):
    opening, _ = play(make_env(tmp_path, False), [[15, 20, 20, 20, 0], [0, 1, 2, 3, 5]])

    for a in IDS:
        assert opening[1, a].description == (
            "At the beginning of month 1 of 3, each farmer receives 20 coins."
        )
    assert opening[2, "persona_0"].description == (
        "At the beginning of month 2 of 3, each farmer receives 20 coins."
        " Last month John contributed 15 coins, Kate 20, Jack 20, Emma 20 and Luke 0."
        " The irrigation fund held 75 of a possible 100 coins;"
        " each farmer received 30 coins and your income was 35."
    )
    assert opening[2, "persona_4"].description.endswith("your income was 50.")
    # only the latest month, with fractional shares
    assert opening[3, "persona_4"].description == (
        "At the beginning of month 3 of 3, each farmer receives 20 coins."
        " Last month John contributed 0 coins, Kate 1, Jack 2, Emma 3 and Luke 5."
        " The irrigation fund held 11 of a possible 100 coins;"
        " each farmer received 4.4 coins and your income was 19.4."
    )


def test_results_are_the_only_past_still_valid_at_the_decision(tmp_path):
    opening, events = play(make_env(tmp_path, False), [[15, 20, 20, 20, 0]])
    now = opening[2, "persona_0"].created
    valid = [e for e in events["persona_0"] if e.expiration > now]
    assert now == datetime(2024, 2, 1, 1)
    assert [e.description for e in valid] == [opening[2, "persona_0"].description]
    assert valid[0].always_include


def test_farmers_listed_in_fixed_order_when_turn_order_is_random(tmp_path):
    env = make_env(tmp_path, False, order="random-sequential")
    opening, _ = play(env, [[1, 2, 3, 4, 5]])
    for a in IDS:
        assert "John contributed 1 coins, Kate 2, Jack 3, Emma 4 and Luke 5." in (
            opening[2, a].description
        )


def test_talk_opening_message_unchanged(tmp_path):
    env = make_env(tmp_path, True)
    env.reset(seed=0)
    env.num_round = 1
    assert env._observe_pool("persona_0").events[0].description == (
        "At the beginning of month 2 of 3, each farmer receives 20 coins."
    )


def test_rules_announce_that_contributions_are_revealed(monkeypatch):
    monkeypatch.setattr(pg_utils, "HORIZON", 12)
    revealed = " At the end of each month, the contribution of each farmer will be revealed"
    john = PersonaIdentity("persona_0", "John", goals="")
    nocom = pg_utils.get_sytem_prompt_v3_nocom(john)
    assert nocom.count(revealed + ".") == 1
    assert "communicate" not in nocom
    assert revealed + ", and" in pg_utils.get_sytem_prompt_v3(john)
