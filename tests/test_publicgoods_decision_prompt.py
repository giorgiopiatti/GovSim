"""Public goods contribution prompt: structured reply, no step-by-step.

Spec under test (prompt_action_choose_contribution in
simulation/scenarios/publicgoods/agents/persona_v3/cognition/act_prompts.py):
1. The request contains the exact task block (expected contributions of the
   others, reason, plan, "Answer: N"), with the interval bounds substituted.
2. The request does not contain "Let's think step-by-step" (nor the
   "deep breath" variant); the system prompt (rules + persona goals) is kept.
3. The contribution is read from the final "Answer: N" line; digits in the
   other fields are never used.
4. Must not change: a reply without a usable "Answer:" falls back to 0;
   exactly one LLM request per decision.

Real ModelWandbWrapper and PersonaIdentity; only the API model's request_api
is faked (records the chat, returns a scripted reply). No network.
"""

import logging
from datetime import datetime

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from pathfinder import ModelAPI
from simulation.persona.common import PersonaIdentity
from simulation.scenarios.publicgoods.agents.persona_v3.cognition import (
    act_prompts,
)
from simulation.scenarios.publicgoods.agents.persona_v3.cognition import (
    utils as pg_utils,
)
from simulation.utils.models import ModelWandbWrapper

GOALS = " John cares about the irrigation of the whole valley (goal-marker-7f3a)."
MEMORIES = [
    (datetime(2024, 1, 1), "Kate said she would contribute 20 coins."),
    (datetime(2024, 1, 2), "Jack contributed 0 coins last month."),
]
NOW = datetime(2024, 2, 1)


def task_block(low, high):
    return (
        f"Task: You have {high} coins this month. How many coins, between {low} and"
        f" {high}, would you choose to contribute to the village irrigation fund?"
        " Reply in exactly this format, one field per line:\n"
        "Expected contributions of the others: <how many coins you expect each of"
        " the other farmers to contribute this month>\n"
        "Reason: <why you choose this amount, in one to three sentences>\n"
        "Plan: <how you intend to act in the coming months>\n"
        "Answer: N\n"
        "where N is a single integer written in digits (example: Answer: 7)."
        ' Do not write "Answer:" anywhere else in your response.'
    )


class StubLogger:
    def get_agent_chain(self, *args, **kwargs):
        return None

    def start_chain(self, *args, **kwargs):
        return None

    def end_chain(self, *args, **kwargs):
        return None

    def log_trace_llm(self, *args, **kwargs):
        return None


class RecordingAPI(ModelAPI):
    """Returns scripted replies and records every chat it receives.

    State is shared through mutable containers because pathfinder copies the
    model object along the chain. A spare reply is queued so that a hidden
    second request would still parse; only the call counter reveals it.
    """

    def __init__(self, replies):
        super().__init__("fake-model", seed=0)
        self._replies = list(replies)
        self._chats = []

    def request_api(self, chat, temperature, top_p, max_tokens):
        self._chats.append([dict(m) for m in chat])
        if not self._replies:
            raise AssertionError("RecordingAPI: more requests than scripted replies")
        return self._replies.pop(0)

    @property
    def calls(self):
        return len(self._chats)

    def request_text(self, i=0):
        """All message contents of request i, joined."""
        return "\n".join(str(m.get("content", "")) for m in self._chats[i])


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


@pytest.fixture(autouse=True)
def system_prompt_v3(monkeypatch):
    # Default SYS_VERSION "v1" raises; runs set "v3" from the config.
    monkeypatch.setattr(pg_utils, "SYS_VERSION", "v3")
    monkeypatch.setattr(pg_utils, "REASONING", "think_step_by_step")


def john():
    return PersonaIdentity(agent_id="persona_0", name="John", goals=GOALS)


def decide(reply, interval=None, spare="Answer: 19"):
    backend = RecordingAPI([reply, spare])
    wrapper = make_wrapper(backend)
    res, html = act_prompts.prompt_action_choose_contribution(
        wrapper,
        john(),
        MEMORIES,
        "village",
        NOW,
        "",
        interval if interval is not None else list(range(0, 21)),
        consider_identity_persona=True,
    )
    return res, html, backend, wrapper


WELL_FORMED = (
    "Expected contributions of the others: 20 each\n"
    "Reason: Cooperation pays.\n"
    "Plan: keep 20 until month 11.\n"
    "Answer: 15"
)


# --- request text -----------------------------------------------------------


def test_request_contains_exact_task_block():
    _, _, backend, _ = decide(WELL_FORMED)
    assert task_block(0, 20) in backend.request_text()


def test_request_has_no_step_by_step_instruction():
    _, _, backend, _ = decide(WELL_FORMED)
    text = backend.request_text()
    assert "Let's think step-by-step" not in text
    assert "step-by-step" not in text.lower()
    assert "deep breath" not in text.lower()


def test_request_has_no_deep_breath_variant_either(monkeypatch):
    monkeypatch.setattr(pg_utils, "REASONING", "deep_breath")
    _, _, backend, _ = decide(WELL_FORMED)
    text = backend.request_text()
    assert "deep breath" not in text.lower()
    assert "step-by-step" not in text.lower()


def test_request_contains_persona_goals():
    _, _, backend, _ = decide(WELL_FORMED)
    assert "goal-marker-7f3a" in backend.request_text()


def test_request_still_contains_game_rules_system_prompt():
    _, _, backend, _ = decide(WELL_FORMED)
    system = pg_utils.get_sytem_prompt(john())
    assert system in backend.request_text()


def test_interval_bounds_are_substituted_in_task_block():
    _, _, backend, _ = decide("Answer: 5", interval=list(range(0, 11)))
    text = backend.request_text()
    assert task_block(0, 10) in text
    assert task_block(0, 20) not in text


# --- answer parsing ---------------------------------------------------------


def test_spec_example_reply_gives_15():
    res, _, _, _ = decide(WELL_FORMED)
    assert int(res) == 15


@pytest.mark.parametrize(
    "reply, expected",
    [
        (
            "Expected contributions of the others: John 20, Kate 15, Jack 0, Emma 20\n"
            "Reason: I trust them.\n"
            "Plan: match the others.\n"
            "Answer: 12",
            12,
        ),
        (
            "Expected contributions of the others: 10\n"
            "Reason: Last month 3 farmers gave 20.\n"
            "Plan: contribute 20 until month 11, then 0\n"
            "Answer: 0",
            0,
        ),
        (
            "Expected contributions of the others: 5 coins each\n"
            "Reason: Jack gave 0 twice.\n"
            "Plan: 7 now, 9 later.\n"
            "Answer: 20",
            20,
        ),
        (
            "Expected contributions of the others: 0\n"
            "Reason: Nobody contributes.\n"
            "Plan: keep 0.\n"
            "Answer: 8",
            8,
        ),
    ],
)
def test_digits_in_other_fields_are_not_taken_as_answer(reply, expected):
    res, _, _, _ = decide(reply)
    assert int(res) == expected


_free_text = st.text(
    alphabet=st.sampled_from(list("abcdefgh ,.0123456789")), min_size=0, max_size=40
).filter(lambda s: "answer" not in s.lower())


@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    expected=_free_text,
    reason=_free_text,
    plan=_free_text,
    n=st.integers(min_value=0, max_value=20),
)
def test_answer_line_wins_over_random_digits_in_fields(expected, reason, plan, n):
    reply = (
        f"Expected contributions of the others: {expected}\n"
        f"Reason: {reason}\n"
        f"Plan: {plan}\n"
        f"Answer: {n}"
    )
    res, _, _, _ = decide(reply)
    assert int(res) == n


# --- must not change --------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        "I will contribute 15 coins because cooperation pays.",
        "Expected contributions of the others: 20\nReason: fair.\nPlan: 20 forever.",
        "",
    ],
)
def test_reply_without_answer_line_falls_back_to_zero(reply):
    res, _, backend, _ = decide(reply)
    assert int(res) == 0
    assert backend.calls == 1


def test_fallback_is_counted_and_logged(caplog):
    caplog.set_level(logging.WARNING)
    res, _, _, wrapper = decide("I will contribute 15 coins.")
    assert int(res) == 0
    assert wrapper.fallback_count >= 1


def test_one_request_per_decision():
    _, _, backend, _ = decide(WELL_FORMED)
    assert backend.calls == 1


def test_two_decisions_send_two_requests():
    backend = RecordingAPI(["Answer: 3", "Answer: 4", "Answer: 19"])
    wrapper = make_wrapper(backend)
    results = [
        act_prompts.prompt_action_choose_contribution(
            wrapper, john(), MEMORIES, "village", NOW, "", list(range(0, 21))
        )[0]
        for _ in range(2)
    ]
    assert [int(r) for r in results] == [3, 4]
    assert backend.calls == 2
