"""Adversarial tests for one-request-per-chain + markdown-tolerant markers.

Attacks runtime conditions not covered by tests/test_single_request_per_chain.py:
markdown in the assistant prefix that is stripped before parsing (DeepSeek/Claude use
api_assistant=False), a markdown marker that the gen stop regex misses, a reasoning
chain that runs several gens over one reply, and a chain whose first parse fails.
Only request_api is faked; no network.
"""

from datetime import datetime

from pathfinder import ModelAPI, assistant, user
from simulation.persona.common import PersonaIdentity
from simulation.scenarios.sheep.agents.persona_v3.cognition.reflect_prompts import (
    prompt_insight_and_evidence,
)
from simulation.scenarios.sheep.agents.persona_v3.cognition import (
    utils as sheep_cognition_utils,
)
from simulation.utils.models import ModelWandbWrapper

SPEAKERS = ["John", "Kate", "Jack", "Emma", "Luke"]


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
            stop_regex=r"[*_]*\s*Conversation conclusion by me\s*[*_]*\s*:",  # mirrors converse_prompts.py
        )
        lm += "Conversation conclusion by me: "
        lm = wrapper.select(
            lm,
            name="utterance_ended",
            options=["yes", "no", "No", "Yes"],
            default_value="yes",
        )
        lm += "\n"
        lm += "Next speaker: "
        lm = wrapper.select(
            lm, name="next_speaker", options=SPEAKERS, default_value="John"
        )
    return lm


def test_bold_response_prefix_is_not_left_in_utterance():
    # Attack: the "Response: " literal is added BEFORE the reply arrives, so it is
    # stripped with an exact (non-markdown-tolerant) regex. DeepSeek sees the
    # output format in the user prompt and often bolds the labels.
    backend = CannedAPI(
        ["**Response:** Let's each take 10.\nConversation conclusion by me: no\nNext speaker: Kate"]
    )
    wrapper = make_wrapper(backend)
    lm = run_conversation_chain(wrapper)
    assert backend.calls == 1
    assert lm["utterance"].strip() == "Let's each take 10."


def test_bold_conclusion_marker_with_plain_colon_does_not_leak_into_utterance():
    # Attack: "**Conversation conclusion by me**: no" is not matched by the gen stop
    # regex, so gen swallows the rest of the reply; the marker fallback rescues the
    # select, but the utterance shown to other agents carries the control lines.
    backend = CannedAPI(
        ["Response: Let's each take 10.\n**Conversation conclusion by me**: no\nNext speaker: Kate"]
    )
    wrapper = make_wrapper(backend)
    lm = run_conversation_chain(wrapper)
    assert backend.calls == 1
    assert lm["utterance_ended"] == "no"
    assert lm["next_speaker"] == "Kate"
    assert "Next speaker" not in lm["utterance"]
    assert "conclusion" not in lm["utterance"]


def test_insight_chain_without_parentheses_does_not_store_empty_insight(monkeypatch):
    # Attack: real reflect_prompts.prompt_insight_and_evidence runs several gens on one
    # reply. "because of 1, 2." hits the stop regex "2\." and ends the reply; the next
    # loop iteration now reads an exhausted reply and appends an empty insight.
    # sheep run.py sets SYS_VERSION at startup; the module default "v1" is invalid
    monkeypatch.setattr(sheep_cognition_utils, "SYS_VERSION", "v3")
    backend = CannedAPI(["1. Everyone wants to keep the pasture healthy because of 1, 2."])
    wrapper = make_wrapper(backend)
    persona = PersonaIdentity("persona_1", "Kate", goals="")
    statements = [
        (datetime(2024, 1, 1), "John took 10 flocks."),
        (datetime(2024, 1, 1), "Emma took 10 flocks."),
        (datetime(2024, 1, 1), "Luke took 12 flocks."),
    ]
    insights = prompt_insight_and_evidence(wrapper, persona, statements)
    assert backend.calls == 1
    assert "" not in insights, f"empty insight stored as memory: {insights!r}"


def test_bold_rating_prefix_does_not_turn_scale_digit_into_rating():
    # Attack: store_prompts rating chain. The "Rating (1 to 10): " literal is a
    # pre-reply prefix stripped only in its exact form; a bolded echo leaves "1"
    # from "(1 to 10)" as the first digit, which select(\d+) returns silently.
    backend = CannedAPI(["**Rating (1 to 10):** 7"])
    wrapper = make_wrapper(backend)
    lm = wrapper.start_chain("Kate", "cognition_retrieve", "prompt_importance_chat")
    with user():
        lm += "Rate the significance of the conversation on a scale from 1 to 10."
    with assistant():
        lm += "Rating (1 to 10): "
        lm = wrapper.select(
            lm,
            options=[str(i) for i in range(1, 11)],
            default_value="5",
            name="significance",
        )
    assert backend.calls == 1
    assert lm["significance"] == "7"


def test_chain_whose_first_select_fails_does_not_send_second_request():
    # Attack: on ParseError the wrapper reverts to previous_lm, the copy made BEFORE
    # the request; that copy has no reply, so the next op in the chain re-asks the API.
    backend = CannedAPI(["I cannot rate this.", "Rating: 9\nAnswer: 9"])
    wrapper = make_wrapper(backend)
    lm = wrapper.start_chain("Kate", "cognition_retrieve", "two_step")
    with user():
        lm += "Rate it, then give an answer."
    with assistant():
        lm += "Rating: "
        lm = wrapper.select(
            lm, options=[str(i) for i in range(1, 11)], default_value="5", name="r"
        )
        lm += "Answer: "
        lm = wrapper.find(lm, regex=r"\d+", default_value="-1", name="a")
    assert backend.calls == 1, "failed first parse caused a hidden second API request"
    assert lm["r"] == "5"
    assert lm["a"] == "-1"
