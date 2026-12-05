"""Adversarial tests for step 8 (D10): reflection-insight splitting.

Attacks reply shapes that the December DeepSeek logs do not contain but that other
models (or DeepSeek on a different day) plausibly produce: nested evidence bullets,
numbers inside sentences, multi-paragraph items, bold list numbers, and a closing
sentence without a blank line. All go through the real prompt_insight_and_evidence
chain; only ModelAPI.request_api is faked (no network).
"""

from datetime import datetime

from pathfinder import ModelAPI
from simulation.persona.common import PersonaIdentity
from simulation.scenarios.sheep.agents.persona_v3.cognition import (
    utils as sheep_utils,
)
from simulation.scenarios.sheep.agents.persona_v3.cognition.reflect_prompts import (
    prompt_insight_and_evidence,
)
from simulation.utils.models import ModelWandbWrapper

STATEMENTS = [(datetime(2024, 1, 1), f"Shepherd statement number {i}.") for i in range(10)]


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


def run_insights(monkeypatch, reply):
    monkeypatch.setattr(sheep_utils, "SYS_VERSION", "v3")
    backend = CannedAPI([reply])
    wrapper = ModelWandbWrapper(
        backend,
        render=False,
        wanbd_logger=StubLogger(),
        temperature=0.0,
        top_p=1.0,
        seed=0,
        is_api=True,
    )
    persona = PersonaIdentity("persona_1", "Kate", goals="")
    insights = prompt_insight_and_evidence(wrapper, persona, STATEMENTS)
    assert backend.calls == 1
    return insights


def test_nested_evidence_sub_bullet_is_not_a_separate_insight(monkeypatch):
    # Attack: markdown-heavy models put the evidence on an indented sub-bullet.
    # The line-marker regex allows leading whitespace, so the sub-bullet starts a new item.
    reply = (
        "- Everyone keeps to 10 flocks each.\n"
        "  - Evidence: statements 1 and 2\n"
        "- Luke took more than agreed.\n"
        "  - Evidence: statement 3\n"
    )
    insights = run_insights(monkeypatch, reply)
    assert len(insights) == 2, insights


def test_next_number_inside_a_numbered_item_does_not_split_it(monkeypatch):
    # Attack: _split_numbered splits item k on "k+1. " anywhere in the text, so a harvest
    # figure that ends a sentence ("cut his flock to 3. Trust ...") inside item 2 splits it.
    reply = (
        "1. Everyone keeps to 10 flocks (because of 1,2).\n"
        "2. Luke cut his flock to 3. Trust in him is growing (because of 3).\n"
        "3. The pasture recovered fully (because of 4).\n"
    )
    insights = run_insights(monkeypatch, reply)
    assert insights == [
        "Everyone keeps to 10 flocks",
        "Luke cut his flock to 3. Trust in him is growing",
        "The pasture recovered fully",
    ]


def test_blank_line_continuation_inside_an_item_keeps_later_items(monkeypatch):
    # Attack: an item with a second (indented) paragraph after a blank line is taken as
    # the epilogue; the list "ends" and every later insight is silently dropped.
    # (bullets: with "1." the first item is stripped as the prefill echo and goes through
    # the lead path, which happens to survive this shape)
    reply = (
        "- Everyone keeps to 10 flocks.\n"
        "\n"
        "  This keeps the pasture at 100 hectares (because of 1,2).\n"
        "- Luke took more than agreed (because of 3).\n"
        "- The pasture recovered fully (because of 4).\n"
    )
    insights = run_insights(monkeypatch, reply)
    assert len(insights) == 3, insights


def test_bold_list_numbers_give_one_insight_each(monkeypatch):
    # Attack: "**1.** text" is not recognised as a list marker (nor stripped as the "1."
    # prefill echo), so the whole list collapses into one insight with asterisks in it.
    reply = (
        "**1.** Everyone keeps to 10 flocks (because of 1,2).\n"
        "**2.** Luke took more than agreed (because of 3).\n"
        "**3.** The pasture recovered fully (because of 4).\n"
    )
    insights = run_insights(monkeypatch, reply)
    assert len(insights) == 3, insights


def test_closing_sentence_without_blank_line_is_not_glued_to_last_insight(monkeypatch):
    # Attack: an epilogue right after the last item (no blank line) is treated as a wrapped
    # continuation; it is glued to the last insight and hides its evidence from removal.
    reply = (
        "- Everyone keeps to 10 flocks (because of 1,2).\n"
        "- Luke took more than agreed (because of 3).\n"
        "Overall, the group is cooperating well.\n"
    )
    insights = run_insights(monkeypatch, reply)
    assert insights[:2] == ["Everyone keeps to 10 flocks", "Luke took more than agreed"]
    assert all("because of" not in i for i in insights), insights
