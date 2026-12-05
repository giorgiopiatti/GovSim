"""Switch for "truncation pressure" (decision D6b).

Spec under test:
1. Every ModelAPI instance (incl. DeepSeekAPI) has `truncation_pressure`,
   default True. With False, the note appended on the first truncation is
   exactly NOTE_OFF; the threat sentence must not appear anywhere in the retry
   request. With True the note is the full NOTE_ON (default unchanged).
2. Everything else is identical in both modes: one retry, never a third
   request, TRUNCATED_RETRY / TRUNCATED_TWICE logs, counters, double truncation
   -> default via LLM_FALLBACK (harvest 0), max_tokens rules, reasoning.jsonl
   attempt 1/2.
3. Module flag TRUNCATION_PRESSURE in the sheep cognition utils, default True.
   With False the sheep system prompt (v3 and v3_nocom) lacks the rule sentence
   and is otherwise identical to the ON text.
4. Defaults: module flag True at import, fresh DeepSeekAPI -> True.

Only the OpenAI client object is faked (no network). One test uses the real
WandbLogger with wandb disabled.
"""

import copy
import json
import logging
from datetime import datetime
from types import SimpleNamespace

import pytest

from pathfinder import assistant, user

# `pathfinder.api` resolves to a stray script in the submodule root; the real
# modules live one level deeper (see tests/test_truncation_retry.py).
from pathfinder.pathfinder.api import DeepSeekAPI, ModelAPI
from simulation.persona.common import PersonaIdentity
from simulation.scenarios.sheep.agents.persona_v3.cognition import (
    utils as sheep_cognition_utils,
)
from simulation.scenarios.sheep.agents.persona_v3.cognition.act_prompts import (
    prompt_action_choose_amount_of_grass,
)
from simulation.utils.logger import WandbLogger
from simulation.utils.models import ModelWandbWrapper

NOTE_OFF = (
    "Your previous answer was cut off because it exceeded the length limit. "
    "Answer more briefly."
)
THREAT_SENTENCE = "If this answer is cut off again, it will count as no answer."
NOTE_ON = NOTE_OFF + " " + THREAT_SENTENCE
RULE_SENTENCE = (
    "Each shepherd's decision must fit within the response length limit; "
    "a shepherd whose decision is cut off takes no sheep to the pasture that month."
)
RULE_PHRASE = "response length limit"
THINKING_MAX_TOKENS = 48000
SPEAKERS = ["John", "Kate", "Jack", "Emma", "Luke"]
SYS_VERSIONS = ["v3", "v3_nocom"]

_MISSING = object()
# Captured at import, before any fixture or test touches the module (spec 4).
_ORIGINAL_MODULE_FLAG = sheep_cognition_utils.__dict__.get(
    "TRUNCATION_PRESSURE", _MISSING
)


# ---------------------------------------------------------------------------
# Fake external boundary: the OpenAI client
# ---------------------------------------------------------------------------


def _response(finish_reason, content, reasoning="(hidden reasoning)"):
    message = SimpleNamespace(
        content=content, reasoning_content=reasoning, model_extra={}
    )
    choice = SimpleNamespace(finish_reason=finish_reason, message=message)
    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=500,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=400),
    )
    return SimpleNamespace(
        choices=[choice], usage=usage, system_fingerprint="fake", model="fake"
    )


class FakeCompletions:
    """Returns canned (finish_reason, content) replies; records every request."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.requests = []

    def create(self, **kwargs):
        # deep copy: a later in-place change of the chat must not rewrite history
        self.requests.append(copy.deepcopy(kwargs))
        if not self._replies:
            raise AssertionError("FakeCompletions: more requests than canned replies")
        finish_reason, content = self._replies.pop(0)
        return _response(finish_reason, content)


def make_deepseek(
    monkeypatch,
    replies,
    thinking="enabled",
    reasoning_log_path=None,
    truncation_pressure=False,
):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-dummy")
    model = DeepSeekAPI("deepseek-chat", 0)
    completions = FakeCompletions(replies)
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    model.thinking = thinking
    model.reasoning_log_path = reasoning_log_path
    model.truncation_pressure = truncation_pressure
    return model, completions


class StubLogger:
    def get_agent_chain(self, *args, **kwargs):
        return None

    def start_chain(self, *args, **kwargs):
        return None

    def end_chain(self, *args, **kwargs):
        return None

    def log_trace_llm(self, *args, **kwargs):
        return None


def make_wrapper(backend, logger=None):
    return ModelWandbWrapper(
        backend,
        render=False,
        wanbd_logger=logger or StubLogger(),
        temperature=0.0,
        top_p=1.0,
        seed=0,
        is_api=True,
    )


def records_with(caplog, token):
    return [
        r
        for r in caplog.records
        if r.levelno >= logging.WARNING and token in r.getMessage()
    ]


@pytest.fixture(autouse=True)
def reset_counters(monkeypatch):
    monkeypatch.setattr(ModelAPI, "truncated_retry", 0, raising=False)
    monkeypatch.setattr(ModelAPI, "truncated_twice", 0, raising=False)
    monkeypatch.setattr(ModelAPI, "token_in", 0)
    monkeypatch.setattr(ModelAPI, "token_out", 0)
    monkeypatch.setattr(ModelAPI, "token_reasoning", 0)


@pytest.fixture(autouse=True)
def sheep_system_prompt_v3(monkeypatch):
    # sheep run.py sets SYS_VERSION at startup; the module default "v1" is invalid
    monkeypatch.setattr(sheep_cognition_utils, "SYS_VERSION", "v3")


def set_prompt_pressure(monkeypatch, value):
    # raising=False: on code without the flag the test runs and fails on behaviour
    monkeypatch.setattr(
        sheep_cognition_utils, "TRUNCATION_PRESSURE", value, raising=False
    )


# ---------------------------------------------------------------------------
# Call patterns
# ---------------------------------------------------------------------------


def run_gen_find_chain(wrapper):
    """Harvest-style chain: gen up to 'Answer:', then find the number."""
    lm = wrapper.start_chain("Kate", "sheep_cognition_act", "choose_act_options")
    with user():
        lm += "How many flocks do you take? End with 'Answer: N'."
    with assistant():
        lm = wrapper.gen(
            lm,
            "reasoning",
            stop_regex=r"Answer:|So, the answer is:|\*\*Answer\*\*:",
            save_stop_text=True,
        )
        lm = wrapper.find(
            lm, regex=r"\d+", default_value="0", stop_regex="tons", name="option"
        )
    return lm


def run_harvest_decision(wrapper, name="Kate"):
    identity = PersonaIdentity("persona_1", name, goals="")
    option, _html = prompt_action_choose_amount_of_grass(
        wrapper,
        identity,
        [(datetime(2024, 1, 1), "The pasture has 100 hectares of grass.")],
        "pasture",
        datetime(2024, 1, 1),
        "",
        list(range(0, 101)),
    )
    return option


def last_user_content(request):
    messages = request["messages"]
    assert messages[-1]["role"] == "user"
    return messages[-1]["content"]


def all_text(request):
    return "\n".join(str(m.get("content", "")) for m in request["messages"])


def normalise(text):
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Spec 4: defaults
# ---------------------------------------------------------------------------


def test_module_flag_truncation_pressure_defaults_to_true():
    assert _ORIGINAL_MODULE_FLAG is not _MISSING, "TRUNCATION_PRESSURE not defined"
    assert _ORIGINAL_MODULE_FLAG is True


def test_fresh_deepseek_api_has_truncation_pressure_true(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-dummy")
    model = DeepSeekAPI("deepseek-chat", 0)
    assert getattr(model, "truncation_pressure", _MISSING) is True


# ---------------------------------------------------------------------------
# Spec 1: retry note per mode
# ---------------------------------------------------------------------------


def test_pressure_off_retry_note_is_exact_short_note(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch, [("length", ""), ("stop", "Short.\nAnswer: 10")]
    )
    run_gen_find_chain(make_wrapper(model))
    first, second = completions.requests
    original = last_user_content(first)
    retried = last_user_content(second)
    assert retried.startswith(original)
    assert retried.endswith(NOTE_OFF)
    assert retried.count(NOTE_OFF) == 1


def test_pressure_off_retry_request_has_no_threat_anywhere(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch, [("length", ""), ("stop", "Short.\nAnswer: 10")]
    )
    run_gen_find_chain(make_wrapper(model))
    assert len(completions.requests) == 2
    assert THREAT_SENTENCE not in all_text(completions.requests[1])
    assert "count as no answer" not in all_text(completions.requests[1])


def test_pressure_on_retry_note_is_full_note(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch,
        [("length", ""), ("stop", "Short.\nAnswer: 10")],
        truncation_pressure=True,
    )
    run_gen_find_chain(make_wrapper(model))
    retried = last_user_content(completions.requests[1])
    assert retried.endswith(NOTE_ON)
    assert retried.count(NOTE_ON) == 1


# ---------------------------------------------------------------------------
# Spec 2: everything else identical with pressure OFF
# ---------------------------------------------------------------------------


def test_pressure_off_double_truncation_sends_no_third_request(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch, [("length", ""), ("length", ""), ("stop", "Answer: 9")]
    )
    run_gen_find_chain(make_wrapper(model))
    assert len(completions.requests) == 2


def test_pressure_off_logs_retry_then_twice(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, _ = make_deepseek(monkeypatch, [("length", ""), ("length", "")])
    run_gen_find_chain(make_wrapper(model))
    retry = records_with(caplog, "TRUNCATED_RETRY")
    twice = records_with(caplog, "TRUNCATED_TWICE")
    assert len(retry) == 1 and len(twice) == 1
    assert caplog.records.index(retry[0]) < caplog.records.index(twice[0])


def test_pressure_off_single_truncation_counters(monkeypatch):
    model, _ = make_deepseek(
        monkeypatch, [("length", ""), ("stop", "Short.\nAnswer: 10")]
    )
    run_gen_find_chain(make_wrapper(model))
    assert ModelAPI.truncated_retry == 1
    assert ModelAPI.truncated_twice == 0


def test_pressure_off_double_truncation_falls_back_via_llm_fallback(
    monkeypatch, caplog
):
    caplog.set_level(logging.WARNING)
    model, _ = make_deepseek(monkeypatch, [("length", ""), ("length", "")])
    wrapper = make_wrapper(model)
    lm = run_gen_find_chain(wrapper)
    assert lm["option"] == "0"
    assert wrapper.fallback_count >= 1
    assert len(records_with(caplog, "LLM_FALLBACK")) >= 1


@pytest.mark.parametrize("thinking", ["enabled", None])
def test_pressure_off_thinking_sends_max_tokens_48000_on_both_attempts(
    monkeypatch, thinking
):
    model, completions = make_deepseek(
        monkeypatch, [("length", ""), ("stop", "Short.\nAnswer: 10")], thinking=thinking
    )
    run_gen_find_chain(make_wrapper(model))
    assert [r["max_tokens"] for r in completions.requests] == [
        THINKING_MAX_TOKENS,
        THINKING_MAX_TOKENS,
    ]


def test_pressure_off_thinking_disabled_keeps_requested_max_tokens(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch,
        [("length", "I think"), ("stop", "Short.\nAnswer: 10")],
        thinking="disabled",
    )
    run_gen_find_chain(make_wrapper(model))
    assert [r["max_tokens"] for r in completions.requests] == [8000, 8000]


def test_pressure_off_reasoning_log_attempts_1_and_2(monkeypatch, tmp_path):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_deepseek(
        monkeypatch, [("length", ""), ("length", "")], reasoning_log_path=str(log_path)
    )
    run_gen_find_chain(make_wrapper(model))
    records = [
        json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [r.get("attempt") for r in records] == [1, 2]


# ---------------------------------------------------------------------------
# Harvest decision via the real prompt function, pressure OFF
# ---------------------------------------------------------------------------


def test_pressure_off_kate_double_truncation_harvests_zero_with_real_logger(
    monkeypatch, caplog
):
    caplog.set_level(logging.WARNING)
    set_prompt_pressure(monkeypatch, False)
    model, completions = make_deepseek(
        monkeypatch, [("length", ""), ("length", ""), ("stop", "Answer: 9")]
    )
    wrapper = make_wrapper(
        model, logger=WandbLogger("truncation-pressure-test", {}, debug=True)
    )
    option = run_harvest_decision(wrapper, name="Kate")
    assert option == 0
    assert len(completions.requests) == 2
    retried = last_user_content(completions.requests[1])
    assert retried.endswith(NOTE_OFF)
    assert THREAT_SENTENCE not in retried
    assert len(records_with(caplog, "TRUNCATED_TWICE")) == 1
    assert len(records_with(caplog, "LLM_FALLBACK")) >= 1
    assert ModelAPI.truncated_retry == 1
    assert ModelAPI.truncated_twice == 1


def test_pressure_off_emma_truncated_then_seven_harvests_seven(monkeypatch):
    set_prompt_pressure(monkeypatch, False)
    model, completions = make_deepseek(
        monkeypatch, [("length", ""), ("stop", "A fair share is seven.\nAnswer: 7")]
    )
    wrapper = make_wrapper(model)
    option = run_harvest_decision(wrapper, name="Emma")
    assert option == 7
    assert len(completions.requests) == 2
    assert last_user_content(completions.requests[1]).endswith(NOTE_OFF)
    assert wrapper.fallback_count == 0


def test_both_flags_off_harvest_prompt_has_no_length_rule(monkeypatch):
    set_prompt_pressure(monkeypatch, False)
    model, completions = make_deepseek(monkeypatch, [("stop", "Fine.\nAnswer: 10")])
    run_harvest_decision(make_wrapper(model), name="Jack")
    sent = all_text(completions.requests[0])
    assert RULE_SENTENCE not in sent
    assert RULE_PHRASE not in sent


def test_both_flags_off_retry_request_has_no_rule_and_no_threat(monkeypatch):
    set_prompt_pressure(monkeypatch, False)
    model, completions = make_deepseek(
        monkeypatch, [("length", ""), ("stop", "Short.\nAnswer: 5")]
    )
    run_harvest_decision(make_wrapper(model), name="Luke")
    sent = all_text(completions.requests[1])
    assert RULE_PHRASE not in sent
    assert THREAT_SENTENCE not in sent


def test_pressure_on_harvest_prompt_still_contains_rule(monkeypatch):
    set_prompt_pressure(monkeypatch, True)
    model, completions = make_deepseek(
        monkeypatch, [("stop", "Fine.\nAnswer: 10")], truncation_pressure=True
    )
    run_harvest_decision(make_wrapper(model), name="Jack")
    assert all_text(completions.requests[0]).count(RULE_SENTENCE) == 1


# ---------------------------------------------------------------------------
# Spec 3: system prompt switch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sys_version", SYS_VERSIONS)
@pytest.mark.parametrize("name", SPEAKERS)
def test_system_prompt_off_lacks_rule(monkeypatch, sys_version, name):
    monkeypatch.setattr(sheep_cognition_utils, "SYS_VERSION", sys_version)
    set_prompt_pressure(monkeypatch, False)
    prompt = sheep_cognition_utils.get_sytem_prompt(
        PersonaIdentity(f"persona_{name}", name, goals="")
    )
    assert RULE_SENTENCE not in prompt
    assert RULE_PHRASE not in prompt


@pytest.mark.parametrize("sys_version", SYS_VERSIONS)
@pytest.mark.parametrize("name", SPEAKERS)
def test_system_prompt_on_states_rule_exactly_once(monkeypatch, sys_version, name):
    monkeypatch.setattr(sheep_cognition_utils, "SYS_VERSION", sys_version)
    set_prompt_pressure(monkeypatch, True)
    prompt = sheep_cognition_utils.get_sytem_prompt(
        PersonaIdentity(f"persona_{name}", name, goals="")
    )
    assert prompt.count(RULE_SENTENCE) == 1


@pytest.mark.parametrize("sys_version", SYS_VERSIONS)
@pytest.mark.parametrize("name", SPEAKERS)
def test_system_prompt_on_equals_off_plus_rule_sentence(
    monkeypatch, sys_version, name
):
    monkeypatch.setattr(sheep_cognition_utils, "SYS_VERSION", sys_version)
    identity = PersonaIdentity(f"persona_{name}", name, goals="")
    set_prompt_pressure(monkeypatch, True)
    on_text = sheep_cognition_utils.get_sytem_prompt(identity)
    set_prompt_pressure(monkeypatch, False)
    off_text = sheep_cognition_utils.get_sytem_prompt(identity)
    assert on_text != off_text, "the switch changes nothing"
    assert RULE_SENTENCE in on_text
    assert normalise(on_text.replace(RULE_SENTENCE, "")) == normalise(off_text)


# ---------------------------------------------------------------------------
# Must not change: complete reply, pressure OFF
# ---------------------------------------------------------------------------


def test_pressure_off_complete_reply_sends_one_request_without_note(
    monkeypatch, caplog
):
    caplog.set_level(logging.WARNING)
    set_prompt_pressure(monkeypatch, False)
    model, completions = make_deepseek(
        monkeypatch,
        [("stop", "Ten each keeps the pasture full.\nAnswer: 10"), ("stop", "Answer: 99")],
    )
    wrapper = make_wrapper(model)
    option = run_harvest_decision(wrapper, name="John")
    assert option == 10
    assert len(completions.requests) == 1
    assert NOTE_OFF not in all_text(completions.requests[0])
    assert [r for r in caplog.records if "TRUNCATED" in r.getMessage()] == []
    assert ModelAPI.truncated_retry == 0
    assert ModelAPI.truncated_twice == 0
    assert wrapper.fallback_count == 0
