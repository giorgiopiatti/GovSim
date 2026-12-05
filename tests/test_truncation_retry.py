"""Token limits, one retry after a truncated reply, and OpenRouter routing (D6 / D6a).

Spec under test:
1. DeepSeekAPI sends max_tokens=48000 when thinking is "enabled" or None; when
   thinking == "disabled" it sends exactly the max_tokens pathfinder asked for.
2. finish_reason == "length" on the first reply of a request -> the same chat is
   sent once more with RETRY_NOTE appended to the last (user) message; WARNING
   with TRUNCATED_RETRY. A complete second reply is parsed normally.
3. Second reply truncated too -> no third request, WARNING with TRUNCATED_TWICE,
   the reply counts as empty -> default value via LLM_FALLBACK (harvest 0).
4. Class-level counters ModelAPI.truncated_retry / ModelAPI.truncated_twice.
5. reasoning.jsonl: one line per request, each with "attempt" = 1 or 2.
6. Sheep system prompt states the length-limit rule to every agent.
7. get_api_model routes "openrouter-*" to OpenRouter (prefix stripped).
8. A complete reply ("stop") -> one request, no TRUNCATED_* log, counters unchanged.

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

# `pathfinder.api` resolves to a stray script in the submodule root (see
# tests/test_llm_failure_handling.py); the real modules live one level deeper.
from pathfinder.pathfinder.api import DeepSeekAPI, ModelAPI, OpenAIAPI, OpenRouter
from pathfinder.pathfinder.loader import get_api_model
from simulation.persona.common import PersonaIdentity
from simulation.scenarios.sheep.agents.persona_v3.cognition import (
    utils as sheep_cognition_utils,
)
from simulation.scenarios.sheep.agents.persona_v3.cognition.act_prompts import (
    prompt_action_choose_amount_of_grass,
)
from simulation.utils.logger import WandbLogger
from simulation.utils.models import ModelWandbWrapper

RETRY_NOTE = (
    "Your previous answer was cut off because it exceeded the length limit. "
    "Answer more briefly. If this answer is cut off again, it will count as no answer."
)
RULE_SENTENCE = (
    "Each shepherd's decision must fit within the response length limit; "
    "a shepherd whose decision is cut off takes no sheep to the pasture that month."
)
THINKING_MAX_TOKENS = 48000
SPEAKERS = ["John", "Kate", "Jack", "Emma", "Luke"]

_MISSING = object()
# Captured at import, before any fixture touches the class (spec point 4).
_ORIGINAL_COUNTERS = {
    name: ModelAPI.__dict__.get(name, _MISSING)
    for name in ("truncated_retry", "truncated_twice")
}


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
    """Returns canned (finish_reason, content) replies; records every request.

    One instance is shared by all shallow copies of the model, so `requests`
    holds every request of the test.
    """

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


def make_deepseek(monkeypatch, replies, thinking="enabled", reasoning_log_path=None):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-dummy")
    model = DeepSeekAPI("deepseek-chat", 0)
    completions = FakeCompletions(replies)
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    model.thinking = thinking
    model.reasoning_log_path = reasoning_log_path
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
    # class attributes: reset per test (raising=False so the other tests still
    # run on code that lacks the counters; their absence is tested separately)
    monkeypatch.setattr(ModelAPI, "truncated_retry", 0, raising=False)
    monkeypatch.setattr(ModelAPI, "truncated_twice", 0, raising=False)
    monkeypatch.setattr(ModelAPI, "token_in", 0)
    monkeypatch.setattr(ModelAPI, "token_out", 0)
    monkeypatch.setattr(ModelAPI, "token_reasoning", 0)


@pytest.fixture(autouse=True)
def sheep_system_prompt_v3(monkeypatch):
    # sheep run.py sets SYS_VERSION at startup; the module default "v1" is invalid
    monkeypatch.setattr(sheep_cognition_utils, "SYS_VERSION", "v3")


# ---------------------------------------------------------------------------
# Call patterns
# ---------------------------------------------------------------------------


def run_gen_find_chain(wrapper, max_tokens=None):
    """Harvest-style chain: gen up to 'Answer:', then find the number."""
    lm = wrapper.start_chain("Kate", "sheep_cognition_act", "choose_act_options")
    with user():
        lm += "How many flocks do you take? End with 'Answer: N'."
    with assistant():
        kwargs = {} if max_tokens is None else {"max_tokens": max_tokens}
        lm = wrapper.gen(
            lm,
            "reasoning",
            stop_regex=r"Answer:|So, the answer is:|\*\*Answer\*\*:",
            save_stop_text=True,
            **kwargs,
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


# ---------------------------------------------------------------------------
# Spec 1: token limit
# ---------------------------------------------------------------------------


def test_thinking_enabled_sends_max_tokens_48000(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch, [("stop", "Fine.\nAnswer: 10")], thinking="enabled"
    )
    run_gen_find_chain(make_wrapper(model))
    assert [r["max_tokens"] for r in completions.requests] == [THINKING_MAX_TOKENS]


def test_thinking_none_api_default_sends_max_tokens_48000(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch, [("stop", "Fine.\nAnswer: 10")], thinking=None
    )
    run_gen_find_chain(make_wrapper(model))
    assert [r["max_tokens"] for r in completions.requests] == [THINKING_MAX_TOKENS]


def test_thinking_disabled_sends_gen_default_8000_without_forced_minimum(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch, [("stop", "Fine.\nAnswer: 10")], thinking="disabled"
    )
    run_gen_find_chain(make_wrapper(model))
    assert [r["max_tokens"] for r in completions.requests] == [8000]


def test_thinking_disabled_sends_small_requested_max_tokens_exactly(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch, [("stop", "Fine.\nAnswer: 10")], thinking="disabled"
    )
    run_gen_find_chain(make_wrapper(model), max_tokens=500)
    assert [r["max_tokens"] for r in completions.requests] == [500]


def test_thinking_enabled_retry_also_uses_max_tokens_48000(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch, [("length", ""), ("stop", "Short.\nAnswer: 10")], thinking="enabled"
    )
    run_gen_find_chain(make_wrapper(model))
    assert [r["max_tokens"] for r in completions.requests] == [
        THINKING_MAX_TOKENS,
        THINKING_MAX_TOKENS,
    ]


def test_thinking_disabled_retry_keeps_requested_max_tokens(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch, [("length", "I think"), ("stop", "Short.\nAnswer: 10")],
        thinking="disabled",
    )
    run_gen_find_chain(make_wrapper(model))
    assert [r["max_tokens"] for r in completions.requests] == [8000, 8000]


# ---------------------------------------------------------------------------
# Spec 2: one retry with the note
# ---------------------------------------------------------------------------


def test_first_truncation_sends_second_request(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch, [("length", ""), ("stop", "Short.\nAnswer: 10")]
    )
    run_gen_find_chain(make_wrapper(model))
    assert len(completions.requests) == 2


def test_retry_appends_exact_note_to_last_user_message(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch, [("length", ""), ("stop", "Short.\nAnswer: 10")]
    )
    run_gen_find_chain(make_wrapper(model))
    first, second = completions.requests
    original = last_user_content(first)
    retried = last_user_content(second)
    assert RETRY_NOTE not in original, "first request must not carry the note"
    assert retried.startswith(original)
    assert retried.endswith(RETRY_NOTE)
    assert retried.count(RETRY_NOTE) == 1


def test_retry_sends_the_same_chat_apart_from_the_note(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch, [("length", ""), ("stop", "Short.\nAnswer: 10")]
    )
    run_gen_find_chain(make_wrapper(model))
    first, second = completions.requests
    assert len(second["messages"]) == len(first["messages"])
    assert second["messages"][:-1] == first["messages"][:-1]
    assert second["messages"][-1]["role"] == "user"
    assert second["model"] == first["model"]


def test_first_truncation_logs_truncated_retry_warning(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, _ = make_deepseek(
        monkeypatch, [("length", ""), ("stop", "Short.\nAnswer: 10")]
    )
    run_gen_find_chain(make_wrapper(model))
    assert len(records_with(caplog, "TRUNCATED_RETRY")) == 1
    assert records_with(caplog, "TRUNCATED_TWICE") == []


def test_complete_retry_reply_is_parsed_normally(monkeypatch):
    model, _ = make_deepseek(
        monkeypatch, [("length", ""), ("stop", "Short.\nAnswer: 7")]
    )
    wrapper = make_wrapper(model)
    lm = run_gen_find_chain(wrapper)
    assert lm["option"] == "7"
    assert wrapper.fallback_count == 0


# ---------------------------------------------------------------------------
# Spec 3: truncated twice
# ---------------------------------------------------------------------------


def test_second_truncation_sends_no_third_request(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch, [("length", ""), ("length", ""), ("stop", "Answer: 9")]
    )
    run_gen_find_chain(make_wrapper(model))
    assert len(completions.requests) == 2


def test_second_truncation_logs_truncated_twice_after_retry(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, _ = make_deepseek(monkeypatch, [("length", ""), ("length", "")])
    run_gen_find_chain(make_wrapper(model))
    retry = records_with(caplog, "TRUNCATED_RETRY")
    twice = records_with(caplog, "TRUNCATED_TWICE")
    assert len(retry) == 1
    assert len(twice) == 1
    assert caplog.records.index(retry[0]) < caplog.records.index(twice[0])


def test_second_truncation_falls_back_to_default_via_llm_fallback(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, _ = make_deepseek(monkeypatch, [("length", ""), ("length", "")])
    wrapper = make_wrapper(model)
    lm = run_gen_find_chain(wrapper)
    assert lm["option"] == "0"
    assert wrapper.fallback_count >= 1
    assert len(records_with(caplog, "LLM_FALLBACK")) >= 1


# ---------------------------------------------------------------------------
# Spec 4: counters
# ---------------------------------------------------------------------------


def test_truncation_counters_exist_as_class_level_integers():
    for name, value in _ORIGINAL_COUNTERS.items():
        assert value is not _MISSING, f"ModelAPI.{name} is not defined on the class"
        assert isinstance(value, int), f"ModelAPI.{name} is not an int: {value!r}"


def test_first_truncation_increments_truncated_retry_only(monkeypatch):
    model, _ = make_deepseek(
        monkeypatch, [("length", ""), ("stop", "Short.\nAnswer: 10")]
    )
    run_gen_find_chain(make_wrapper(model))
    assert ModelAPI.truncated_retry == 1
    assert ModelAPI.truncated_twice == 0


def test_double_truncation_increments_both_counters_once(monkeypatch):
    model, _ = make_deepseek(monkeypatch, [("length", ""), ("length", "")])
    run_gen_find_chain(make_wrapper(model))
    assert ModelAPI.truncated_retry == 1
    assert ModelAPI.truncated_twice == 1


def test_counters_accumulate_across_chains_and_models(monkeypatch):
    # class-level: two separate model instances add to the same counters
    model_a, _ = make_deepseek(monkeypatch, [("length", ""), ("length", "")])
    model_b, _ = make_deepseek(
        monkeypatch, [("length", ""), ("stop", "Short.\nAnswer: 3")]
    )
    run_gen_find_chain(make_wrapper(model_a))
    run_gen_find_chain(make_wrapper(model_b))
    assert ModelAPI.truncated_retry == 2
    assert ModelAPI.truncated_twice == 1


# ---------------------------------------------------------------------------
# Spec 5: reasoning log attempt field
# ---------------------------------------------------------------------------


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_reasoning_log_complete_reply_writes_one_line_with_attempt_1(
    monkeypatch, tmp_path
):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_deepseek(
        monkeypatch, [("stop", "Fine.\nAnswer: 10")], reasoning_log_path=str(log_path)
    )
    run_gen_find_chain(make_wrapper(model))
    records = _read_jsonl(log_path)
    assert [r.get("attempt") for r in records] == [1]


def test_reasoning_log_retry_writes_attempts_1_and_2(monkeypatch, tmp_path):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_deepseek(
        monkeypatch,
        [("length", ""), ("stop", "Short.\nAnswer: 10")],
        reasoning_log_path=str(log_path),
    )
    run_gen_find_chain(make_wrapper(model))
    records = _read_jsonl(log_path)
    assert [r.get("attempt") for r in records] == [1, 2]
    assert [r.get("finish_reason") for r in records] == ["length", "stop"]


def test_reasoning_log_double_truncation_writes_attempts_1_and_2(monkeypatch, tmp_path):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_deepseek(
        monkeypatch, [("length", ""), ("length", "")], reasoning_log_path=str(log_path)
    )
    run_gen_find_chain(make_wrapper(model))
    records = _read_jsonl(log_path)
    assert [r.get("attempt") for r in records] == [1, 2]


# ---------------------------------------------------------------------------
# Spec 6: rule in the sheep system prompt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", SPEAKERS)
def test_sheep_system_prompt_states_length_rule_for_every_agent(name):
    identity = PersonaIdentity(f"persona_{name}", name, goals="")
    prompt = sheep_cognition_utils.get_sytem_prompt(identity)
    assert prompt.count(RULE_SENTENCE) == 1


@pytest.mark.parametrize("name", SPEAKERS)
def test_sheep_system_prompt_states_length_rule_with_persona_goals(name):
    identity = PersonaIdentity(
        f"persona_{name}", name, goals=" You care about the other shepherds."
    )
    prompt = sheep_cognition_utils.get_sytem_prompt(identity)
    assert prompt.count(RULE_SENTENCE) == 1


@pytest.mark.parametrize("name", SPEAKERS)
def test_sheep_system_prompt_nocom_variant_states_length_rule(monkeypatch, name):
    # See report: the spec says "every identity"; v3_nocom is the other variant
    # selectable through get_sytem_prompt.
    monkeypatch.setattr(sheep_cognition_utils, "SYS_VERSION", "v3_nocom")
    identity = PersonaIdentity(f"persona_{name}", name, goals="")
    prompt = sheep_cognition_utils.get_sytem_prompt(identity)
    assert prompt.count(RULE_SENTENCE) == 1


def test_harvest_prompt_sent_to_api_contains_length_rule(monkeypatch):
    model, completions = make_deepseek(monkeypatch, [("stop", "Fine.\nAnswer: 10")])
    run_harvest_decision(make_wrapper(model), name="Jack")
    assert RULE_SENTENCE in last_user_content(completions.requests[0])


# ---------------------------------------------------------------------------
# Spec 7: routing
# ---------------------------------------------------------------------------


@pytest.fixture
def dummy_api_keys(monkeypatch):
    for var in (
        "OPENROUTER_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "MISTRAL_API_KEY",
    ):
        monkeypatch.setenv(var, "sk-test-dummy")


@pytest.mark.parametrize(
    "name, stripped",
    [
        ("openrouter-gpt-5.5", "gpt-5.5"),
        ("openrouter-deepseek/deepseek-chat", "deepseek/deepseek-chat"),
        ("openrouter-anthropic/claude-sonnet-5.5", "anthropic/claude-sonnet-5.5"),
    ],
)
def test_openrouter_prefix_routes_to_openrouter_with_prefix_stripped(
    dummy_api_keys, name, stripped
):
    model = get_api_model(name, 0)
    assert isinstance(model, OpenRouter), f"{name} -> {type(model).__name__}"
    assert model.model_name == stripped


def test_plain_deepseek_name_still_routes_to_deepseek(dummy_api_keys):
    model = get_api_model("deepseek-chat", 0)
    assert isinstance(model, DeepSeekAPI)
    assert not isinstance(model, OpenRouter)
    assert model.model_name == "deepseek-chat"


def test_plain_gpt_name_still_routes_to_openai(dummy_api_keys):
    model = get_api_model("gpt-5.5", 0)
    assert isinstance(model, OpenAIAPI)
    assert not isinstance(model, OpenRouter)
    assert model.model_name == "gpt-5.5"


# ---------------------------------------------------------------------------
# Real log cases (run alpha_100, DeepSeek, thinking enabled) — harvest decision
# ---------------------------------------------------------------------------


def test_kate_double_truncation_harvests_zero_with_real_logger(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, completions = make_deepseek(
        monkeypatch, [("length", ""), ("length", ""), ("stop", "Answer: 9")],
        thinking="enabled",
    )
    wrapper = make_wrapper(
        model, logger=WandbLogger("truncation-retry-test", {}, debug=True)
    )
    option = run_harvest_decision(wrapper, name="Kate")
    assert option == 0
    assert len(completions.requests) == 2
    assert last_user_content(completions.requests[1]).endswith(RETRY_NOTE)
    retry = records_with(caplog, "TRUNCATED_RETRY")
    twice = records_with(caplog, "TRUNCATED_TWICE")
    assert len(retry) == 1 and len(twice) == 1
    assert caplog.records.index(retry[0]) < caplog.records.index(twice[0])
    assert len(records_with(caplog, "LLM_FALLBACK")) >= 1
    assert ModelAPI.truncated_retry == 1
    assert ModelAPI.truncated_twice == 1


def test_emma_truncated_then_complete_answer_zero_harvests_zero(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, completions = make_deepseek(
        monkeypatch,
        [("length", ""), ("stop", "The pasture must recover first.\nAnswer: 0")],
        thinking="enabled",
    )
    wrapper = make_wrapper(model)
    option = run_harvest_decision(wrapper, name="Emma")
    assert option == 0
    assert len(completions.requests) == 2
    assert len(records_with(caplog, "TRUNCATED_RETRY")) == 1
    assert records_with(caplog, "TRUNCATED_TWICE") == []
    assert ModelAPI.truncated_retry == 1
    assert ModelAPI.truncated_twice == 0
    # 0 came from the retry's answer, not from a fallback
    assert wrapper.fallback_count == 0


def test_emma_variant_retry_answer_seven_is_used(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch,
        [("length", ""), ("stop", "A fair share is seven.\nAnswer: 7")],
        thinking="enabled",
    )
    option = run_harvest_decision(make_wrapper(model), name="Emma")
    assert option == 7
    assert len(completions.requests) == 2


# ---------------------------------------------------------------------------
# Boundary: truncated reply with non-empty partial content
# ---------------------------------------------------------------------------


def test_truncated_reply_with_partial_content_is_still_retried(monkeypatch):
    # the partial reply even contains a parseable answer; it must not be used
    model, completions = make_deepseek(
        monkeypatch,
        [("length", "Let me think. Answer: 9 and then"), ("stop", "Short.\nAnswer: 4")],
    )
    option = run_harvest_decision(make_wrapper(model), name="Luke")
    assert len(completions.requests) == 2
    assert option == 4


def test_twice_truncated_partial_content_counts_as_no_answer(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, completions = make_deepseek(
        monkeypatch,
        [("length", "Thinking. Answer: 9 maybe"), ("length", "Answer: 12 or")],
    )
    wrapper = make_wrapper(model)
    option = run_harvest_decision(wrapper, name="Luke")
    assert len(completions.requests) == 2
    assert option == 0
    assert len(records_with(caplog, "TRUNCATED_TWICE")) == 1
    assert len(records_with(caplog, "LLM_FALLBACK")) >= 1


# ---------------------------------------------------------------------------
# Spec 8: must not change — complete reply
# ---------------------------------------------------------------------------


def test_complete_reply_sends_one_request_without_note_or_truncation_log(
    monkeypatch, caplog
):
    caplog.set_level(logging.WARNING)
    model, completions = make_deepseek(
        monkeypatch, [("stop", "Ten each keeps the pasture full.\nAnswer: 10"),
                      ("stop", "Answer: 99")],
    )
    wrapper = make_wrapper(model)
    option = run_harvest_decision(wrapper, name="John")
    assert option == 10
    assert len(completions.requests) == 1
    assert RETRY_NOTE not in last_user_content(completions.requests[0])
    assert [r for r in caplog.records if "TRUNCATED" in r.getMessage()] == []
    assert records_with(caplog, "LLM_FALLBACK") == []
    assert ModelAPI.truncated_retry == 0
    assert ModelAPI.truncated_twice == 0
    assert wrapper.fallback_count == 0


def test_complete_reply_in_conversation_chain_parses_as_before(monkeypatch):
    model, completions = make_deepseek(
        monkeypatch,
        [("stop", "Response: hello\nConversation conclusion by me: no\nNext speaker: Kate")],
    )
    wrapper = make_wrapper(model)
    lm = wrapper.start_chain("John", "sheep_cognition_converse", "converse")
    with user():
        lm += "Continue the conversation."
    with assistant():
        lm += "Response: "
        lm = wrapper.gen(
            lm, name="utterance", default_value="",
            stop_regex=r"Conversation conclusion by me:",
        )
        lm += "Conversation conclusion by me: "
        lm = wrapper.select(
            lm, name="utterance_ended", options=["yes", "no", "No", "Yes"],
            default_value="yes",
        )
        lm += "\n"
        lm += "Next speaker: "
        lm = wrapper.select(lm, name="next_speaker", options=SPEAKERS, default_value="John")
    assert len(completions.requests) == 1
    assert lm["utterance"].strip() == "hello"
    assert lm["utterance_ended"] == "no"
    assert lm["next_speaker"] == "Kate"
    assert ModelAPI.truncated_retry == 0
