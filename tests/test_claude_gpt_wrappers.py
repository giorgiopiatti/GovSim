"""Claude (AnthropicAPI) and GPT (OpenAIAPI) wrappers (decisions D4, D6, D6a, D6b, D8).

Spec under test (numbers refer to the tester brief):

Claude
 1. Requests go through `client.messages.stream(**kwargs)` (context manager,
    `get_final_message()`); `client.messages.create` is never used.
 2. No `temperature` / `top_p`; `model`, `messages`, `max_tokens` present.
 3. thinking: disabled + sonnet-5-5 -> {"type": "between_tools"}; disabled +
    opus-5 -> ValueError before any client call; disabled + other Claude ->
    {"type": "disabled"}; enabled -> {"type": "adaptive", "display":
    "summarized"}; None -> no key.
 4. max_tokens 48000 for enabled / None, the requested value for disabled.
 5. Reply = concatenated text blocks; stop_reason "max_tokens" -> D6 retry.
 6. stop_reason "refusal" -> empty reply, LLM_REFUSAL warning, default via
    LLM_FALLBACK, one request, no truncation counting.
 7. role "system" messages moved to `system=` (str); last message never assistant.
 8. 400/401/403 propagate after 1 call; 429 / connection / 5xx (incl. 529)
    retried with backoff, at most 8 tries.
 9. ModelAPI.token_in / token_out updated from usage.
10. reasoning.jsonl line per request; `reasoning` = text of all thinking blocks
    (the summaries), joined with a blank line and stripped ("" if none).

GPT (OpenAI Responses API: `client.responses.create`)
11. `input` = the chat (system included); `max_output_tokens` (never
    `max_tokens` / `max_completion_tokens` / `messages`): 48000 enabled/None,
    requested value when disabled.
12. disabled -> reasoning={"effort": "none"} + temperature + top_p;
    enabled/None -> reasoning={"summary": "auto"}, no sampling; `seed` never sent.
13. status incomplete + max_output_tokens -> D6 retry (finish_reason "length");
    incomplete + content_filter or a refusal content part -> LLM_REFUSAL path
    (finish_reason "content_filter" / "refusal"); no output_text -> empty reply.
14. 400 propagates after 1 call; 429 / connection / 5xx retried, max 8 tries.
15. token_in / token_out / token_reasoning updated from usage (input_tokens,
    output_tokens, output_tokens_details.reasoning_tokens), also logged.
16. reasoning.jsonl as in 10; `reasoning` = reasoning summary texts joined
    with a blank line ("" if none).

Both
17. A complete reply -> 1 request, no note, no TRUNCATED / LLM_REFUSAL log.
18. get_api_model routing.

Only the SDK client objects are faked; SDK exception classes are real. No
network, no paid API. Backoff sleeps are patched out.
"""

import copy
import json
import logging
from datetime import datetime
from types import SimpleNamespace

import anthropic
import httpx2 as httpx  # the installed SDKs build their errors on httpx2
import openai
import pytest

from pathfinder import assistant, system, user

# `pathfinder.api` resolves to a stray script in the submodule root (see
# tests/test_llm_failure_handling.py); the real modules live one level deeper.
from pathfinder.pathfinder.api import AnthropicAPI, ModelAPI, OpenAIAPI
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
THINKING_MAX_TOKENS = 48000
ADAPTIVE_SUMMARIZED = {"type": "adaptive", "display": "summarized"}
MAX_TRIES = 8


# ---------------------------------------------------------------------------
# Fake external boundary: Anthropic client (messages.stream)
# ---------------------------------------------------------------------------


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def thinking_block(thinking="Let me weigh the pasture."):
    return SimpleNamespace(type="thinking", thinking=thinking, signature="sig")


def claude_message(blocks, stop_reason="end_turn", input_tokens=120, output_tokens=30):
    if isinstance(blocks, str):
        blocks = [text_block(blocks)]
    return SimpleNamespace(
        id="msg_fake",
        type="message",
        role="assistant",
        model="fake",
        content=list(blocks),
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


class _FakeStream:
    def __init__(self, message):
        self._message = message

    def get_final_message(self):
        return self._message

    def until_done(self):
        return None

    def __iter__(self):
        return iter(())

    @property
    def text_stream(self):
        return iter(())


class _FakeStreamManager:
    """Like anthropic's MessageStreamManager: the request happens on __enter__."""

    def __init__(self, item):
        self._item = item

    def __enter__(self):
        if isinstance(self._item, BaseException):
            raise self._item
        return _FakeStream(self._item)

    def __exit__(self, *exc):
        return False


class FakeAnthropicMessages:
    """Canned replies (message objects or exception instances), in order.

    One instance is shared by all shallow copies of the model, so `requests`
    holds every request of the test.
    """

    def __init__(self, replies):
        self._replies = list(replies)
        self.requests = []
        self.create_calls = 0

    def stream(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        if not self._replies:
            raise AssertionError("FakeAnthropicMessages: more requests than replies")
        return _FakeStreamManager(self._replies.pop(0))

    def create(self, **kwargs):
        self.create_calls += 1
        raise AssertionError("messages.create must not be used (spec 1: stream)")


def make_claude(
    monkeypatch,
    replies,
    model_name="claude-sonnet-5-5",
    thinking="enabled",
    reasoning_log_path=None,
):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-dummy")
    model = AnthropicAPI(model_name, 1)
    messages = FakeAnthropicMessages(replies)
    model.client = SimpleNamespace(messages=messages)
    model.thinking = thinking
    model.reasoning_log_path = reasoning_log_path
    return model, messages


# ---------------------------------------------------------------------------
# Fake external boundary: OpenAI client (responses.create, Responses API)
# ---------------------------------------------------------------------------

# Legacy finish_reason shorthand of the canned replies -> Responses API
# (status, incomplete_details.reason).
_GPT_STATUS = {
    "stop": ("completed", None),
    "length": ("incomplete", "max_output_tokens"),
    "content_filter": ("incomplete", "content_filter"),
}


def gpt_reasoning_item(summaries):
    """A `reasoning` output item; `summaries` is a list of summary texts."""
    return SimpleNamespace(
        id="rs_fake",
        type="reasoning",
        summary=[SimpleNamespace(type="summary_text", text=t) for t in summaries],
        content=None,
        encrypted_content=None,
        status=None,
    )


def gpt_message_item(parts):
    """A `message` output item; `parts` are output_text / refusal parts."""
    return SimpleNamespace(
        id="msg_fake",
        type="message",
        role="assistant",
        status="completed",
        content=list(parts),
    )


def gpt_text_part(text):
    return SimpleNamespace(type="output_text", text=text, annotations=[], logprobs=None)


def gpt_refusal_part(refusal):
    return SimpleNamespace(type="refusal", refusal=refusal)


def gpt_response(
    finish_reason,
    content,
    prompt_tokens=200,
    completion_tokens=80,
    reasoning_tokens=50,
    summaries=None,
    refusal=None,
):
    """Shaped like openai.types.responses.Response.

    finish_reason: "stop" | "length" | "content_filter" (mapped to status /
    incomplete_details.reason). content None -> no message item at all.
    summaries: None -> no reasoning item; a list -> one reasoning item.
    refusal: a string -> a refusal content part in the message.
    """
    status, reason = _GPT_STATUS[finish_reason]
    output = []
    if summaries is not None:
        output.append(gpt_reasoning_item(summaries))
    parts = []
    if content is not None:
        parts.append(gpt_text_part(content))
    if refusal is not None:
        parts.append(gpt_refusal_part(refusal))
    if parts:
        output.append(gpt_message_item(parts))
    usage = SimpleNamespace(
        input_tokens=prompt_tokens,
        input_tokens_details=SimpleNamespace(cached_tokens=0),
        output_tokens=completion_tokens,
        output_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(
        id="resp_fake",
        object="response",
        model="fake",
        status=status,
        error=None,
        incomplete_details=None if reason is None else SimpleNamespace(reason=reason),
        output=output,
        # the SDK's convenience property: concatenated output_text parts
        output_text="".join(
            p.text for item in output if item.type == "message"
            for p in item.content if p.type == "output_text"
        ),
        usage=usage,
    )


class FakeCompletions:
    """Chat Completions fake (DeepSeek-style tests reuse it); canned replies
    ((finish_reason, content), response objects or exceptions)."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        if not self._replies:
            raise AssertionError("FakeCompletions: more requests than canned replies")
        item = self._replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeResponses:
    """client.responses fake. Canned replies: (finish_reason, content) tuples,
    response objects or exception instances, in order."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        if not self._replies:
            raise AssertionError("FakeResponses: more requests than canned replies")
        item = self._replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, tuple):
            return gpt_response(*item)
        return item


def make_gpt(
    monkeypatch, replies, model_name="gpt-5.5", thinking="enabled", reasoning_log_path=None
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    model = OpenAIAPI(model_name, 1)
    responses = FakeResponses(replies)
    # no `chat` attribute: any chat.completions call fails loudly (spec: Responses API)
    model.client = SimpleNamespace(responses=responses)
    model.thinking = thinking
    model.reasoning_log_path = reasoning_log_path
    return model, responses


# ---------------------------------------------------------------------------
# Real SDK exception instances
# ---------------------------------------------------------------------------


def _req():
    return httpx.Request("POST", "https://x")


def _status_error(cls, status):
    return cls(
        f"fake {status}",
        response=httpx.Response(status, request=_req()),
        body=None,
    )


def anthropic_error(kind):
    if kind == "connection":
        return anthropic.APIConnectionError(request=_req())
    cls, status = {
        "bad_request": (anthropic.BadRequestError, 400),
        "auth": (anthropic.AuthenticationError, 401),
        "permission": (anthropic.PermissionDeniedError, 403),
        "rate_limit": (anthropic.RateLimitError, 429),
        "internal": (anthropic.InternalServerError, 500),
        "overloaded": (anthropic.OverloadedError, 529),
    }[kind]
    return _status_error(cls, status)


def openai_error(kind):
    if kind == "connection":
        return openai.APIConnectionError(request=_req())
    cls, status = {
        "bad_request": (openai.BadRequestError, 400),
        "rate_limit": (openai.RateLimitError, 429),
        "internal": (openai.InternalServerError, 500),
    }[kind]
    return _status_error(cls, status)


# ---------------------------------------------------------------------------
# Wrapper, logger, fixtures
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


def make_wrapper(backend, logger=None, temperature=0.0, top_p=1.0):
    return ModelWandbWrapper(
        backend,
        render=False,
        wanbd_logger=logger or StubLogger(),
        temperature=temperature,
        top_p=top_p,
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
def reset_state(monkeypatch):
    # class-level counters: reset per test
    monkeypatch.setattr(ModelAPI, "truncated_retry", 0, raising=False)
    monkeypatch.setattr(ModelAPI, "truncated_twice", 0, raising=False)
    monkeypatch.setattr(ModelAPI, "token_in", 0)
    monkeypatch.setattr(ModelAPI, "token_out", 0)
    monkeypatch.setattr(ModelAPI, "token_reasoning", 0)
    # sheep run.py sets SYS_VERSION at startup; the module default is invalid
    monkeypatch.setattr(sheep_cognition_utils, "SYS_VERSION", "v3")
    monkeypatch.setattr(
        sheep_cognition_utils, "TRUNCATION_PRESSURE", True, raising=False
    )


@pytest.fixture(autouse=True)
def no_backoff_sleep(monkeypatch):
    # backoff waits via time.sleep in backoff._sync; make retries instant
    import backoff._sync

    monkeypatch.setattr(backoff._sync.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(
        "pathfinder.pathfinder.api.sleep", lambda seconds: None, raising=False
    )


# ---------------------------------------------------------------------------
# Call patterns
# ---------------------------------------------------------------------------


def run_gen_find_chain(wrapper, max_tokens=None, system_text=None):
    """Harvest-style chain: gen up to 'Answer:', then find the number."""
    lm = wrapper.start_chain("Kate", "sheep_cognition_act", "choose_act_options")
    if system_text is not None:
        with system():
            lm += system_text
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


def last_user_input(request):
    """GPT (Responses API): the chat travels in `input`."""
    items = request["input"]
    assert items[-1]["role"] == "user"
    return items[-1]["content"]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


COMPLETE = "Ten each keeps the pasture full.\nAnswer: 10"


# ===========================================================================
# Claude
# ===========================================================================

# --- Spec 1: streaming --------------------------------------------------------


def test_claude_sends_request_through_messages_stream(monkeypatch):
    model, messages = make_claude(monkeypatch, [claude_message(COMPLETE)])
    run_gen_find_chain(make_wrapper(model))
    assert len(messages.requests) == 1
    assert messages.create_calls == 0


def test_claude_uses_final_message_of_stream(monkeypatch):
    model, _ = make_claude(monkeypatch, [claude_message("Fair.\nAnswer: 6")])
    lm = run_gen_find_chain(make_wrapper(model))
    assert lm["option"] == "6"


# --- Spec 2: request parameters ----------------------------------------------


@pytest.mark.parametrize("thinking", ["enabled", "disabled", None])
def test_claude_request_has_no_temperature_or_top_p(monkeypatch, thinking):
    model, messages = make_claude(
        monkeypatch, [claude_message(COMPLETE)], thinking=thinking
    )
    run_gen_find_chain(make_wrapper(model))
    (request,) = messages.requests
    assert "temperature" not in request
    assert "top_p" not in request


def test_claude_request_has_model_messages_and_max_tokens(monkeypatch):
    model, messages = make_claude(monkeypatch, [claude_message(COMPLETE)])
    run_gen_find_chain(make_wrapper(model))
    (request,) = messages.requests
    assert request["model"] == "claude-sonnet-5-5"
    assert isinstance(request["messages"], list) and request["messages"]
    assert isinstance(request["max_tokens"], int)


# --- Spec 3: thinking mapping ------------------------------------------------


@pytest.mark.parametrize(
    "model_name, thinking, expected",
    [
        ("claude-sonnet-5-5", "disabled", {"type": "between_tools"}),
        ("claude-haiku-5-5", "disabled", {"type": "disabled"}),
        ("claude-sonnet-5-5", "enabled", ADAPTIVE_SUMMARIZED),
        ("claude-haiku-5-5", "enabled", ADAPTIVE_SUMMARIZED),
        ("claude-opus-5-5", "enabled", ADAPTIVE_SUMMARIZED),
    ],
)
def test_claude_thinking_parameter_mapping(monkeypatch, model_name, thinking, expected):
    model, messages = make_claude(
        monkeypatch, [claude_message(COMPLETE)], model_name=model_name, thinking=thinking
    )
    run_gen_find_chain(make_wrapper(model))
    (request,) = messages.requests
    assert request.get("thinking") == expected


@pytest.mark.parametrize("model_name", ["claude-sonnet-5-5", "claude-opus-5-5"])
def test_claude_thinking_none_sends_no_thinking_key(monkeypatch, model_name):
    model, messages = make_claude(
        monkeypatch, [claude_message(COMPLETE)], model_name=model_name, thinking=None
    )
    run_gen_find_chain(make_wrapper(model))
    (request,) = messages.requests
    assert "thinking" not in request


def test_claude_opus_thinking_disabled_raises_before_any_client_call(monkeypatch):
    model, messages = make_claude(
        monkeypatch, [claude_message(COMPLETE)], model_name="claude-opus-5-5",
        thinking="enabled",
    )
    with pytest.raises(ValueError):
        model.thinking = "disabled"
        run_gen_find_chain(make_wrapper(model))
    assert messages.requests == []
    assert messages.create_calls == 0


# --- Spec 4: max_tokens ------------------------------------------------------


@pytest.mark.parametrize("thinking", ["enabled", None])
def test_claude_thinking_on_sends_max_tokens_48000(monkeypatch, thinking):
    model, messages = make_claude(
        monkeypatch, [claude_message(COMPLETE)], thinking=thinking
    )
    run_gen_find_chain(make_wrapper(model))
    assert [r["max_tokens"] for r in messages.requests] == [THINKING_MAX_TOKENS]


@pytest.mark.parametrize("requested, expected", [(None, 8000), (500, 500)])
def test_claude_thinking_disabled_sends_requested_max_tokens(
    monkeypatch, requested, expected
):
    model, messages = make_claude(
        monkeypatch, [claude_message(COMPLETE)], thinking="disabled"
    )
    run_gen_find_chain(make_wrapper(model), max_tokens=requested)
    assert [r["max_tokens"] for r in messages.requests] == [expected]


# --- Spec 5: reply text and truncation retry ---------------------------------


def test_claude_reply_ignores_leading_thinking_block(monkeypatch):
    model, _ = make_claude(
        monkeypatch,
        [claude_message([thinking_block("Answer: 99 maybe"), text_block("Fair.\nAnswer: 8")])],
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert lm["option"] == "8"


def test_claude_reply_concatenates_all_text_blocks(monkeypatch):
    model, _ = make_claude(
        monkeypatch,
        [claude_message([thinking_block(), text_block("Fair share.\n"),
                         text_block("Answer: 5")])],
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert lm["option"] == "5"


def test_claude_max_tokens_stop_reason_sends_one_retry(monkeypatch):
    model, messages = make_claude(
        monkeypatch,
        [claude_message("I think", stop_reason="max_tokens"),
         claude_message("Short.\nAnswer: 7")],
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert len(messages.requests) == 2
    assert lm["option"] == "7"


def test_claude_retry_appends_note_to_last_user_message(monkeypatch):
    model, messages = make_claude(
        monkeypatch,
        [claude_message("", stop_reason="max_tokens"),
         claude_message("Short.\nAnswer: 7")],
    )
    run_gen_find_chain(make_wrapper(model))
    first, second = messages.requests
    original = last_user_content(first)
    retried = last_user_content(second)
    assert RETRY_NOTE not in original
    assert retried.startswith(original)
    assert retried.endswith(RETRY_NOTE)


def test_claude_first_truncation_logs_and_counts_retry(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, _ = make_claude(
        monkeypatch,
        [claude_message("", stop_reason="max_tokens"),
         claude_message("Short.\nAnswer: 7")],
    )
    run_gen_find_chain(make_wrapper(model))
    assert len(records_with(caplog, "TRUNCATED_RETRY")) == 1
    assert records_with(caplog, "TRUNCATED_TWICE") == []
    assert (ModelAPI.truncated_retry, ModelAPI.truncated_twice) == (1, 0)


def test_claude_double_truncation_falls_back_to_zero(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, messages = make_claude(
        monkeypatch,
        [claude_message("Answer: 9 and", stop_reason="max_tokens"),
         claude_message("Answer: 12 or", stop_reason="max_tokens"),
         claude_message("Answer: 3")],
    )
    wrapper = make_wrapper(model)
    lm = run_gen_find_chain(wrapper)
    assert len(messages.requests) == 2
    assert lm["option"] == "0"
    assert len(records_with(caplog, "TRUNCATED_TWICE")) == 1
    assert len(records_with(caplog, "LLM_FALLBACK")) >= 1
    assert (ModelAPI.truncated_retry, ModelAPI.truncated_twice) == (1, 1)


# --- Spec 6: refusal ---------------------------------------------------------


def test_claude_refusal_falls_back_to_default_without_retry(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, messages = make_claude(
        monkeypatch,
        [claude_message("Answer: 9", stop_reason="refusal"),
         claude_message("Answer: 4")],
    )
    wrapper = make_wrapper(model)
    lm = run_gen_find_chain(wrapper)
    assert len(messages.requests) == 1
    assert lm["option"] == "0"
    assert len(records_with(caplog, "LLM_FALLBACK")) >= 1


def test_claude_refusal_logs_llm_refusal_warning(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, _ = make_claude(monkeypatch, [claude_message("", stop_reason="refusal")])
    run_gen_find_chain(make_wrapper(model))
    assert len(records_with(caplog, "LLM_REFUSAL")) >= 1


def test_claude_refusal_is_not_counted_as_truncation(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, _ = make_claude(monkeypatch, [claude_message("", stop_reason="refusal")])
    run_gen_find_chain(make_wrapper(model))
    assert [r for r in caplog.records if "TRUNCATED" in r.getMessage()] == []
    assert (ModelAPI.truncated_retry, ModelAPI.truncated_twice) == (0, 0)


# --- Spec 7: system messages, last message role ------------------------------


def test_claude_system_message_moved_to_system_parameter(monkeypatch):
    model, messages = make_claude(monkeypatch, [claude_message(COMPLETE)])
    run_gen_find_chain(make_wrapper(model), system_text="You are a shepherd.")
    (request,) = messages.requests
    assert all(m["role"] != "system" for m in request["messages"])
    assert isinstance(request.get("system"), str)
    assert request["system"].strip() == "You are a shepherd."


def test_claude_last_message_sent_is_not_assistant(monkeypatch):
    model, messages = make_claude(monkeypatch, [claude_message(COMPLETE)])
    run_harvest_decision(make_wrapper(model))
    (request,) = messages.requests
    assert request["messages"][-1]["role"] != "assistant"


# --- Spec 8: errors ----------------------------------------------------------


@pytest.mark.parametrize(
    "kind, exc_type",
    [
        ("bad_request", anthropic.BadRequestError),
        ("auth", anthropic.AuthenticationError),
        ("permission", anthropic.PermissionDeniedError),
    ],
)
def test_claude_client_error_propagates_after_one_call(monkeypatch, kind, exc_type):
    model, messages = make_claude(
        monkeypatch, [anthropic_error(kind), claude_message(COMPLETE)]
    )
    wrapper = make_wrapper(model)
    with pytest.raises(exc_type):
        run_gen_find_chain(wrapper)
    assert len(messages.requests) == 1
    assert wrapper.fallback_count == 0


@pytest.mark.parametrize("kind", ["rate_limit", "connection", "internal", "overloaded"])
def test_claude_transient_error_is_retried_and_result_used(monkeypatch, kind):
    model, messages = make_claude(
        monkeypatch, [anthropic_error(kind), claude_message("Fine.\nAnswer: 6")]
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert len(messages.requests) == 2
    assert lm["option"] == "6"


@pytest.mark.parametrize(
    "kind, exc_type",
    [
        ("rate_limit", anthropic.RateLimitError),
        ("connection", anthropic.APIConnectionError),
        ("overloaded", anthropic.InternalServerError),
    ],
)
def test_claude_transient_error_gives_up_after_8_tries(monkeypatch, kind, exc_type):
    model, messages = make_claude(
        monkeypatch, [anthropic_error(kind) for _ in range(MAX_TRIES + 4)]
    )
    wrapper = make_wrapper(model)
    with pytest.raises(exc_type):
        run_gen_find_chain(wrapper)
    assert len(messages.requests) == MAX_TRIES
    assert wrapper.fallback_count == 0


# --- Spec 9: token counters --------------------------------------------------


def test_claude_updates_token_counters(monkeypatch):
    model, _ = make_claude(
        monkeypatch,
        [claude_message("", stop_reason="max_tokens", input_tokens=100, output_tokens=40),
         claude_message("Answer: 7", input_tokens=110, output_tokens=25)],
    )
    run_gen_find_chain(make_wrapper(model))
    assert ModelAPI.token_in == 210
    assert ModelAPI.token_out == 65


# --- Spec 10: reasoning log --------------------------------------------------


def test_claude_reasoning_log_one_line_per_request(monkeypatch, tmp_path):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_claude(
        monkeypatch,
        [claude_message("I think", stop_reason="max_tokens"),
         claude_message("Short.\nAnswer: 7")],
        thinking="disabled",
        reasoning_log_path=str(log_path),
    )
    run_gen_find_chain(make_wrapper(model))
    records = read_jsonl(log_path)
    assert [r.get("attempt") for r in records] == [1, 2]
    assert [r.get("finish_reason") for r in records] == ["max_tokens", "end_turn"]
    assert [r.get("max_tokens") for r in records] == [8000, 8000]
    assert all(r.get("model") == "claude-sonnet-5-5" for r in records)
    assert all(r.get("thinking") == "disabled" for r in records)
    assert all(r.get("reasoning") == "" for r in records)
    assert records[1].get("response") == "Short.\nAnswer: 7"

def test_claude_thinking_summary_logged_as_reasoning(monkeypatch, tmp_path):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_claude(
        monkeypatch,
        [claude_message([thinking_block("Five shepherds, 100 hectares."),
                         text_block(COMPLETE)])],
        thinking="enabled",
        reasoning_log_path=str(log_path),
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert lm["option"] == "10"
    (record,) = read_jsonl(log_path)
    assert record.get("reasoning") == "Five shepherds, 100 hectares."
    assert record.get("response") == COMPLETE


def test_claude_several_thinking_blocks_joined_and_stripped(monkeypatch, tmp_path):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_claude(
        monkeypatch,
        [claude_message([thinking_block("\nFirst part."),
                         text_block("Fair share.\n"),
                         thinking_block("Second part.\n"),
                         SimpleNamespace(type="redacted_thinking", data="xx"),
                         text_block("Answer: 5")])],
        thinking="enabled",
        reasoning_log_path=str(log_path),
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert lm["option"] == "5"
    (record,) = read_jsonl(log_path)
    assert record.get("reasoning") == "First part.\n\nSecond part."
    assert record.get("response") == "Fair share.\nAnswer: 5"


def test_claude_empty_thinking_block_logs_empty_reasoning(monkeypatch, tmp_path):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_claude(
        monkeypatch,
        [claude_message([thinking_block(""), text_block(COMPLETE)])],
        thinking="enabled",
        reasoning_log_path=str(log_path),
    )
    run_gen_find_chain(make_wrapper(model))
    (record,) = read_jsonl(log_path)
    assert record.get("reasoning") == ""


def test_claude_thinking_summary_of_truncated_attempt_is_logged(monkeypatch, tmp_path):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_claude(
        monkeypatch,
        [claude_message([thinking_block("Long deliberation.")], stop_reason="max_tokens"),
         claude_message([thinking_block("Quick."), text_block("Short.\nAnswer: 7")])],
        thinking="enabled",
        reasoning_log_path=str(log_path),
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert lm["option"] == "7"
    records = read_jsonl(log_path)
    assert [r.get("reasoning") for r in records] == ["Long deliberation.", "Quick."]
    assert [r.get("finish_reason") for r in records] == ["max_tokens", "end_turn"]


# --- Spec 17 / attributes ----------------------------------------------------


def test_claude_complete_reply_unchanged_behaviour(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, messages = make_claude(
        monkeypatch, [claude_message(COMPLETE), claude_message("Answer: 99")]
    )
    wrapper = make_wrapper(model)
    option = run_harvest_decision(wrapper, name="John")
    assert option == 10
    assert len(messages.requests) == 1
    assert RETRY_NOTE not in last_user_content(messages.requests[0])
    assert [r for r in caplog.records if "TRUNCATED" in r.getMessage()] == []
    assert records_with(caplog, "LLM_REFUSAL") == []
    assert records_with(caplog, "LLM_FALLBACK") == []
    assert wrapper.fallback_count == 0


@pytest.mark.parametrize(
    "factory", [lambda: AnthropicAPI("claude-sonnet-5-5", 1), lambda: OpenAIAPI("gpt-5.5", 1)],
    ids=["claude", "gpt"],
)
def test_wrapper_exposes_required_attributes(monkeypatch, factory):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-dummy")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    model = factory()
    for name in ("client", "thinking", "truncation_pressure",
                 "reasoning_log_path", "call_tag"):
        assert hasattr(model, name), f"{type(model).__name__} lacks {name}"
    assert model.thinking in ("disabled", "enabled", None)
    assert model.reasoning_log_path is None


# ===========================================================================
# GPT
# ===========================================================================

# --- Spec 11: Responses API, max_output_tokens ---------------------------------


def test_gpt_sends_request_through_responses_create(monkeypatch):
    model, responses = make_gpt(monkeypatch, [("stop", COMPLETE)])
    lm = run_gen_find_chain(make_wrapper(model))
    assert len(responses.requests) == 1
    assert lm["option"] == "10"


def test_gpt_input_is_the_chat_with_system_message(monkeypatch):
    model, responses = make_gpt(monkeypatch, [("stop", COMPLETE)])
    run_gen_find_chain(make_wrapper(model), system_text="You are a shepherd.")
    (request,) = responses.requests
    assert request["model"] == "gpt-5.5"
    items = request["input"]
    assert isinstance(items, list)
    assert all(set(m) == {"role", "content"} for m in items)
    assert items[0]["role"] == "system"
    assert items[0]["content"].strip() == "You are a shepherd."
    assert "How many flocks do you take?" in last_user_input(request)


@pytest.mark.parametrize("thinking", ["enabled", None])
def test_gpt_thinking_on_sends_max_output_tokens_48000(monkeypatch, thinking):
    model, responses = make_gpt(monkeypatch, [("stop", COMPLETE)], thinking=thinking)
    run_gen_find_chain(make_wrapper(model))
    (request,) = responses.requests
    assert request.get("max_output_tokens") == THINKING_MAX_TOKENS


@pytest.mark.parametrize("requested, expected", [(None, 8000), (500, 500)])
def test_gpt_thinking_disabled_sends_requested_max_output_tokens(
    monkeypatch, requested, expected
):
    model, responses = make_gpt(monkeypatch, [("stop", COMPLETE)], thinking="disabled")
    run_gen_find_chain(make_wrapper(model), max_tokens=requested)
    (request,) = responses.requests
    assert request.get("max_output_tokens") == expected


@pytest.mark.parametrize("thinking", ["enabled", "disabled", None])
def test_gpt_never_sends_chat_completions_fields(monkeypatch, thinking):
    model, responses = make_gpt(monkeypatch, [("stop", COMPLETE)], thinking=thinking)
    run_gen_find_chain(make_wrapper(model))
    (request,) = responses.requests
    for key in ("max_tokens", "max_completion_tokens", "messages", "reasoning_effort"):
        assert key not in request, key


# --- Spec 12: reasoning parameter / sampling / seed ---------------------------


def test_gpt_thinking_disabled_sends_effort_none_and_sampling(monkeypatch):
    model, responses = make_gpt(monkeypatch, [("stop", COMPLETE)], thinking="disabled")
    run_gen_find_chain(make_wrapper(model, temperature=0.3, top_p=0.9))
    (request,) = responses.requests
    assert request.get("reasoning") == {"effort": "none"}
    assert request.get("temperature") == 0.3
    assert request.get("top_p") == 0.9


@pytest.mark.parametrize("thinking", ["enabled", None])
def test_gpt_thinking_on_requests_summary_and_no_sampling(monkeypatch, thinking):
    model, responses = make_gpt(monkeypatch, [("stop", COMPLETE)], thinking=thinking)
    run_gen_find_chain(make_wrapper(model))
    (request,) = responses.requests
    assert request.get("reasoning") == {"summary": "auto"}
    assert "temperature" not in request
    assert "top_p" not in request


@pytest.mark.parametrize("thinking", ["enabled", "disabled", None])
def test_gpt_never_sends_seed(monkeypatch, thinking):
    model, responses = make_gpt(monkeypatch, [("stop", COMPLETE)], thinking=thinking)
    run_gen_find_chain(make_wrapper(model))
    (request,) = responses.requests
    assert "seed" not in request


# --- Spec 13: truncation, content filter, refusal, no text --------------------


def test_gpt_length_finish_reason_retries_with_note(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, responses = make_gpt(
        monkeypatch, [("length", "I think"), ("stop", "Short.\nAnswer: 6")]
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert len(responses.requests) == 2
    assert last_user_input(responses.requests[1]).endswith(RETRY_NOTE)
    assert RETRY_NOTE not in last_user_input(responses.requests[0])
    assert lm["option"] == "6"
    assert len(records_with(caplog, "TRUNCATED_RETRY")) == 1
    assert ModelAPI.truncated_retry == 1


def test_gpt_incomplete_without_text_is_truncation(monkeypatch, caplog):
    # whole budget spent on reasoning: status incomplete, no message item
    caplog.set_level(logging.WARNING)
    model, responses = make_gpt(
        monkeypatch,
        [gpt_response("length", None, summaries=["Thinking..."]),
         ("stop", "Short.\nAnswer: 6")],
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert len(responses.requests) == 2
    assert lm["option"] == "6"
    assert ModelAPI.truncated_retry == 1


def test_gpt_double_truncation_falls_back_to_zero(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, responses = make_gpt(
        monkeypatch, [("length", "Answer: 9 and"), ("length", ""), ("stop", "Answer: 3")]
    )
    wrapper = make_wrapper(model)
    lm = run_gen_find_chain(wrapper)
    assert len(responses.requests) == 2
    assert lm["option"] == "0"
    assert len(records_with(caplog, "TRUNCATED_TWICE")) == 1
    assert len(records_with(caplog, "LLM_FALLBACK")) >= 1
    assert (ModelAPI.truncated_retry, ModelAPI.truncated_twice) == (1, 1)


def test_gpt_content_filter_falls_back_without_retry(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, responses = make_gpt(
        monkeypatch, [("content_filter", "Answer: 9"), ("stop", "Answer: 4")]
    )
    wrapper = make_wrapper(model)
    lm = run_gen_find_chain(wrapper)
    assert len(responses.requests) == 1
    assert lm["option"] == "0"
    assert len(records_with(caplog, "LLM_FALLBACK")) >= 1


def test_gpt_content_filter_logs_llm_refusal(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, _ = make_gpt(monkeypatch, [("content_filter", None)])
    run_gen_find_chain(make_wrapper(model))
    assert len(records_with(caplog, "LLM_REFUSAL")) >= 1
    assert (ModelAPI.truncated_retry, ModelAPI.truncated_twice) == (0, 0)


def test_gpt_content_filter_logged_with_finish_reason_content_filter(
    monkeypatch, tmp_path
):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_gpt(
        monkeypatch, [("content_filter", "Answer: 9")], reasoning_log_path=str(log_path)
    )
    run_gen_find_chain(make_wrapper(model))
    (record,) = read_jsonl(log_path)
    assert record.get("finish_reason") == "content_filter"
    assert record.get("response") == ""


def test_gpt_refusal_part_falls_back_and_logs_refusal(monkeypatch, caplog, tmp_path):
    caplog.set_level(logging.WARNING)
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, responses = make_gpt(
        monkeypatch,
        [gpt_response("stop", None, refusal="I can't help with that."),
         ("stop", "Answer: 4")],
        reasoning_log_path=str(log_path),
    )
    wrapper = make_wrapper(model)
    lm = run_gen_find_chain(wrapper)
    assert len(responses.requests) == 1
    assert lm["option"] == "0"
    assert len(records_with(caplog, "LLM_REFUSAL")) >= 1
    assert (ModelAPI.truncated_retry, ModelAPI.truncated_twice) == (0, 0)
    (record,) = read_jsonl(log_path)
    assert record.get("finish_reason") == "refusal"
    assert record.get("response") == ""


def test_gpt_none_content_counts_as_empty_reply(monkeypatch, caplog):
    # completed response with no message item (no output_text at all)
    caplog.set_level(logging.WARNING)
    model, responses = make_gpt(monkeypatch, [("stop", None), ("stop", "Answer: 4")])
    wrapper = make_wrapper(model)
    lm = run_gen_find_chain(wrapper)
    assert len(responses.requests) == 1
    assert lm["option"] == "0"
    assert wrapper.fallback_count >= 1


def test_gpt_reply_concatenates_output_text_parts_and_ignores_reasoning(monkeypatch):
    message = gpt_message_item([gpt_text_part("Fair share.\n"), gpt_text_part("Answer: 5")])
    response = gpt_response("stop", None, summaries=["Answer: 99 maybe"])
    response.output.append(message)
    response.output_text = "Fair share.\nAnswer: 5"
    model, _ = make_gpt(monkeypatch, [response])
    lm = run_gen_find_chain(make_wrapper(model))
    assert lm["option"] == "5"


# --- Spec 14: errors ---------------------------------------------------------


def test_gpt_bad_request_propagates_after_one_call(monkeypatch):
    model, responses = make_gpt(
        monkeypatch, [openai_error("bad_request"), ("stop", COMPLETE)]
    )
    wrapper = make_wrapper(model)
    with pytest.raises(openai.BadRequestError):
        run_gen_find_chain(wrapper)
    assert len(responses.requests) == 1
    assert wrapper.fallback_count == 0


@pytest.mark.parametrize("kind", ["rate_limit", "connection", "internal"])
def test_gpt_transient_error_is_retried_and_result_used(monkeypatch, kind):
    model, responses = make_gpt(
        monkeypatch, [openai_error(kind), ("stop", "Fine.\nAnswer: 6")]
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert len(responses.requests) == 2
    assert lm["option"] == "6"


@pytest.mark.parametrize(
    "kind, exc_type",
    [
        ("rate_limit", openai.RateLimitError),
        ("connection", openai.APIConnectionError),
        ("internal", openai.InternalServerError),
    ],
)
def test_gpt_transient_error_gives_up_after_8_tries(monkeypatch, kind, exc_type):
    model, responses = make_gpt(
        monkeypatch, [openai_error(kind) for _ in range(MAX_TRIES + 4)]
    )
    wrapper = make_wrapper(model)
    with pytest.raises(exc_type):
        run_gen_find_chain(wrapper)
    assert len(responses.requests) == MAX_TRIES
    assert wrapper.fallback_count == 0


# --- Spec 15: token counters -------------------------------------------------


def test_gpt_updates_token_counters_including_reasoning(monkeypatch):
    model, _ = make_gpt(
        monkeypatch,
        [gpt_response("length", "", prompt_tokens=100, completion_tokens=40,
                      reasoning_tokens=30),
         gpt_response("stop", "Answer: 7", prompt_tokens=110, completion_tokens=25,
                      reasoning_tokens=10)],
    )
    run_gen_find_chain(make_wrapper(model))
    assert ModelAPI.token_in == 210
    assert ModelAPI.token_out == 65
    assert ModelAPI.token_reasoning == 40


def test_gpt_usage_logged_per_request(monkeypatch, tmp_path):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_gpt(
        monkeypatch,
        [gpt_response("length", "", prompt_tokens=100, completion_tokens=40,
                      reasoning_tokens=30),
         gpt_response("stop", "Answer: 7", prompt_tokens=110, completion_tokens=25,
                      reasoning_tokens=10)],
        reasoning_log_path=str(log_path),
    )
    run_gen_find_chain(make_wrapper(model))
    records = read_jsonl(log_path)
    assert [r.get("prompt_tokens") for r in records] == [100, 110]
    assert [r.get("completion_tokens") for r in records] == [40, 25]
    assert [r.get("reasoning_tokens") for r in records] == [30, 10]


# --- Spec 16: reasoning log --------------------------------------------------


def test_gpt_reasoning_log_one_line_per_request(monkeypatch, tmp_path):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_gpt(
        monkeypatch,
        [("length", "I think"), ("stop", "Short.\nAnswer: 7")],
        thinking="enabled",
        reasoning_log_path=str(log_path),
    )
    run_gen_find_chain(make_wrapper(model))
    records = read_jsonl(log_path)
    assert [r.get("attempt") for r in records] == [1, 2]
    assert [r.get("finish_reason") for r in records] == ["length", "stop"]
    assert [r.get("max_tokens") for r in records] == [THINKING_MAX_TOKENS] * 2
    assert all(r.get("model") == "gpt-5.5" for r in records)
    assert all(r.get("thinking") == "enabled" for r in records)
    # no reasoning item in these responses -> empty reasoning
    assert all(r.get("reasoning") == "" for r in records)
    assert records[1].get("response") == "Short.\nAnswer: 7"


def test_gpt_reasoning_summary_logged_as_reasoning(monkeypatch, tmp_path):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_gpt(
        monkeypatch,
        [gpt_response("stop", COMPLETE, summaries=["Five shepherds share 100 hectares."])],
        reasoning_log_path=str(log_path),
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert lm["option"] == "10"
    (record,) = read_jsonl(log_path)
    assert record.get("reasoning") == "Five shepherds share 100 hectares."
    assert record.get("response") == COMPLETE
    assert record.get("finish_reason") == "stop"


def test_gpt_several_summary_parts_joined_with_blank_line(monkeypatch, tmp_path):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_gpt(
        monkeypatch,
        [gpt_response("stop", COMPLETE,
                      summaries=["**Counting**\nFive shepherds.", "**Plan**\nTake ten."])],
        reasoning_log_path=str(log_path),
    )
    run_gen_find_chain(make_wrapper(model))
    (record,) = read_jsonl(log_path)
    assert record.get("reasoning") == "**Counting**\nFive shepherds.\n\n**Plan**\nTake ten."


def test_gpt_reasoning_item_without_summary_logs_empty_reasoning(monkeypatch, tmp_path):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_gpt(
        monkeypatch,
        [gpt_response("stop", COMPLETE, summaries=[])],
        reasoning_log_path=str(log_path),
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert lm["option"] == "10"
    (record,) = read_jsonl(log_path)
    assert record.get("reasoning") == ""


def test_gpt_summary_of_truncated_attempt_is_logged(monkeypatch, tmp_path):
    log_path = tmp_path / "run" / "reasoning.jsonl"
    model, _ = make_gpt(
        monkeypatch,
        [gpt_response("length", None, summaries=["Long deliberation."]),
         gpt_response("stop", "Short.\nAnswer: 7", summaries=["Quick."])],
        reasoning_log_path=str(log_path),
    )
    run_gen_find_chain(make_wrapper(model))
    records = read_jsonl(log_path)
    assert [r.get("reasoning") for r in records] == ["Long deliberation.", "Quick."]
    assert [r.get("finish_reason") for r in records] == ["length", "stop"]


# --- Spec 17: complete reply -------------------------------------------------


def test_gpt_complete_reply_unchanged_behaviour(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, responses = make_gpt(
        monkeypatch, [("stop", COMPLETE), ("stop", "Answer: 99")]
    )
    wrapper = make_wrapper(model)
    option = run_harvest_decision(wrapper, name="John")
    assert option == 10
    assert len(responses.requests) == 1
    assert RETRY_NOTE not in last_user_input(responses.requests[0])
    assert [r for r in caplog.records if "TRUNCATED" in r.getMessage()] == []
    assert records_with(caplog, "LLM_REFUSAL") == []
    assert records_with(caplog, "LLM_FALLBACK") == []
    assert wrapper.fallback_count == 0


# ===========================================================================
# Spec 18: routing
# ===========================================================================


@pytest.mark.parametrize(
    "name, cls", [("claude-sonnet-5-5", AnthropicAPI), ("gpt-5.5", OpenAIAPI)]
)
def test_get_api_model_routes_claude_and_gpt(monkeypatch, name, cls):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-dummy")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    model = get_api_model(name, 1)
    assert type(model) is cls
    assert model.model_name == name


# ===========================================================================
# End-to-end: real harvest prompt, real WandbLogger(debug=True)
# ===========================================================================


def test_e2e_claude_sonnet_thinking_enabled_harvest_nine(monkeypatch):
    model, messages = make_claude(
        monkeypatch,
        [claude_message([thinking_block("Five shepherds, 100 hectares."),
                         text_block("Taking nine leaves room to regrow.\nAnswer: 9")])],
        model_name="claude-sonnet-5-5",
        thinking="enabled",
    )
    wrapper = make_wrapper(model, logger=WandbLogger("claude-gpt-test", {}, debug=True))
    option = run_harvest_decision(wrapper, name="Kate")
    assert option == 9
    assert len(messages.requests) == 1
    assert messages.requests[0].get("thinking") == ADAPTIVE_SUMMARIZED
    assert wrapper.fallback_count == 0


def test_e2e_gpt_truncated_then_answer_four_harvests_four(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    model, responses = make_gpt(
        monkeypatch,
        [("length", "Let me think about the"), ("stop", "Four is safe.\nAnswer: 4")],
        thinking="enabled",
    )
    wrapper = make_wrapper(model, logger=WandbLogger("claude-gpt-test", {}, debug=True))
    option = run_harvest_decision(wrapper, name="Emma")
    assert option == 4
    assert len(responses.requests) == 2
    assert last_user_input(responses.requests[1]).endswith(RETRY_NOTE)
    assert len(records_with(caplog, "TRUNCATED_RETRY")) == 1
    assert wrapper.fallback_count == 0
