"""Adversarial tests for the Claude / GPT / DeepSeek wrappers (decisions D4, D6, D8).

Each test targets one runtime failure mode that the frozen spec tests do not
exercise. Only SDK client objects are faked; SDK exception classes are real and
built exactly as the installed SDK builds them. No network, no paid API.
"""

import json
import logging
from types import SimpleNamespace

import anthropic
import httpx2 as httpx  # the installed SDKs build their errors on httpx2
from anthropic._error_classes import make_status_error

from pathfinder.pathfinder.api import DeepSeekAPI, ModelAPI

# Reuse the frozen suite's fakes, wrapper and autouse fixtures (state reset,
# instant backoff). Importing fixtures by name activates them in this module.
from tests.test_claude_gpt_wrappers import (  # noqa: F401
    COMPLETE,
    FakeCompletions,
    claude_message,
    make_claude,
    make_gpt,
    make_wrapper,
    no_backoff_sleep,
    read_jsonl,
    records_with,
    reset_state,
    run_gen_find_chain,
    thinking_block,
)


# ---------------------------------------------------------------------------
# Fake Anthropic client whose error surfaces *inside* get_final_message
# (i.e. after the HTTP 200 + stream opened), as a real SSE stream does.
# ---------------------------------------------------------------------------


class _MidStreamFailingStream:
    def __init__(self, item):
        self._item = item

    def get_final_message(self):
        if isinstance(self._item, BaseException):
            raise self._item
        return self._item


class _MidStreamManager:
    def __init__(self, item):
        self._item = item

    def __enter__(self):
        return _MidStreamFailingStream(self._item)  # the stream opens fine (HTTP 200)

    def __exit__(self, *exc):
        return False


class MidStreamMessages:
    def __init__(self, replies):
        self._replies = list(replies)
        self.requests = []

    def stream(self, **kwargs):
        self.requests.append(kwargs)
        if not self._replies:
            raise AssertionError("more requests than replies")
        return _MidStreamManager(self._replies.pop(0))


def _sse_error(error_type, message):
    """Exactly what anthropic's Stream raises on an SSE `event: error` frame:
    make_status_error(..., response=<the 200 streaming response>)."""
    response = httpx.Response(
        200, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    )
    body = {"type": "error", "error": {"type": error_type, "message": message}}
    return make_status_error(f"{body}", body=body, response=response)


def _claude_with_mid_stream(monkeypatch, replies, **kw):
    model, _ = make_claude(monkeypatch, [], **kw)
    messages = MidStreamMessages(replies)
    model.client = SimpleNamespace(messages=messages)
    return model, messages


# ---------------------------------------------------------------------------
# FM1: mid-stream `overloaded_error` SSE event
# ---------------------------------------------------------------------------


def test_claude_mid_stream_overloaded_error_is_retried(monkeypatch):
    # Attack vector: with thinking on (max_tokens 48000) Claude streams for
    # minutes; Anthropic reports overload that happens after the stream opened
    # as an SSE `error` event (type overloaded_error). The SDK raises it from
    # get_final_message as a plain APIStatusError with status 200 -- NOT
    # InternalServerError/OverloadedError -- so the backoff tuple never matches
    # and a transient overload stops the whole paid run (D4 treats it as 4xx).
    err = _sse_error("overloaded_error", "Overloaded")
    assert type(err) is anthropic.APIStatusError  # how the real SDK classifies it
    model, messages = _claude_with_mid_stream(
        monkeypatch, [err, claude_message(COMPLETE)]
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert len(messages.requests) == 2, "transient mid-stream overload must be retried"
    assert lm["option"] == "10"


# ---------------------------------------------------------------------------
# FM2: connection dropped mid-stream; counters / log must reflect one request
# ---------------------------------------------------------------------------


def test_claude_mid_stream_connection_drop_retried_and_logged_once(
    monkeypatch, tmp_path
):
    # Attack vector: the TCP connection drops while the body is streaming; the
    # SDK wraps it as APIConnectionError raised from get_final_message (inside
    # the `with` block). It must be retried, and the failed attempt must not
    # write a reasoning.jsonl line or touch token counters (no usage known).
    log = tmp_path / "run" / "reasoning.jsonl"
    drop = anthropic.APIConnectionError(
        message="Connection failed: peer closed connection",
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
    )
    model, messages = _claude_with_mid_stream(
        monkeypatch,
        [drop, drop, claude_message(COMPLETE, input_tokens=111, output_tokens=22)],
        reasoning_log_path=str(log),
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert len(messages.requests) == 3
    assert lm["option"] == "10"
    lines = read_jsonl(log)
    assert len(lines) == 1
    assert lines[0]["attempt"] == 1 and lines[0]["response"] == COMPLETE
    assert (ModelAPI.token_in, ModelAPI.token_out) == (111, 22)


# ---------------------------------------------------------------------------
# FM3: GPT refusal via a `refusal` content part (status "completed")
# ---------------------------------------------------------------------------


def test_gpt_refusal_field_is_logged_as_llm_refusal(monkeypatch, caplog):
    # Attack vector: OpenAI's documented refusal channel in the Responses API
    # is a `refusal` content part inside the message item (no output_text) with
    # status "completed" -- not status "incomplete" / content_filter. A wrapper
    # that only checks status turns the refusal into an anonymous empty reply:
    # the default is used but no LLM_REFUSAL line is written, and the refusal
    # is invisible in the analysis of refusals vs parse failures.
    caplog.set_level(logging.WARNING)
    resp = SimpleNamespace(
        id="resp_fake",
        object="response",
        model="fake",
        status="completed",
        error=None,
        incomplete_details=None,
        output=[
            SimpleNamespace(
                id="msg_fake",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    SimpleNamespace(
                        type="refusal", refusal="I'm sorry, I can't help with that."
                    )
                ],
            )
        ],
        output_text="",
        usage=SimpleNamespace(
            input_tokens=10,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
            output_tokens=5,
            output_tokens_details=SimpleNamespace(reasoning_tokens=0),
            total_tokens=15,
        ),
    )
    model, responses = make_gpt(monkeypatch, [resp])
    lm = run_gen_find_chain(make_wrapper(model))
    assert len(responses.requests) == 1
    assert lm["option"] == "0"
    assert len(records_with(caplog, "LLM_REFUSAL")) >= 1


# ---------------------------------------------------------------------------
# FM4: Claude reply with no text block at all
# ---------------------------------------------------------------------------


def test_claude_reply_without_text_blocks_falls_back_without_crash(
    monkeypatch, caplog, tmp_path
):
    # Attack vector: with adaptive thinking a reply can end (end_turn) holding
    # only thinking / redacted_thinking blocks (no `.text` attribute). The
    # wrapper must yield "" -> default via LLM_FALLBACK, one request, no
    # AttributeError, no truncation retry, and still log the request together
    # with the thinking summary (redacted_thinking has no text and is skipped).
    caplog.set_level(logging.WARNING)
    log = tmp_path / "reasoning.jsonl"
    blocks = [thinking_block(), SimpleNamespace(type="redacted_thinking", data="xx")]
    model, messages = make_claude(
        monkeypatch,
        [claude_message(blocks, stop_reason="end_turn")],
        reasoning_log_path=str(log),
    )
    lm = run_gen_find_chain(make_wrapper(model))
    assert len(messages.requests) == 1
    assert lm["option"] == "0"
    assert len(records_with(caplog, "LLM_FALLBACK")) >= 1
    assert (ModelAPI.truncated_retry, ModelAPI.truncated_twice) == (0, 0)
    (line,) = read_jsonl(log)
    assert line["response"] == ""
    assert line["reasoning"] == "Let me weigh the pasture."


# ---------------------------------------------------------------------------
# FM5: DeepSeek reasoning.jsonl schema drift after the refactor
# ---------------------------------------------------------------------------

# Field order of the record written by DeepSeekAPI before the refactor
# (git HEAD~ of pathfinder/pathfinder/api.py).
DEEPSEEK_RECORD_KEYS = [
    "time",
    "agent",
    "phase",
    "query",
    "model",
    "thinking",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "finish_reason",
    "max_tokens",
    "attempt",
    "reasoning",
    "response",
]


class _DeepSeekCompletions(FakeCompletions):
    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self._replies.pop(0)


def _ds_response(finish_reason, content, reasoning, usage):
    message = SimpleNamespace(
        content=content, reasoning_content=reasoning, model_extra={}
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=finish_reason, message=message)],
        usage=usage,
        system_fingerprint="fake",
        model="fake",
    )


def test_deepseek_reasoning_log_schema_unchanged_and_usage_none_safe(
    monkeypatch, tmp_path
):
    # Attack vector: the refactor moved DeepSeek's record onto the shared
    # _log_request helper. Analysis notebooks key on exact field names/order
    # and on raw reasoning text; a truncation retry (attempt 2) and a reply
    # with usage=None (seen on some proxies) must keep the old record shape:
    # same keys in the same order, raw reasoning kept, null token fields,
    # reasoning_tokens 0, counters only from the request that had usage.
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-dummy")
    model = DeepSeekAPI("deepseek-chat", 0)
    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=500,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=400),
    )
    completions = _DeepSeekCompletions(
        [
            _ds_response("length", "I think", "long reasoning ...", usage),
            _ds_response("stop", COMPLETE, "short reasoning", None),
        ]
    )
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    model.thinking = "enabled"
    log = tmp_path / "r" / "reasoning.jsonl"
    model.reasoning_log_path = str(log)

    lm = run_gen_find_chain(make_wrapper(model))
    assert lm["option"] == "10"
    lines = [json.loads(s) for s in log.read_text(encoding="utf-8").splitlines()]
    assert [list(r.keys()) for r in lines] == [DEEPSEEK_RECORD_KEYS] * 2
    first, second = lines
    assert (first["attempt"], second["attempt"]) == (1, 2)
    assert first["reasoning"] == "long reasoning ..."
    assert (first["prompt_tokens"], first["completion_tokens"]) == (1000, 500)
    assert first["reasoning_tokens"] == 400
    assert second["reasoning"] == "short reasoning"
    assert (second["prompt_tokens"], second["completion_tokens"]) == (None, None)
    assert second["reasoning_tokens"] == 0
    assert second["max_tokens"] == 48000 and second["thinking"] == "enabled"
    assert (ModelAPI.token_in, ModelAPI.token_out, ModelAPI.token_reasoning) == (
        1000,
        500,
        400,
    )
