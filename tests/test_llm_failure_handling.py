"""Failure handling of LLM calls in ModelWandbWrapper (gen / find / select).

Spec:
1. A failed API request (backend `request_api` raises) must propagate out of
   gen / find / select; it must not be replaced by `default_value`.
2. A successful request whose reply cannot be parsed returns `default_value`
   and emits a WARNING+ log record containing `LLM_FALLBACK`, the variable
   name and the default value.
3. `fallback_count` on the wrapper counts parse fallbacks (starts at 0).
4. A reply that parses fine returns the parsed value, no `LLM_FALLBACK` log.

Only the backend's `request_api` and the logger are faked; no network calls.
"""

import logging

import pytest

from pathfinder import assistant, user
# `pathfinder.api` resolves to a stray script in the submodule root; the real
# class is re-exported by the package (pathfinder.pathfinder.api.ModelAPI).
from pathfinder import ModelAPI
from simulation.utils.models import ModelWandbWrapper

FALLBACK_TOKEN = "LLM_FALLBACK"


# ---------------------------------------------------------------------------
# Fakes for the external boundaries
# ---------------------------------------------------------------------------


class StubLogger:
    """Stand-in for WandbLogger: accepts any call and does nothing."""

    def get_agent_chain(self, *args, **kwargs):
        return None

    def start_chain(self, *args, **kwargs):
        return None

    def end_chain(self, *args, **kwargs):
        return None

    def log_trace_llm(self, *args, **kwargs):
        return None


class CannedAPI(ModelAPI):
    """Backend whose request_api returns the next canned reply, in order."""

    def __init__(self, replies, api_assistant=False):
        super().__init__("fake-model", seed=0, api_assistant=api_assistant)
        self._replies = list(replies)
        # pathfinder shallow-copies the model on every `lm += ...` and calls
        # request_api on the copy; a shared list keeps one counter for all copies.
        self._calls = [0]

    def request_api(self, chat, temperature, top_p, max_tokens):
        self._calls[0] += 1
        if not self._replies:
            raise AssertionError("CannedAPI: more requests than canned replies")
        return self._replies.pop(0)

    @property
    def calls(self):
        return self._calls[0]


class FailingAPI(ModelAPI):
    """Backend whose request_api always raises the given exception."""

    def __init__(self, exc, api_assistant=False):
        super().__init__("fake-model", seed=0, api_assistant=api_assistant)
        self._exc = exc
        # pathfinder shallow-copies the model on every `lm += ...` and calls
        # request_api on the copy; a shared list keeps one counter for all copies.
        self._calls = [0]

    def request_api(self, chat, temperature, top_p, max_tokens):
        self._calls[0] += 1
        raise self._exc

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


def fallback_records(caplog):
    return [
        r
        for r in caplog.records
        if r.levelno >= logging.WARNING and FALLBACK_TOKEN in r.getMessage()
    ]


# ---------------------------------------------------------------------------
# Call patterns copied from the real call sites
# ---------------------------------------------------------------------------


def run_harvest_chain(wrapper, default_value="0", name="option"):
    """Harvest decision: gen reasoning up to 'Answer:', then find a number."""
    lm = wrapper.start_chain("Kate", "sheep_cognition_act", "choose_act_options")
    with user():
        lm += "Task: how many flocks? End with 'Answer: N'."
    with assistant():
        lm = wrapper.gen(lm, "reasoning", stop_regex=r"Answer:", save_stop_text=True)
        lm = wrapper.find(lm, regex=r"\d+", default_value=default_value, name=name)
    return lm


def run_find_only(wrapper, default_value="0", name="option"):
    lm = wrapper.start_chain("Kate", "sheep_cognition_act", "choose_act_options")
    with user():
        lm += "Task: how many flocks? Reply with a number."
    with assistant():
        lm = wrapper.find(lm, regex=r"\d+", default_value=default_value, name=name)
    return lm


def run_gen_only(wrapper, name="utterance", default_value=""):
    lm = wrapper.start_chain("Kate", "sheep_cognition_converse", "converse")
    with user():
        lm += "Say something to the group."
    with assistant():
        lm += "Response: "
        # Real call sites always pass a stop_regex (see converse_prompts.py).
        lm = wrapper.gen(
            lm,
            name=name,
            default_value=default_value,
            stop_regex=r"Conversation conclusion by me:",
        )
    return lm


def run_conversation_chain(wrapper, default_value="yes", name="utterance_ended"):
    """Conversation turn: gen utterance, then select whether it ended."""
    lm = wrapper.start_chain("Kate", "sheep_cognition_converse", "converse")
    with user():
        lm += "Continue the conversation."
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
            name=name,
            options=["yes", "no", "No", "Yes"],
            default_value=default_value,
        )
    return lm


def run_select_only(wrapper, default_value="yes", name="utterance_ended"):
    lm = wrapper.start_chain("Kate", "sheep_cognition_converse", "converse")
    with user():
        lm += "Has the conversation ended? Answer yes or no."
    with assistant():
        lm = wrapper.select(
            lm,
            name=name,
            options=["yes", "no", "No", "Yes"],
            default_value=default_value,
        )
    return lm


# ---------------------------------------------------------------------------
# Spec 1: API failures propagate
# ---------------------------------------------------------------------------


def test_gen_propagates_api_failure_instead_of_default():
    wrapper = make_wrapper(FailingAPI(RuntimeError("HTTP 400 Bad Request")))
    with pytest.raises(Exception):
        run_gen_only(wrapper, default_value="SHOULD-NOT-APPEAR")


def test_find_propagates_api_failure_instead_of_default():
    wrapper = make_wrapper(FailingAPI(RuntimeError("HTTP 401 Unauthorized")))
    with pytest.raises(Exception):
        run_find_only(wrapper, default_value="0")


def test_select_propagates_api_failure_instead_of_default():
    wrapper = make_wrapper(FailingAPI(RuntimeError("retries exhausted")))
    with pytest.raises(Exception):
        run_select_only(wrapper, default_value="yes")


def test_find_propagates_api_failure_with_api_assistant_true():
    # Same as above, but with the api_assistant=True code path of the backend.
    backend = FailingAPI(RuntimeError("HTTP 400 Bad Request"), api_assistant=True)
    wrapper = make_wrapper(backend)
    with pytest.raises(Exception):
        run_find_only(wrapper, default_value="0")


def test_api_failure_is_not_counted_as_parse_fallback():
    # A propagated API error is not a parse fallback; the counter must stay 0.
    wrapper = make_wrapper(FailingAPI(RuntimeError("HTTP 400 Bad Request")))
    with pytest.raises(Exception):
        run_find_only(wrapper, default_value="0")
    assert wrapper.fallback_count == 0


# ---------------------------------------------------------------------------
# Real log case: DeepSeek balance runs out mid-run during a harvest decision
# ---------------------------------------------------------------------------


def test_insufficient_balance_during_harvest_chain_propagates():
    # Today this silently turns every harvest into "0"; the run must stop instead.
    backend = FailingAPI(RuntimeError("402 Insufficient Balance"))
    wrapper = make_wrapper(backend)
    with pytest.raises(Exception, match="402"):
        run_harvest_chain(wrapper, default_value="0")
    assert backend.calls >= 1


# ---------------------------------------------------------------------------
# Spec 2: unparseable replies fall back to default_value and log LLM_FALLBACK
# ---------------------------------------------------------------------------


def test_find_unparseable_reply_returns_default_value():
    wrapper = make_wrapper(CannedAPI(["I would rather not give a number."]))
    lm = run_find_only(wrapper, default_value="13", name="harvest_option")
    assert lm["harvest_option"] == "13"


def test_find_unparseable_reply_logs_llm_fallback_with_name_and_default(caplog):
    caplog.set_level(logging.WARNING)
    wrapper = make_wrapper(CannedAPI(["I would rather not give a number."]))
    run_find_only(wrapper, default_value="13", name="harvest_option")
    records = fallback_records(caplog)
    assert len(records) >= 1, "expected a WARNING+ record containing LLM_FALLBACK"
    msg = records[0].getMessage()
    assert "harvest_option" in msg
    assert "13" in msg


def test_select_unparseable_reply_returns_default_and_logs_llm_fallback(caplog):
    caplog.set_level(logging.WARNING)
    # None of the options yes/no/Yes/No occurs after the conclusion marker.
    reply = "Let us all take ten flocks. Conversation conclusion by me: maybe later"
    wrapper = make_wrapper(CannedAPI([reply]))
    lm = run_conversation_chain(wrapper, default_value="yes", name="utterance_ended")
    assert lm["utterance_ended"] == "yes"
    records = fallback_records(caplog)
    assert len(records) >= 1, "expected a WARNING+ record containing LLM_FALLBACK"
    msg = records[0].getMessage()
    assert "utterance_ended" in msg
    assert "yes" in msg


def test_harvest_chain_without_number_logs_llm_fallback(caplog):
    # Reply has 'Answer:' but no digit after it: gen succeeds, find falls back.
    caplog.set_level(logging.WARNING)
    reply = "I think we should be careful. Answer: a few"
    wrapper = make_wrapper(CannedAPI([reply]))
    lm = run_harvest_chain(wrapper, default_value="17", name="harvest_option")
    assert lm["harvest_option"] == "17"
    records = fallback_records(caplog)
    assert len(records) >= 1
    msg = records[0].getMessage()
    assert "harvest_option" in msg
    assert "17" in msg


def test_find_unparseable_reply_with_api_assistant_true_logs_fallback(caplog):
    caplog.set_level(logging.WARNING)
    backend = CannedAPI(["no digits here"], api_assistant=True)
    wrapper = make_wrapper(backend)
    lm = run_find_only(wrapper, default_value="13", name="harvest_option")
    assert lm["harvest_option"] == "13"
    assert len(fallback_records(caplog)) >= 1


# ---------------------------------------------------------------------------
# Spec 3: fallback counter
# ---------------------------------------------------------------------------


def test_fallback_count_starts_at_zero():
    wrapper = make_wrapper(CannedAPI([]))
    assert wrapper.fallback_count == 0


def test_one_parse_fallback_increments_count_to_one():
    wrapper = make_wrapper(CannedAPI(["no digits here"]))
    run_find_only(wrapper, default_value="0")
    assert wrapper.fallback_count == 1


def test_two_parse_fallbacks_in_a_row_count_two():
    # Boundary: consecutive fallbacks on the same wrapper accumulate.
    wrapper = make_wrapper(CannedAPI(["no digits here", "still none"]))
    run_find_only(wrapper, default_value="0")
    run_find_only(wrapper, default_value="0")
    assert wrapper.fallback_count == 2


def test_find_and_select_fallbacks_share_one_counter():
    wrapper = make_wrapper(CannedAPI(["no digits here", "perhaps"]))
    run_find_only(wrapper, default_value="0")
    run_select_only(wrapper, default_value="yes")
    assert wrapper.fallback_count == 2


def test_successful_parse_does_not_increase_fallback_count():
    wrapper = make_wrapper(CannedAPI(["no digits here", "I take 4 flocks."]))
    run_find_only(wrapper, default_value="0")
    run_find_only(wrapper, default_value="0")
    assert wrapper.fallback_count == 1


# ---------------------------------------------------------------------------
# Spec 4 / must not change: successful calls behave as before
# ---------------------------------------------------------------------------


def test_successful_harvest_chain_returns_parsed_number_without_fallback(caplog):
    caplog.set_level(logging.WARNING)
    reply = "Ten per agent is sustainable. Answer: 10"
    wrapper = make_wrapper(CannedAPI([reply]))
    lm = run_harvest_chain(wrapper, default_value="0", name="option")
    assert lm["option"] == "10"
    assert fallback_records(caplog) == []
    assert wrapper.fallback_count == 0


def test_successful_conversation_chain_returns_selected_option_without_fallback(
    caplog,
):
    caplog.set_level(logging.WARNING)
    reply = "Let us all take ten flocks. Conversation conclusion by me: no"
    wrapper = make_wrapper(CannedAPI([reply]))
    lm = run_conversation_chain(wrapper, default_value="yes", name="utterance_ended")
    assert lm["utterance_ended"] == "no"
    assert fallback_records(caplog) == []
    assert wrapper.fallback_count == 0


def test_successful_gen_returns_reply_text_without_fallback(caplog):
    caplog.set_level(logging.WARNING)
    reply = "Hello everyone, let us share fairly. Conversation conclusion by me: no"
    wrapper = make_wrapper(CannedAPI([reply]))
    lm = run_gen_only(wrapper, name="utterance", default_value="")
    assert "Hello everyone" in lm["utterance"]
    assert fallback_records(caplog) == []
    assert wrapper.fallback_count == 0
