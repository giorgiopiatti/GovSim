"""Adversarial tests for decision D4 (LLM failure handling in ModelWandbWrapper).

These attack runtime conditions not covered by tests/test_llm_failure_handling.py:
the real WandbLogger on the fallback path, backends that return None or an empty
reply, and the real logger on the API-error path. No network calls: only the
backend's request_api is faked; WandbLogger runs with wandb in disabled mode.
"""

import logging

import pytest

from pathfinder import ModelAPI, assistant, user
from simulation.utils.logger import WandbLogger
from simulation.utils.models import ModelWandbWrapper

FALLBACK_TOKEN = "LLM_FALLBACK"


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
    """request_api returns the next canned reply (may be None or "")."""

    def __init__(self, replies, api_assistant=False):
        super().__init__("fake-model", seed=0, api_assistant=api_assistant)
        self._replies = list(replies)
        self._calls = [0]  # shared across pathfinder's shallow copies

    def request_api(self, chat, temperature, top_p, max_tokens):
        self._calls[0] += 1
        if not self._replies:
            raise AssertionError("CannedAPI: more requests than canned replies")
        return self._replies.pop(0)

    @property
    def calls(self):
        return self._calls[0]


class FailingAPI(ModelAPI):
    def __init__(self, exc):
        super().__init__("fake-model", seed=0, api_assistant=False)
        self._exc = exc

    def request_api(self, chat, temperature, top_p, max_tokens):
        raise self._exc


def make_wrapper(backend, logger=None):
    return ModelWandbWrapper(
        backend,
        render=False,
        wanbd_logger=logger if logger is not None else StubLogger(),
        temperature=0.0,
        top_p=1.0,
        seed=0,
        is_api=True,
    )


def real_wandb_logger():
    # debug=True -> wandb.init(mode="disabled"): no network, but the real
    # log_trace_llm (which builds wandb trace_tree.Trace spans) is exercised.
    return WandbLogger("adversarial-test", {}, debug=True)


def fallback_records(caplog):
    return [
        r
        for r in caplog.records
        if r.levelno >= logging.WARNING and FALLBACK_TOKEN in r.getMessage()
    ]


def run_find_only(wrapper, default_value="0", name="option"):
    lm = wrapper.start_chain("Kate", "sheep_cognition_act", "choose_act_options")
    with user():
        lm += "Task: how many flocks? Reply with a number."
    with assistant():
        lm = wrapper.find(lm, regex=r"\d+", default_value=default_value, name=name)
    return lm


def run_harvest_chain(wrapper, default_value="0", name="option"):
    lm = wrapper.start_chain("Kate", "sheep_cognition_act", "choose_act_options")
    with user():
        lm += "Task: how many flocks? End with 'Answer: N'."
    with assistant():
        lm = wrapper.gen(lm, "reasoning", stop_regex=r"Answer:", save_stop_text=True)
        lm = wrapper.find(lm, regex=r"\d+", default_value=default_value, name=name)
    return lm


def test_parse_fallback_with_real_wandb_logger_returns_default_instead_of_crashing():
    # Attack: the wrapper now reports status="FALLBACK" to log_trace_llm. The real
    # WandbLogger passes it to wandb trace_tree.Trace, which only accepts
    # SUCCESS/ERROR. The old `return` in `finally` no longer swallows that error,
    # so every unparseable reply could crash a real run.
    wrapper = make_wrapper(CannedAPI(["I would rather not give a number."]),
                           logger=real_wandb_logger())
    lm = run_find_only(wrapper, default_value="13", name="harvest_option")
    assert lm["harvest_option"] == "13"
    assert wrapper.fallback_count == 1


def test_none_reply_from_backend_falls_back_to_default_instead_of_crashing():
    # Attack: OpenAI/Azure backends return `message.content`, which is None on
    # refusals / content filter. A reply arrived but holds nothing parseable;
    # D4 says that is a fallback, but None hits regex/str ops as a TypeError,
    # which is not ParseError and stops the run.
    wrapper = make_wrapper(CannedAPI([None]))
    lm = run_find_only(wrapper, default_value="13", name="harvest_option")
    assert lm["harvest_option"] == "13"
    assert wrapper.fallback_count == 1


def test_empty_reply_in_harvest_chain_is_counted_as_fallback_without_second_request(
    caplog,
):
    # Attack: an empty (truncated) reply makes gen succeed with "", then find sees
    # empty text_to_consume and silently issues a SECOND paid request. If that one
    # parses, the empty reply never shows up in fallback_count / LLM_FALLBACK.
    caplog.set_level(logging.WARNING)
    backend = CannedAPI(["", "Answer: 7"])
    wrapper = make_wrapper(backend)
    lm = run_harvest_chain(wrapper, default_value="0", name="harvest_option")
    assert backend.calls == 1, "empty reply triggered a hidden second API request"
    assert lm["harvest_option"] == "0"
    assert wrapper.fallback_count == 1
    assert len(fallback_records(caplog)) >= 1


def test_successful_find_with_real_wandb_logger_returns_parsed_value():
    # Attack: removing the try/finally means logger errors on the SUCCESS path
    # would now propagate too; check the real logger accepts the success trace.
    wrapper = make_wrapper(CannedAPI(["I take 4 flocks."]), logger=real_wandb_logger())
    lm = run_find_only(wrapper, default_value="0", name="harvest_option")
    assert lm["harvest_option"] == "4"
    assert wrapper.fallback_count == 0


def test_api_error_with_real_wandb_logger_surfaces_original_exception():
    # Attack: with the real logger in place, the propagated error must be the
    # backend's own (e.g. 402 balance), not masked by a logging/trace error.
    wrapper = make_wrapper(FailingAPI(RuntimeError("402 Insufficient Balance")),
                           logger=real_wandb_logger())
    with pytest.raises(RuntimeError, match="402 Insufficient Balance"):
        run_find_only(wrapper, default_value="0")
    assert wrapper.fallback_count == 0
