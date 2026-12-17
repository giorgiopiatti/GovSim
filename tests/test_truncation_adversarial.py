"""Adversarial tests for the truncation retry (decisions D6 / D6a / D6b).

Each test attacks one runtime failure mode of the implementation. Only the
OpenAI client object is faked (no network, no paid API).
"""

import copy
import json
import logging
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from pathfinder import assistant, user

# real modules live one level deeper (see tests/test_llm_failure_handling.py)
from pathfinder.pathfinder.api import DeepSeekAPI, ModelAPI, OpenAIAPI
from pathfinder.pathfinder.loader import get_api_model
from simulation.scenarios.sheep.agents.persona_v3.cognition import (
    utils as sheep_cognition_utils,
)
from simulation.utils.models import ModelWandbWrapper

NOTE_FRAGMENT = "Your previous answer was cut off"
THREAT_SENTENCE = "If this answer is cut off again, it will count as no answer."


# ---------------------------------------------------------------------------
# Fake external boundary: the OpenAI client
# ---------------------------------------------------------------------------


class ApiBoom(Exception):
    """Stands in for an openai.APIError raised by the provider."""


def _response(finish_reason, content):
    message = SimpleNamespace(
        content=content, reasoning_content="(hidden)", model_extra={}
    )
    choice = SimpleNamespace(finish_reason=finish_reason, message=message)
    usage = SimpleNamespace(
        prompt_tokens=10,
        completion_tokens=5,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
    )
    return SimpleNamespace(
        choices=[choice], usage=usage, system_fingerprint="fake", model="fake"
    )


class FakeCompletions:
    """Canned replies; an Exception instance in the list is raised instead.

    Shared by all shallow copies of the model, so `requests` sees every request.
    """

    def __init__(self, replies):
        self._replies = list(replies)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        if not self._replies:
            raise AssertionError("FakeCompletions: more requests than canned replies")
        item = self._replies.pop(0)
        if isinstance(item, Exception):
            raise item
        finish_reason, content = item
        return _response(finish_reason, content)


class FakeResponses:
    """client.responses fake (OpenAI Responses API, used by OpenAIAPI).

    Canned (finish_reason, content) pairs: "stop" -> status completed,
    "length" -> status incomplete / max_output_tokens.
    """

    def __init__(self, replies):
        self._replies = list(replies)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        if not self._replies:
            raise AssertionError("FakeResponses: more requests than canned replies")
        finish_reason, content = self._replies.pop(0)
        truncated = finish_reason == "length"
        message = SimpleNamespace(
            id="msg_fake",
            type="message",
            role="assistant",
            status="incomplete" if truncated else "completed",
            content=[SimpleNamespace(type="output_text", text=content, annotations=[])],
        )
        return SimpleNamespace(
            id="resp_fake",
            model="fake",
            status="incomplete" if truncated else "completed",
            error=None,
            incomplete_details=(
                SimpleNamespace(reason="max_output_tokens") if truncated else None
            ),
            output=[message],
            output_text=content,
            usage=SimpleNamespace(
                input_tokens=10,
                output_tokens=5,
                output_tokens_details=SimpleNamespace(reasoning_tokens=0),
            ),
        )


def _install(model, replies):
    completions = FakeCompletions(replies)
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return completions


def make_deepseek(monkeypatch, replies, thinking="enabled", log_path=None):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-dummy")
    model = DeepSeekAPI("deepseek-chat", 0)
    completions = _install(model, replies)
    model.thinking = thinking
    model.reasoning_log_path = log_path
    return model, completions


class StubLogger:
    def get_agent_chain(self, *a, **k):
        return None

    def start_chain(self, *a, **k):
        return None

    def end_chain(self, *a, **k):
        return None

    def log_trace_llm(self, *a, **k):
        return None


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


def run_gen_find_chain(wrapper, agent="Kate", question="How many flocks?"):
    lm = wrapper.start_chain(agent, "sheep_cognition_act", "choose_act_options")
    with user():
        lm += f"{question} End with 'Answer: N'."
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


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    monkeypatch.setattr(ModelAPI, "truncated_retry", 0)
    monkeypatch.setattr(ModelAPI, "truncated_twice", 0)
    monkeypatch.setattr(ModelAPI, "token_in", 0)
    monkeypatch.setattr(ModelAPI, "token_out", 0)
    monkeypatch.setattr(ModelAPI, "token_reasoning", 0)
    monkeypatch.setattr(sheep_cognition_utils, "SYS_VERSION", "v3")
    monkeypatch.setattr(sheep_cognition_utils, "TRUNCATION_PRESSURE", True)


# ---------------------------------------------------------------------------
# 1. Note leaks into the agent's chat / later chains
# ---------------------------------------------------------------------------


def test_retry_note_does_not_leak_into_chat_or_next_chain(monkeypatch):
    # Attack vector: the note is appended to the last user message; if the copy
    # were shallow (or the chat list shared between pathfinder copies), the note
    # would stay in lm.chat and be re-sent in the next chain of the same model
    # (the same wrapper/model serves all five agents).
    model, completions = make_deepseek(
        monkeypatch,
        [
            ("length", "partial"),
            ("stop", "Short.\nAnswer: 7"),
            ("stop", "Fine.\nAnswer: 9"),
        ],
    )
    wrapper = make_wrapper(model)
    lm1 = run_gen_find_chain(wrapper, agent="Kate", question="Q1")
    lm2 = run_gen_find_chain(wrapper, agent="Jack", question="Q2")

    assert lm1["option"] == "7"
    assert lm2["option"] == "9"
    assert all(NOTE_FRAGMENT not in m["content"] for m in lm1.chat)
    assert all(NOTE_FRAGMENT not in m["content"] for m in lm2.chat)
    # the third request (Jack's chain) must carry no note at all
    third = completions.requests[2]["messages"]
    assert all(NOTE_FRAGMENT not in m["content"] for m in third)
    # the base model's chat is untouched too
    assert all(NOTE_FRAGMENT not in m["content"] for m in (model.chat or []))


# ---------------------------------------------------------------------------
# 2. API error on the retry request; attempt state leaking to the next call
# ---------------------------------------------------------------------------


def test_api_error_on_retry_propagates_and_next_call_logs_attempt_1(
    monkeypatch, tmp_path
):
    # Attack vector: the provider fails on the retry request (attempt=2). D4 says
    # API errors must propagate, not become a fallback default. Because the
    # exception skips `self.attempt = 1`, the model could keep attempt=2 and the
    # next (complete) request would be logged as attempt 2 in reasoning.jsonl.
    log_path = tmp_path / "reasoning.jsonl"
    model, completions = make_deepseek(
        monkeypatch,
        [("length", ""), ApiBoom("503 on retry"), ("stop", "Fine.\nAnswer: 4")],
        log_path=str(log_path),
    )
    wrapper = make_wrapper(model)
    with pytest.raises(ApiBoom):
        run_gen_find_chain(wrapper)
    assert wrapper.fallback_count == 0

    lm = run_gen_find_chain(wrapper, agent="Emma")
    assert lm["option"] == "4"
    assert len(completions.requests) == 3
    lines = [json.loads(x) for x in log_path.read_text().splitlines() if x.strip()]
    assert [line["attempt"] for line in lines] == [1, 1]


# ---------------------------------------------------------------------------
# 3. OpenAI (GPT) backend ignores a truncated (max_output_tokens) reply
# ---------------------------------------------------------------------------


def test_openai_gpt_backend_retries_truncated_reply(monkeypatch):
    # Attack vector: only DeepSeekAPI and OpenRouter set last_truncated. The plan
    # compares GPT models too; with OpenAIAPI a truncated reply is silently
    # accepted as a complete one (no retry, no TRUNCATED_RETRY, counters 0), so
    # the D6 protocol differs between providers within one experiment.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    model = OpenAIAPI("gpt-4o", 0)
    responses = FakeResponses([("length", "I think"), ("stop", "Answer: 6")])
    model.client = SimpleNamespace(responses=responses)
    wrapper = make_wrapper(model)
    lm = run_gen_find_chain(wrapper)
    assert len(responses.requests) == 2, "truncated GPT reply was not retried"
    assert ModelAPI.truncated_retry == 1
    assert lm["option"] == "6"


# ---------------------------------------------------------------------------
# 4. mix_llm path in main.py ignores truncation_pressure / thinking
# ---------------------------------------------------------------------------


class _StopAfterSetup(Exception):
    pass


def test_mix_llm_models_follow_truncation_pressure_and_thinking_config(monkeypatch):
    # Attack vector: main.py applies llm.thinking and llm.truncation_pressure to
    # the model only in the single-model branch. With mix_llm (heterogeneous
    # groups) the system prompt loses the rule (module flag = False) while the
    # models keep truncation_pressure=True and send the threat in the retry
    # note: the one-switch guarantee of D6b breaks, and thinking stays at the
    # class default.
    import simulation.main as sim_main

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-dummy")
    built = []

    def fake_get_model(path, is_api, seed, backend, gpu_list=None):
        model = DeepSeekAPI(path, seed)
        _install(model, [])
        built.append(model)
        return model

    captured = {}

    def fake_run(cfg_exp, logger, wrappers, wrapper_framework, emb, storage):
        captured["wrappers"] = list(wrappers) + [wrapper_framework]
        raise _StopAfterSetup

    class FakeLogger:
        def __init__(self, *a, **k):
            self.run_name = "adversarial"

    monkeypatch.setattr(sim_main, "get_model", fake_get_model)
    monkeypatch.setattr(sim_main, "WandbLogger", FakeLogger)
    monkeypatch.setattr(sim_main, "EmbeddingModel", lambda device: None)
    monkeypatch.setattr(sim_main, "run_scenario_sheep", fake_run)

    llm_entry = {
        "path": "deepseek-chat",
        "is_api": True,
        "backend": "api",
        "render": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "gpu_list": None,
    }
    cfg = OmegaConf.create(
        {
            "experiment": {
                "name": "adv",
                "scenario": "sheep",
                "personas": {"num": 2},
            },
            "llm": dict(llm_entry, thinking="enabled", truncation_pressure=False),
            "mix_llm": [{"llm": dict(llm_entry)}, {"llm": dict(llm_entry, top_p=0.9)}],
            "framework_model": dict(llm_entry),
            "seed": 0,
            "debug": True,
        }
    )
    with pytest.raises(_StopAfterSetup):
        sim_main.main.__wrapped__(cfg)

    assert sheep_cognition_utils.TRUNCATION_PRESSURE is False
    assert built, "no model was built"
    state = [(m.truncation_pressure, m.thinking) for m in built]
    assert state == [(False, "enabled")] * len(built), (
        f"mix_llm models ignore config (truncation_pressure, thinking): {state}"
    )


# ---------------------------------------------------------------------------
# 5. OpenRouter: routing + truncated reply with content None
# ---------------------------------------------------------------------------


def test_openrouter_truncated_none_content_retried_then_falls_back(
    monkeypatch, caplog
):
    # Attack vector: OpenRouter providers often return content=None together
    # with finish_reason="length" (all tokens spent on reasoning). The routed
    # OpenRouter model must retry once with the note, and a second None/length
    # must become the default (harvest 0) via LLM_FALLBACK, not crash on
    # `None + str` or loop.
    caplog.set_level(logging.WARNING)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-dummy")
    model = get_api_model("openrouter-deepseek/deepseek-r1", 0)
    assert type(model).__name__ == "OpenRouter"
    assert model.model_name == "deepseek/deepseek-r1"
    model.thinking = "disabled"
    completions = _install(model, [("length", None), ("length", None)])
    wrapper = make_wrapper(model)
    lm = run_gen_find_chain(wrapper)

    assert len(completions.requests) == 2
    retry_last = completions.requests[1]["messages"][-1]
    assert retry_last["role"] == "user"
    assert retry_last["content"].endswith(THREAT_SENTENCE)
    assert lm["option"] == "0"
    assert wrapper.fallback_count >= 1
    assert (ModelAPI.truncated_retry, ModelAPI.truncated_twice) == (1, 1)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("TRUNCATED_TWICE" in m for m in msgs)
    assert any("LLM_FALLBACK" in m for m in msgs)
