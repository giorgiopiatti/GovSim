"""Mixed groups (mix_llm) and per-speaker models in the conversation (decision D9).

Spec under test:
A. simulation/main.py, mix_llm branch (one {"llm": {...}} entry per persona plus
   cfg.framework_model):
   1. models are built with get_model(path, is_api, seed, backend) - 4 positional
      arguments; the REAL pathfinder get_model must accept the call; entries may
      lack gpu_list;
   2. thinking = entry's llm.thinking if present, else cfg.llm.thinking (framework
      likewise); invalid values raise ValueError before the scenario runs;
   3. truncation_pressure = cfg.llm.truncation_pressure on every model and on the
      sheep module flag; an entry / framework_model with a different value ->
      ValueError before the scenario runs; an equal value is fine;
   4. reasoning_log_path = <experiment_storage>/reasoning.jsonl for every model;
   5. entries identical except thinking -> two wrappers; identical -> one wrapper;
   6. single-model branch unchanged.
B. SheepConverseComponent.converse_group: each utterance uses the speaker's own
   model; the Mayor summary and the limit extraction use model_framework; with one
   shared wrapper the request sequence is the same as before.

Only external boundaries are faked: the OpenAI client object, the embedding model,
and (in part A) W&B / the scenario runner. One part-B test uses the real
WandbLogger with wandb disabled.
"""

import copy
import os
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

# `pathfinder.api` resolves to a stray script in the submodule root (see
# tests/test_llm_failure_handling.py); the real modules live one level deeper.
from pathfinder.pathfinder.api import DeepSeekAPI, ModelAPI
from simulation.persona.common import PersonaIdentity
from simulation.scenarios.sheep.agents.persona_v3 import SheepPersona
from simulation.scenarios.sheep.agents.persona_v3.cognition import (
    utils as sheep_cognition_utils,
)
from simulation.utils.logger import WandbLogger
from simulation.utils.models import ModelWandbWrapper

NAMES = ["John", "Kate", "Jack", "Emma", "Luke"]


@pytest.fixture(autouse=True)
def isolate_globals(monkeypatch):
    # main.py writes the module flag; sheep run.py sets SYS_VERSION at startup
    monkeypatch.setattr(sheep_cognition_utils, "SYS_VERSION", "v3")
    monkeypatch.setattr(
        sheep_cognition_utils,
        "TRUNCATION_PRESSURE",
        sheep_cognition_utils.TRUNCATION_PRESSURE,
    )
    monkeypatch.setattr(ModelAPI, "token_in", 0)
    monkeypatch.setattr(ModelAPI, "token_out", 0)
    monkeypatch.setattr(ModelAPI, "token_reasoning", 0)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-dummy")


# ===========================================================================
# Part A: model building in simulation/main.py
# ===========================================================================


class _StopAfterSetup(Exception):
    pass


class FakeLogger:
    def __init__(self, *args, **kwargs):
        self.run_name = "mixtest"


def llm_entry(**overrides):
    entry = {
        "path": "deepseek-chat",
        "is_api": True,
        "backend": "api",
        "render": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "gpu_list": None,
    }
    entry.update(overrides)
    return entry


def make_cfg(
    mix_llm,
    framework_model=None,
    thinking="disabled",
    truncation_pressure=True,
    num=None,
):
    llm = llm_entry(thinking=thinking)
    if truncation_pressure is not None:
        llm["truncation_pressure"] = truncation_pressure
    return OmegaConf.create(
        {
            "experiment": {
                "name": "mixexp",
                "scenario": "sheep",
                "personas": {"num": len(mix_llm) if num is None else num},
            },
            "llm": llm,
            "mix_llm": [{"llm": e} for e in mix_llm],
            "framework_model": framework_model or llm_entry(),
            "seed": 0,
            "debug": True,
        }
    )


def run_main(monkeypatch, cfg):
    """Run main up to the scenario call with the REAL get_model.

    Returns dict(called, wrappers, framework, storage). If main raises, the
    exception propagates and `called` stays False.
    """
    import simulation.main as sim_main

    captured = {"called": False}

    def fake_run(cfg_exp, logger, wrappers, wrapper_framework, emb, storage):
        captured["called"] = True
        captured["wrappers"] = list(wrappers)
        captured["framework"] = wrapper_framework
        captured["storage"] = storage
        raise _StopAfterSetup

    monkeypatch.setattr(sim_main, "WandbLogger", FakeLogger)
    monkeypatch.setattr(sim_main, "EmbeddingModel", lambda device: None)
    monkeypatch.setattr(sim_main, "run_scenario_sheep", fake_run)
    return sim_main, captured


def run_main_to_scenario(monkeypatch, cfg):
    sim_main, captured = run_main(monkeypatch, cfg)
    with pytest.raises(_StopAfterSetup):
        sim_main.main.__wrapped__(cfg)
    assert captured["called"]
    return captured


def run_main_expect_value_error(monkeypatch, cfg):
    sim_main, captured = run_main(monkeypatch, cfg)
    with pytest.raises(ValueError):
        sim_main.main.__wrapped__(cfg)
    assert captured["called"] is False, "scenario ran despite invalid config"


# --- A1: get_model call signature -------------------------------------------


def test_mix_llm_builds_models_with_real_get_model(monkeypatch):
    cfg = make_cfg([llm_entry(), llm_entry(top_p=0.9)])
    captured = run_main_to_scenario(monkeypatch, cfg)
    models = [w.base_lm for w in captured["wrappers"] + [captured["framework"]]]
    assert all(isinstance(m, DeepSeekAPI) for m in models)


def test_mix_llm_entries_without_gpu_list_are_accepted(monkeypatch):
    entry = llm_entry()
    del entry["gpu_list"]
    framework = llm_entry()
    del framework["gpu_list"]
    cfg = make_cfg([dict(entry), dict(entry, top_p=0.9)], framework_model=framework)
    captured = run_main_to_scenario(monkeypatch, cfg)
    assert len(captured["wrappers"]) == 2


def test_mix_llm_calls_get_model_with_four_positional_arguments(monkeypatch):
    import simulation.main as sim_main
    from pathfinder import get_model as real_get_model

    calls = []

    def recording_get_model(*args, **kwargs):
        calls.append((args, kwargs))
        return real_get_model(*args, **kwargs)

    monkeypatch.setattr(sim_main, "get_model", recording_get_model)
    cfg = make_cfg([llm_entry(), llm_entry(top_p=0.9)])
    run_main_to_scenario(monkeypatch, cfg)
    assert calls
    assert all(
        args == ("deepseek-chat", True, 0, "api") and kwargs == {}
        for args, kwargs in calls
    ), calls


# --- A2: thinking per entry ---------------------------------------------------


def test_mix_llm_entry_thinking_overrides_global(monkeypatch):
    cfg = make_cfg(
        [llm_entry(thinking="enabled"), llm_entry(top_p=0.9)], thinking="disabled"
    )
    captured = run_main_to_scenario(monkeypatch, cfg)
    assert [w.base_lm.thinking for w in captured["wrappers"]] == [
        "enabled",
        "disabled",
    ]


def test_mix_llm_entry_without_thinking_uses_global(monkeypatch):
    cfg = make_cfg([llm_entry(), llm_entry(top_p=0.9)], thinking="enabled")
    captured = run_main_to_scenario(monkeypatch, cfg)
    assert [w.base_lm.thinking for w in captured["wrappers"]] == [
        "enabled",
        "enabled",
    ]


def test_mix_llm_entry_thinking_null_is_accepted(monkeypatch):
    cfg = make_cfg([llm_entry(thinking=None), llm_entry(top_p=0.9)], thinking="enabled")
    captured = run_main_to_scenario(monkeypatch, cfg)
    assert captured["wrappers"][1].base_lm.thinking == "enabled"


def test_framework_thinking_overrides_global(monkeypatch):
    cfg = make_cfg(
        [llm_entry(), llm_entry(top_p=0.9)],
        framework_model=llm_entry(top_p=0.5, thinking="enabled"),
        thinking="disabled",
    )
    captured = run_main_to_scenario(monkeypatch, cfg)
    assert captured["framework"].base_lm.thinking == "enabled"


def test_framework_without_thinking_uses_global(monkeypatch):
    cfg = make_cfg(
        [llm_entry(), llm_entry(top_p=0.9)],
        framework_model=llm_entry(top_p=0.5),
        thinking="enabled",
    )
    captured = run_main_to_scenario(monkeypatch, cfg)
    assert captured["framework"].base_lm.thinking == "enabled"


@pytest.mark.parametrize("bad", [False, "on", "false"])
def test_mix_llm_invalid_entry_thinking_raises_before_scenario(monkeypatch, bad):
    cfg = make_cfg([llm_entry(thinking=bad), llm_entry(top_p=0.9)])
    run_main_expect_value_error(monkeypatch, cfg)


@pytest.mark.parametrize("bad", [False, "on"])
def test_invalid_framework_thinking_raises_before_scenario(monkeypatch, bad):
    cfg = make_cfg(
        [llm_entry(), llm_entry(top_p=0.9)],
        framework_model=llm_entry(top_p=0.5, thinking=bad),
    )
    run_main_expect_value_error(monkeypatch, cfg)


# --- A3: truncation_pressure is global -----------------------------------------


@pytest.mark.parametrize("pressure", [True, False])
def test_mix_llm_models_get_global_truncation_pressure(monkeypatch, pressure):
    cfg = make_cfg([llm_entry(), llm_entry(top_p=0.9)], truncation_pressure=pressure)
    captured = run_main_to_scenario(monkeypatch, cfg)
    models = [w.base_lm for w in captured["wrappers"] + [captured["framework"]]]
    assert [m.truncation_pressure for m in models] == [pressure] * len(models)
    assert sheep_cognition_utils.TRUNCATION_PRESSURE is pressure


def test_mix_llm_truncation_pressure_defaults_to_true(monkeypatch):
    cfg = make_cfg([llm_entry(), llm_entry(top_p=0.9)], truncation_pressure=None)
    captured = run_main_to_scenario(monkeypatch, cfg)
    models = [w.base_lm for w in captured["wrappers"] + [captured["framework"]]]
    assert all(m.truncation_pressure is True for m in models)
    assert sheep_cognition_utils.TRUNCATION_PRESSURE is True


def test_mix_llm_entry_with_different_truncation_pressure_raises(monkeypatch):
    cfg = make_cfg(
        [llm_entry(), llm_entry(top_p=0.9, truncation_pressure=False)],
        truncation_pressure=True,
    )
    run_main_expect_value_error(monkeypatch, cfg)


def test_framework_with_different_truncation_pressure_raises(monkeypatch):
    cfg = make_cfg(
        [llm_entry(), llm_entry(top_p=0.9)],
        framework_model=llm_entry(truncation_pressure=True),
        truncation_pressure=False,
    )
    run_main_expect_value_error(monkeypatch, cfg)


def test_mix_llm_entry_with_equal_truncation_pressure_is_fine(monkeypatch):
    cfg = make_cfg(
        [llm_entry(truncation_pressure=False), llm_entry(top_p=0.9)],
        framework_model=llm_entry(truncation_pressure=False),
        truncation_pressure=False,
    )
    captured = run_main_to_scenario(monkeypatch, cfg)
    models = [w.base_lm for w in captured["wrappers"] + [captured["framework"]]]
    assert all(m.truncation_pressure is False for m in models)


# --- A4: one reasoning log per run ----------------------------------------------


def test_mix_llm_models_share_run_reasoning_log_path(monkeypatch):
    cfg = make_cfg(
        [llm_entry(), llm_entry(top_p=0.9)], framework_model=llm_entry(top_p=0.5)
    )
    captured = run_main_to_scenario(monkeypatch, cfg)
    expected = os.path.join(captured["storage"], "reasoning.jsonl")
    models = [w.base_lm for w in captured["wrappers"] + [captured["framework"]]]
    assert len({id(m) for m in models}) == 3
    assert [m.reasoning_log_path for m in models] == [expected] * 3


def test_reasoning_log_path_is_inside_results_run_dir(monkeypatch):
    cfg = make_cfg([llm_entry(), llm_entry(top_p=0.9)])
    captured = run_main_to_scenario(monkeypatch, cfg)
    raw = captured["wrappers"][0].base_lm.reasoning_log_path
    assert raw is not None, "reasoning_log_path not set"
    path = os.path.normpath(raw)
    assert path.endswith(
        os.path.join("simulation", "results", "mixexp", "mixtest", "reasoning.jsonl")
    )


# --- A5: dedup -----------------------------------------------------------------


def test_mix_llm_entries_differing_only_in_thinking_get_distinct_wrappers(
    monkeypatch,
):
    cfg = make_cfg([llm_entry(thinking="enabled"), llm_entry(thinking="disabled")])
    captured = run_main_to_scenario(monkeypatch, cfg)
    w0, w1 = captured["wrappers"]
    assert w0 is not w1
    assert w0.base_lm is not w1.base_lm
    assert (w0.base_lm.thinking, w1.base_lm.thinking) == ("enabled", "disabled")


def test_mix_llm_identical_entries_share_one_wrapper(monkeypatch):
    cfg = make_cfg([llm_entry(), llm_entry(), llm_entry(top_p=0.9)])
    captured = run_main_to_scenario(monkeypatch, cfg)
    w0, w1, w2 = captured["wrappers"]
    assert w0 is w1
    assert w0 is not w2


# --- A6: single-model branch unchanged ---------------------------------------------


@pytest.mark.parametrize(
    "thinking,pressure", [("enabled", False), ("disabled", True), (None, True)]
)
def test_single_model_branch_unchanged(monkeypatch, thinking, pressure):
    cfg = make_cfg([], thinking=thinking, truncation_pressure=pressure, num=3)
    captured = run_main_to_scenario(monkeypatch, cfg)
    wrappers = captured["wrappers"]
    assert len(wrappers) == 3
    assert all(w is wrappers[0] for w in wrappers)
    assert captured["framework"] is wrappers[0]
    model = wrappers[0].base_lm
    assert isinstance(model, DeepSeekAPI)
    assert model.thinking == thinking
    assert model.truncation_pressure is pressure
    assert sheep_cognition_utils.TRUNCATION_PRESSURE is pressure
    assert model.reasoning_log_path == os.path.join(
        captured["storage"], "reasoning.jsonl"
    )


# ===========================================================================
# Part B: who answers in the conversation
# ===========================================================================

UTTERANCE_MARK = "What would you say next in the group chat?"
SUMMARY_MARK = "Summarize the conversation above in one sentence."
LIMIT_MARK = "Determine whether there was an explicit agreement"
RATE_CHAT_MARK = "Rate the significance of a conversation"
RATE_THOUGHT_MARK = "Rate the significance of a thought"
PLANNING_MARK = "that you need to remember for your planning"
MEMORIZE_MARK = "you might have found interesting"

# John (host) -> Kate -> Jack, who ends the conversation
NEXT_SPEAKER = {"John": "Kate", "Kate": "Jack", "Jack": None}


def _response(content):
    message = SimpleNamespace(content=content, reasoning_content="", model_extra={})
    choice = SimpleNamespace(finish_reason="stop", message=message)
    usage = SimpleNamespace(
        prompt_tokens=10,
        completion_tokens=5,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
    )
    return SimpleNamespace(
        choices=[choice], usage=usage, system_fingerprint="fake", model="fake"
    )


def _speaker_in(text):
    for name in NAMES:
        if f"You are {name}, a shepherd" in text:
            return name
    return None


def classify(messages):
    text = "\n".join(m["content"] for m in messages if m["role"] == "user")
    for kind, mark in [
        ("utterance", UTTERANCE_MARK),
        ("summary", SUMMARY_MARK),
        ("limit", LIMIT_MARK),
        ("rate_chat", RATE_CHAT_MARK),
        ("rate_thought", RATE_THOUGHT_MARK),
        ("planning", PLANNING_MARK),
        ("memorize", MEMORIZE_MARK),
    ]:
        if mark in text:
            return kind, _speaker_in(text)
    raise AssertionError(f"unrecognised request: {text[:300]}")


class ScriptedCompletions:
    """Fake OpenAI chat.completions; one instance per fake model (shared by its
    shallow copies). Replies by request type; utterances follow NEXT_SPEAKER for
    the persona named in the prompt and identify the client that produced them."""

    def __init__(self, label):
        self.label = label
        self.requests = []  # (kind, persona named in the prompt)

    def create(self, **kwargs):
        messages = copy.deepcopy(kwargs["messages"])
        kind, speaker = classify(messages)
        self.requests.append((kind, speaker))
        if kind == "utterance":
            nxt = NEXT_SPEAKER.get(speaker)
            if nxt is None:
                tail = "Conversation conclusion by me: yes"
            else:
                tail = f"Conversation conclusion by me: no\nNext speaker: {nxt}"
            return _response(
                f"Response: {speaker} speaking via model {self.label}.\n{tail}"
            )
        if kind == "summary":
            return _response(f"Summary by model {self.label}.")
        if kind == "limit":
            return _response("They agreed on a limit.\nAnswer: 10")
        if kind in ("rate_chat", "rate_thought"):
            return _response("5")
        return _response("I will remember the agreed limit.")


def make_fake_model(label):
    model = DeepSeekAPI("deepseek-chat", 0)
    completions = ScriptedCompletions(label)
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    model.thinking = "disabled"
    model.reasoning_log_path = None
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


def make_wrapper(model, logger):
    return ModelWandbWrapper(
        model,
        render=False,
        wanbd_logger=logger,
        temperature=0.0,
        top_p=1.0,
        seed=0,
        is_api=True,
    )


class FakeEmbeddingModel:
    """Deterministic non-zero vectors (retrieve uses cosine similarity)."""

    def embed(self, text):
        return np.array([1.0 + len(text) % 7, 2.0, 3.0 + len(text) % 3])

    def embed_retrieve(self, text):
        return self.embed(text)


def agent_cfg():
    return OmegaConf.create(
        {
            "agent_package": "persona_v3",
            "system_prompt": "v3",
            "cot_prompt": "think_step_by_step",
            "act": {
                "universalization_prompt": False,
                "harvest_strategy": "one_step",
                "consider_identity_persona": True,
            },
            "converse": {
                "inject_resource_observation": True,
                "inject_resource_observation_strategy": "manager",
                "max_conversation_steps": 10,
                "prompt_utterance": "one_shot",
            },
            "store": {"expiration_delta": {"days": 63}},
        }
    )


def build_personas(tmp_path, wrappers, wrapper_framework):
    """As simulation/scenarios/sheep/run.py does."""
    cfg = agent_cfg()
    embedding = FakeEmbeddingModel()
    personas = {
        f"persona_{i}": SheepPersona(
            cfg,
            wrappers[i],
            wrapper_framework,
            embedding,
            os.path.join(str(tmp_path), f"persona_{i}"),
        )
        for i in range(5)
    }
    for i, pid in enumerate(personas):
        personas[pid].init_persona(
            pid, PersonaIdentity(agent_id=pid, name=NAMES[i], goals=""), None
        )
    for pid in personas:
        for other in personas:
            personas[pid].add_reference_to_other_persona(personas[other])
    now = datetime(2024, 1, 1)
    for p in personas.values():
        p.current_time = now  # set by SheepPersona.loop in a real run
    return personas


def run_conversation(personas):
    host = personas["persona_0"]
    identities = [p.identity for p in personas.values()]
    return host.converse.converse_group(
        identities,
        "restaurant",
        datetime(2024, 1, 1),
        "",
        {pid: 10 for pid in personas},
    )


def heterogeneous_setup(tmp_path, logger):
    fakes = [make_fake_model(name) for name in NAMES]
    wrappers = [make_wrapper(model, logger) for model, _ in fakes]
    fw_model, fw_completions = make_fake_model("framework")
    wrapper_framework = make_wrapper(fw_model, logger)
    personas = build_personas(tmp_path, wrappers, wrapper_framework)
    clients = {name: c for name, (_, c) in zip(NAMES, fakes)}
    return personas, clients, fw_completions


def utterances_by_client(clients):
    return {
        name: [s for kind, s in c.requests if kind == "utterance"]
        for name, c in clients.items()
    }


def test_each_utterance_is_generated_by_the_speakers_model(tmp_path):
    logger = WandbLogger("mixtest", {}, debug=True)
    personas, clients, _ = heterogeneous_setup(tmp_path, logger)
    conversation, *_ = run_conversation(personas)

    spoken = [(p.name, u) for p, u in conversation if p.name != "Mayor"]
    assert [name for name, _ in spoken] == ["John", "Kate", "Jack"]
    assert utterances_by_client(clients) == {
        "John": ["John"],
        "Kate": ["Kate"],
        "Jack": ["Jack"],
        "Emma": [],
        "Luke": [],
    }


def test_utterance_text_comes_from_the_speakers_model(tmp_path):
    personas, _, _ = heterogeneous_setup(tmp_path, StubLogger())
    conversation, *_ = run_conversation(personas)
    spoken = [(p.name, u) for p, u in conversation if p.name != "Mayor"]
    for name, utterance in spoken:
        assert f"via model {name}" in utterance, (name, utterance)


def test_summary_and_limit_use_the_framework_model(tmp_path):
    personas, clients, fw_completions = heterogeneous_setup(tmp_path, StubLogger())
    _, summary, limit, _ = run_conversation(personas)

    assert [kind for kind, _ in fw_completions.requests] == ["summary", "limit"]
    for c in clients.values():
        assert not [k for k, _ in c.requests if k in ("summary", "limit")]
    assert "model framework" in summary
    assert limit == 10


def test_homogeneous_group_request_sequence_unchanged(tmp_path):
    model, completions = make_fake_model("shared")
    wrapper = make_wrapper(model, StubLogger())
    personas = build_personas(tmp_path, [wrapper] * 5, wrapper)
    conversation, summary, limit, _ = run_conversation(personas)

    per_persona_after_chat = []
    for name in NAMES:
        per_persona_after_chat += [
            ("rate_chat", name),
            ("planning", name),
            ("rate_thought", name),
            ("memorize", name),
            ("rate_thought", name),
        ]
    expected = [
        ("utterance", "John"),
        ("utterance", "Kate"),
        ("utterance", "Jack"),
        ("summary", None),
        ("limit", None),
    ] + per_persona_after_chat
    assert completions.requests == expected
    assert [p.name for p, _ in conversation] == ["Mayor", "John", "Kate", "Jack"]
    assert limit == 10
