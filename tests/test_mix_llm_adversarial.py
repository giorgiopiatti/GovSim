"""Adversarial tests for mixed groups (mix_llm, decision D9).

Each test targets one runtime failure mode of the mix_llm rewrite in
simulation/main.py and the per-speaker model in converse_group. Only external
boundaries are faked: model loading (get_model, no weights), the OpenAI client
object, W&B, the embedding model and the scenario runner.
"""

import importlib
import json
import os
from datetime import datetime
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from pathfinder.pathfinder.api import DeepSeekAPI
from simulation.persona.common import PersonaIdentity
from tests.test_mix_llm import (
    NAMES,
    FakeEmbeddingModel,
    ScriptedCompletions,
    StubLogger,
    agent_cfg,
    build_personas,
    isolate_globals,  # noqa: F401  (autouse fixture: module flags, API key)
    llm_entry,
    make_cfg,
    make_wrapper,
    run_conversation,
    run_main_to_scenario,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeLocalModel:
    """Stands in for a transformers model: no thinking / truncation_pressure /
    reasoning_log_path attributes, no weights."""

    def __init__(self, path):
        self.path = path


# ---------------------------------------------------------------------------
# Failure mode 1
# Attack vector: the only checked-in mix_llm configs (multiple_llm*.yaml) are
# composed through Hydra: struct-mode DictConfig, no top-level `llm` block,
# entries are ${strong_model}/${weak_model} interpolations, gpu_list is a
# ListConfig, local (non-API) models without the API attributes. Does main get
# past setup, and do strong entries + framework share one model load?
# (`defaults: experiment: basic` does not exist, so a real experiment is passed
# as an override, as a user would on the command line.)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config_name,expected_loads",
    [
        # strong and weak are the same Qwen-0.5B with the same gpu_list
        ("multiple_llm_debug", 1),
        ("multiple_llm", 2),
    ],
)
def test_real_multiple_llm_configs_get_past_setup(
    monkeypatch, config_name, expected_loads
):
    import simulation.main as sim_main

    monkeypatch.chdir(REPO)  # the configs' searchpath is relative to the repo root
    loads = []

    def fake_get_model(path, is_api, seed, backend):
        loads.append((path, is_api, seed, backend))
        return FakeLocalModel(path)

    monkeypatch.setattr(sim_main, "get_model", fake_get_model)

    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(
            config_dir=os.path.join(REPO, "simulation", "conf"), version_base=None
        ):
            cfg = compose(
                config_name=config_name,
                overrides=["experiment=sheep_baseline_concurrent", "debug=true"],
            )
    finally:
        GlobalHydra.instance().clear()

    assert "llm" not in cfg
    captured = run_main_to_scenario(monkeypatch, cfg)
    wrappers, framework = captured["wrappers"], captured["framework"]
    assert len(wrappers) == 5
    assert len(loads) == expected_loads, loads
    assert all(args[1] is False and args[3] == "transformers" for args in loads)
    # strong entries (0-3) and framework (${strong_model}) share one wrapper
    assert all(w is wrappers[0] for w in wrappers[:4])
    assert framework is wrappers[0]
    assert wrappers[4].base_lm.path == cfg.weak_model.path


# ---------------------------------------------------------------------------
# Failure mode 2
# Attack vector: main.py now builds working mixed groups for EVERY scenario
# (before the diff, get_model(..., gpu_list) raised TypeError, so mix_llm never
# ran). Only the sheep converse_group was switched to the speaker's own model;
# fishing and pollution are near-copies. A mixed fishing/pollution run would
# silently let the host's model speak for everyone.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scenario,persona_cls_path",
    [
        ("fishing", "simulation.scenarios.fishing.agents.persona_v3:FishingPersona"),
        (
            "pollution",
            "simulation.scenarios.pollution.agents.persona_v3:PollutionPersona",
        ),
    ],
)
def test_other_scenarios_use_the_speakers_model(
    monkeypatch, tmp_path, scenario, persona_cls_path
):
    mod_name, cls_name = persona_cls_path.split(":")
    persona_cls = getattr(importlib.import_module(mod_name), cls_name)
    converse_mod = importlib.import_module(
        f"simulation.scenarios.{scenario}.agents.persona_v3.cognition.converse"
    )

    order = {"John": "Kate", "Kate": "Jack", "Jack": None}
    used = []  # (speaker, wrapper label)

    # the prompt functions are where the LLM boundary is crossed; record who
    # was asked to speak with which wrapper
    def fake_utterance(model, persona, *args, **kwargs):
        used.append((persona.name, model.label))
        nxt = order[persona.name]
        return f"{persona.name} talks", nxt is None, nxt, ""

    monkeypatch.setattr(
        converse_mod, "prompt_converse_utterance_in_group", fake_utterance
    )
    monkeypatch.setattr(
        converse_mod,
        "prompt_summarize_conversation_in_one_sentence",
        lambda model, conv: ("summary.", ""),
    )
    monkeypatch.setattr(
        converse_mod,
        "prompt_find_harvesting_limit_from_conversation",
        lambda model, conv: (None, ""),
    )

    wrappers = []
    for name in NAMES:
        w = make_wrapper(SimpleNamespace(), StubLogger())
        w.label = name
        wrappers.append(w)
    framework = make_wrapper(SimpleNamespace(), StubLogger())
    framework.label = "framework"

    cfg = agent_cfg()
    personas = {
        f"persona_{i}": persona_cls(
            cfg,
            wrappers[i],
            framework,
            FakeEmbeddingModel(),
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
    for p in personas.values():
        p.current_time = datetime(2024, 1, 1)
        # post-chat memory work is out of scope here
        p.store.store_chat = lambda *a, **k: None
        p.store.store_thought = lambda *a, **k: None
        p.reflect.reflect_on_convesation = lambda *a, **k: None

    run_conversation(personas)
    assert used == [("John", "John"), ("Kate", "Kate"), ("Jack", "Jack")], used


# ---------------------------------------------------------------------------
# Failure mode 3
# Attack vector: one reasoning.jsonl for all models, and the framework wrapper
# shared with an agent's wrapper (identical config -> same object, same
# call_tag slot). Speakers switch model mid-conversation. Every record must
# name the right agent and the model that actually answered; a stale call_tag
# (e.g. "framework" left on John's model, or John's tag on Kate's model) would
# corrupt the per-agent reasoning analysis.
# ---------------------------------------------------------------------------


def test_reasoning_log_attribution_with_shared_framework_wrapper(tmp_path):
    log_path = str(tmp_path / "run" / "reasoning.jsonl")
    labels = {"John": "deepseek-chat", "Kate": "deepseek-reasoner"}
    models = {}
    for name, model_name in labels.items():
        m = DeepSeekAPI(model_name, 0)
        m.client = SimpleNamespace(
            chat=SimpleNamespace(completions=ScriptedCompletions(name))
        )
        m.thinking = "disabled"
        m.reasoning_log_path = log_path
        models[name] = m
    logger = StubLogger()
    john_w = make_wrapper(models["John"], logger)
    kate_w = make_wrapper(models["Kate"], logger)
    # John, Jack, Emma, Luke and the Mayor share one wrapper; Kate has her own
    wrappers = [john_w, kate_w, john_w, john_w, john_w]
    personas = build_personas(tmp_path, wrappers, john_w)
    run_conversation(personas)

    with open(log_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    utter = [
        (r["agent"], r["model"])
        for r in records
        if r["query"] == "converse_utterance"
    ]
    # each utterance chain makes one request (D-single-request); Kate's goes via
    # her own model, the others via the shared one
    assert ("Kate", "deepseek-reasoner") in utter
    assert all(
        model == ("deepseek-reasoner" if agent == "Kate" else "deepseek-chat")
        for agent, model in utter
    ), utter
    summary = [r for r in records if "summarize" in (r["query"] or "")]
    assert summary and all(
        r["agent"] == "framework" and r["model"] == "deepseek-chat" for r in summary
    ), summary
    assert all(r["agent"] is not None for r in records), records


# ---------------------------------------------------------------------------
# Failure mode 4
# Attack vector: a "mixed" group that is in fact homogeneous (5 identical
# entries + identical framework) must collapse to ONE wrapper, as the
# single-model branch does. Otherwise the conversation, seeds and fallback
# counters diverge from the baseline and local models get loaded several times.
# ---------------------------------------------------------------------------


def test_homogeneous_mix_llm_collapses_to_one_wrapper(monkeypatch):
    cfg = make_cfg([llm_entry() for _ in range(5)], framework_model=llm_entry())
    captured = run_main_to_scenario(monkeypatch, cfg)
    everything = captured["wrappers"] + [captured["framework"]]
    assert all(w is everything[0] for w in everything)


# ---------------------------------------------------------------------------
# Failure mode 5
# Attack vector: gpu_list is still part of the dedup key although get_model no
# longer receives it. A framework_model that omits gpu_list (or lists another
# GPU) while being the same local model as an agent entry gets a SECOND model
# load: for a 7B transformers model that is double GPU memory (OOM) for zero
# behavioural difference.
# ---------------------------------------------------------------------------


def test_gpu_list_only_difference_does_not_load_model_twice(monkeypatch):
    import simulation.main as sim_main

    loads = []

    def fake_get_model(path, is_api, seed, backend):
        loads.append(path)
        return FakeLocalModel(path)

    monkeypatch.setattr(sim_main, "get_model", fake_get_model)
    local = dict(
        path="Qwen/Qwen2.5-0.5B-Instruct", is_api=False, backend="transformers"
    )
    framework = llm_entry(**local)
    del framework["gpu_list"]
    cfg = make_cfg(
        [llm_entry(**local, gpu_list=[0]), llm_entry(**local, gpu_list=[0])],
        framework_model=framework,
        thinking=None,
    )
    run_main_to_scenario(monkeypatch, cfg)
    assert loads == ["Qwen/Qwen2.5-0.5B-Instruct"], loads
