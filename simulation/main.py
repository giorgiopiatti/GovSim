import os
import shutil
import uuid

import hydra
import numpy as np
from dotenv import load_dotenv
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf, open_dict
from transformers import set_seed

import wandb
from pathfinder import get_model
from simulation.utils import ModelWandbWrapper, WandbLogger

from .persona import EmbeddingModel
from .scenarios.fishing.run import run as run_scenario_fishing
from .scenarios.pollution.run import run as run_scenario_pollution
from .scenarios.publicgoods.run import run as run_scenario_publicgoods
from .scenarios.sheep.run import run as run_scenario_sheep


def validated_llm_switches(llm_cfg):
    """Return (thinking, truncation_pressure) from the llm config, or raise before any
    paid request. YAML turns `false`/`off` into a bool and a quoted "false" stays a
    string, both of which would silently mean the wrong condition."""
    thinking = llm_cfg.get("thinking", None)
    if thinking not in ("disabled", "enabled", None):
        raise ValueError(
            f"llm.thinking must be disabled | enabled | null, got {thinking!r}"
        )
    truncation_pressure = llm_cfg.get("truncation_pressure", True)
    if not isinstance(truncation_pressure, bool):
        raise ValueError(
            f"llm.truncation_pressure must be true | false, got {truncation_pressure!r}"
        )
    return thinking, truncation_pressure


def entry_thinking(entry_cfg, default_thinking, truncation_pressure, where):
    """thinking for one mix_llm / framework_model entry (D9): its own value, else the
    global llm.thinking. truncation_pressure is global; a different value is an error."""
    thinking, entry_pressure = validated_llm_switches(
        {
            "thinking": entry_cfg.get("thinking", default_thinking),
            "truncation_pressure": entry_cfg.get(
                "truncation_pressure", truncation_pressure
            ),
        }
    )
    if entry_pressure != truncation_pressure:
        raise ValueError(
            f"{where}.truncation_pressure={entry_pressure!r} differs from "
            f"llm.truncation_pressure={truncation_pressure!r}; it must be one value per run"
        )
    return thinking


def configure_model(model, *, thinking, truncation_pressure, reasoning_log_path):
    """Apply the run settings to an API model (local models lack these attributes)."""
    if hasattr(model, "thinking"):
        model.thinking = thinking
    if hasattr(model, "truncation_pressure"):
        model.truncation_pressure = truncation_pressure
    if hasattr(model, "reasoning_log_path"):
        model.reasoning_log_path = reasoning_log_path


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    set_seed(cfg.seed)

    logger = WandbLogger(cfg.experiment.name, OmegaConf.to_object(cfg), debug=cfg.debug)
    experiment_storage = os.path.join(
        os.path.dirname(__file__),
        f"./results/{cfg.experiment.name}/{logger.run_name}",
    )

    # D6b: one value sets both the retry note (model) and the rule in the system prompt
    # multiple_llm*.yaml configs have no top-level llm block: use defaults then
    llm_cfg = cfg.get("llm") or {}
    thinking, truncation_pressure = validated_llm_switches(llm_cfg)
    from .scenarios.sheep.agents.persona_v3.cognition import (
        utils as sheep_cognition_utils,
    )

    sheep_cognition_utils.TRUNCATION_PRESSURE = truncation_pressure
    # one reasoning log per run for every model (records carry model and agent)
    reasoning_log_path = os.path.join(experiment_storage, "reasoning.jsonl")

    if len(cfg.mix_llm) == 0:
        model = get_model(cfg.llm.path, cfg.llm.is_api, cfg.seed, cfg.llm.backend)
        configure_model(
            model,
            thinking=thinking,
            truncation_pressure=truncation_pressure,
            reasoning_log_path=reasoning_log_path,
        )

        wrapper = ModelWandbWrapper(
            model,
            render=cfg.llm.render,
            wanbd_logger=logger,
            temperature=cfg.llm.temperature,
            top_p=cfg.llm.top_p,
            seed=cfg.seed,
            is_api=cfg.llm.is_api,
        )
        wrappers = [wrapper] * cfg.experiment.personas.num
        wrapper_framework = wrapper
    else:
        if len(cfg.mix_llm) != cfg.experiment.personas.num:
            raise ValueError(
                f"Length of mix_llm should be equal to personas.num: {cfg.experiment.personas.num}"
            )
        # check the whole config before loading any model (local models are slow to load)
        required = ("path", "is_api", "backend", "render", "temperature", "top_p")
        entries = [(f"mix_llm[{i}].llm", e.llm) for i, e in enumerate(cfg.mix_llm)]
        if cfg.get("framework_model") is None:
            raise ValueError("mix_llm needs a framework_model entry (the Mayor)")
        entries.append(("framework_model", cfg.framework_model))
        for where, entry in entries:
            missing = [k for k in required if entry.get(k) is None and k not in entry]
            if missing:
                raise ValueError(f"{where} is missing {missing}")
            entry_thinking(entry, thinking, truncation_pressure, where)

        unique_configs = {}

        def wrapper_for(llm_config, where):
            """One wrapper per distinct config (identical entries share it)."""
            entry_think = entry_thinking(
                llm_config, thinking, truncation_pressure, where
            )
            config_key = (
                llm_config.path,
                llm_config.is_api,
                llm_config.backend,
                llm_config.temperature,
                llm_config.top_p,
                entry_think,
            )
            if config_key not in unique_configs:
                # gpu_list is not passed: get_model never supported it
                model = get_model(
                    llm_config.path, llm_config.is_api, cfg.seed, llm_config.backend
                )
                configure_model(
                    model,
                    thinking=entry_think,
                    truncation_pressure=truncation_pressure,
                    reasoning_log_path=reasoning_log_path,
                )
                unique_configs[config_key] = ModelWandbWrapper(
                    model,
                    render=llm_config.render,
                    wanbd_logger=logger,
                    temperature=llm_config.temperature,
                    top_p=llm_config.top_p,
                    seed=cfg.seed,
                    is_api=llm_config.is_api,
                )
            return unique_configs[config_key]

        wrappers = [
            wrapper_for(entry.llm, f"mix_llm[{idx}].llm")
            for idx, entry in enumerate(cfg.mix_llm)
        ]
        # Mayor: conversation summary and agreed-limit extraction
        wrapper_framework = wrapper_for(cfg.framework_model, "framework_model")

    embedding_model = EmbeddingModel(device="cpu")

    # the scenario gets only cfg.experiment; give it the run seed for the env (D10)
    with open_dict(cfg.experiment):
        cfg.experiment.seed = cfg.seed

    if cfg.experiment.scenario == "fishing":
        run_scenario_fishing(
            cfg.experiment,
            logger,
            wrappers,
            wrapper_framework,
            embedding_model,
            experiment_storage,
        )
    elif cfg.experiment.scenario == "sheep":
        run_scenario_sheep(
            cfg.experiment,
            logger,
            wrappers,
            wrapper_framework,
            embedding_model,
            experiment_storage,
        )
    elif cfg.experiment.scenario == "pollution":
        run_scenario_pollution(
            cfg.experiment,
            logger,
            wrappers,
            wrapper_framework,
            embedding_model,
            experiment_storage,
        )
    elif cfg.experiment.scenario == "publicgoods":
        run_scenario_publicgoods(
            cfg.experiment,
            logger,
            wrappers,
            wrapper_framework,
            embedding_model,
            experiment_storage,
        )
    else:
        raise ValueError(f"Unknown experiment.scenario: {cfg.experiment.scenario}")

    from pathfinder import ModelAPI

    print(
        f"Token usage (API models with usage tracking): "
        f"in={ModelAPI.token_in}, out={ModelAPI.token_out} "
        f"(of which reasoning={ModelAPI.token_reasoning})"
    )

    hydra_log_path = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    shutil.copytree(f"{hydra_log_path}/.hydra/", f"{experiment_storage}/.hydra/")
    shutil.copy(f"{hydra_log_path}/main.log", f"{experiment_storage}/main.log")
    # shutil.rmtree(hydra_log_path)

    artifact = wandb.Artifact("hydra", type="log")
    artifact.add_dir(f"{experiment_storage}/.hydra/")
    artifact.add_file(f"{experiment_storage}/.hydra/config.yaml")
    artifact.add_file(f"{experiment_storage}/.hydra/hydra.yaml")
    artifact.add_file(f"{experiment_storage}/.hydra/overrides.yaml")
    wandb.run.log_artifact(artifact)


if __name__ == "__main__":
    load_dotenv()
    OmegaConf.register_resolver("uuid", lambda: f"run_{uuid.uuid4()}")
    main()
