import os
import shutil
import uuid

import hydra
import numpy as np
from dotenv import load_dotenv
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf
from transformers import set_seed

import wandb
from pathfinder import get_model
from simulation.utils import ModelWandbWrapper, WandbLogger

from .persona import EmbeddingModel
from .scenarios.fishing.run import run as run_scenario_fishing
from .scenarios.pollution.run import run as run_scenario_pollution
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
    thinking, truncation_pressure = validated_llm_switches(cfg.llm)
    from .scenarios.sheep.agents.persona_v3.cognition import (
        utils as sheep_cognition_utils,
    )

    sheep_cognition_utils.TRUNCATION_PRESSURE = truncation_pressure

    if len(cfg.mix_llm) == 0:
        model = get_model(cfg.llm.path, cfg.llm.is_api, cfg.seed, cfg.llm.backend)
        if hasattr(model, "thinking"):
            model.thinking = thinking
        if hasattr(model, "truncation_pressure"):
            model.truncation_pressure = truncation_pressure
        if hasattr(model, "reasoning_log_path"):
            model.reasoning_log_path = os.path.join(
                experiment_storage, "reasoning.jsonl"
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
        unique_configs = {}
        wrappers = []

        for idx, llm_config in enumerate(cfg.mix_llm):
            llm_config = llm_config.llm
            config_key = (
                llm_config.path,
                llm_config.is_api,
                llm_config.backend,
                llm_config.temperature,
                llm_config.top_p,
                llm_config.gpu_list,
            )
            if config_key not in unique_configs:
                # Initialize the model only if its config is not already in the unique set
                model = get_model(
                    llm_config.path,
                    llm_config.is_api,
                    cfg.seed,
                    llm_config.backend,
                    llm_config.gpu_list,
                )
                wrapper = ModelWandbWrapper(
                    model,
                    render=llm_config.render,
                    wanbd_logger=logger,
                    temperature=llm_config.temperature,
                    top_p=llm_config.top_p,
                    seed=cfg.seed,
                    is_api=llm_config.is_api,
                )
                unique_configs[config_key] = wrapper

            # Use the already initialized wrapper for this configuration
            wrappers.append(unique_configs[config_key])

        # The last wrapper is the framework
        llm_framework_config = cfg.framework_model
        config_key = (
            llm_framework_config.path,
            llm_framework_config.is_api,
            llm_framework_config.backend,
            llm_framework_config.temperature,
            llm_framework_config.top_p,
            llm_framework_config.gpu_list,
        )
        if config_key not in unique_configs:
            model = get_model(
                llm_framework_config.path,
                llm_framework_config.is_api,
                cfg.seed,
                llm_framework_config.backend,
                llm_framework_config.gpu_list,
            )
            wrapper_framework = ModelWandbWrapper(
                model,
                render=llm_framework_config.render,
                wanbd_logger=logger,
                temperature=llm_framework_config.temperature,
                top_p=llm_framework_config.top_p,
                seed=cfg.seed,
                is_api=llm_framework_config.is_api,
            )
            unique_configs[config_key] = wrapper_framework
        else:
            wrapper_framework = unique_configs[config_key]

    embedding_model = EmbeddingModel(device="cpu")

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
