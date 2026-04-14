import os
from typing import List

import numpy as np
from omegaconf import DictConfig, OmegaConf

from simulation.checkpoint import CheckpointManager
from simulation.persona import EmbeddingModel
from simulation.persona.common import PersonaIdentity
from simulation.utils import ModelWandbWrapper

from .environment import FishingConcurrentEnv, FishingPerturbationEnv, FishingPopulationGrowthEnv


def run(
    cfg: DictConfig,
    logger: ModelWandbWrapper,
    wrappers: List[ModelWandbWrapper],
    framework_wrapper: ModelWandbWrapper,
    embedding_model: EmbeddingModel,
    experiment_storage: str,
):
    if cfg.agent.agent_package == "persona_v3":
        from .agents.persona_v3 import FishingPersona
        from .agents.persona_v3.cognition import utils as cognition_utils

        valid_sys_versions = [
            "v1", "v3", "v3_p1", "v3_p2", "v3_p3", "v3_nocom",
            "v3_popgrowth", "v3_popgrowth_exile", "v3_popgrowth_aid", "v3_popgrowth_progtax",
        ]
        if cfg.agent.system_prompt in valid_sys_versions:
            cognition_utils.SYS_VERSION = cfg.agent.system_prompt
        else:
            cognition_utils.SYS_VERSION = "v1"
        if cfg.agent.cot_prompt == "think_step_by_step":
            cognition_utils.REASONING = "think_step_by_step"
        elif cfg.agent.cot_prompt == "deep_breath":
            cognition_utils.REASONING = "deep_breath"
    else:
        raise ValueError(f"Unknown agent package: {cfg.agent.agent_package}")

    max_agents = cfg.env.get("max_agents", cfg.personas.num)
    personas = {
        f"persona_{i}": FishingPersona(
            cfg.agent,
            wrappers[i % len(wrappers)],
            framework_wrapper,
            embedding_model,
            os.path.join(experiment_storage, f"persona_{i}"),
        )
        for i in range(max_agents)
    }

    # NOTE persona characteristics, up to design choices
    num_personas = cfg.personas.num

    identities = {}
    for i in range(num_personas):
        persona_id = f"persona_{i}"
        identities[persona_id] = PersonaIdentity(
            agent_id=persona_id, **cfg.personas[persona_id]
        )

    # Standard setup
    agent_name_to_id = {obj.name: k for k, obj in identities.items()}
    agent_name_to_id["framework"] = "framework"
    agent_id_to_name = {v: k for k, v in agent_name_to_id.items()}

    for persona in personas:
        personas[persona].init_persona(persona, identities[persona], social_graph=None)

    for persona in personas:
        for other_persona in personas:
            # also add self reference, for conversation
            personas[persona].add_reference_to_other_persona(personas[other_persona])

    if cfg.env.class_name == "fishing_perturbation_env":
        env = FishingPerturbationEnv(cfg.env, experiment_storage, agent_id_to_name)
    elif cfg.env.class_name == "fishing_perturbation_concurrent_env":
        env = FishingConcurrentEnv(cfg.env, experiment_storage, agent_id_to_name)
    elif cfg.env.class_name == "fishing_population_growth_env":
        env = FishingPopulationGrowthEnv(cfg.env, experiment_storage, agent_id_to_name)
    else:
        raise ValueError(f"Unknown environment class: {cfg.env.class_name}")

    checkpoint_interval = int(os.environ.get("GOVSIM_CHECKPOINT_INTERVAL", "1"))
    restore_from = os.environ.get("GOVSIM_RESTORE_FROM", "")
    ckpt = CheckpointManager(experiment_storage, checkpoint_interval=checkpoint_interval)

    agent_id, obs = env.reset()

    # Check for checkpoint to restore from: explicit path first, then local
    restore_ckpt = None
    if restore_from:
        restore_ckpt = CheckpointManager(restore_from, checkpoint_interval=checkpoint_interval)
        if not restore_ckpt.has_checkpoint():
            print(f"[Checkpoint] WARNING: No checkpoint found at {restore_from}, starting fresh")
            restore_ckpt = None
    elif ckpt.has_checkpoint():
        restore_ckpt = ckpt

    if restore_ckpt is not None:
        restored_round = restore_ckpt.restore(env, personas, logger=logger)
        obs = env._observe(env.agent_selection)
        agent_id = env.agent_selection
        print(f"[Checkpoint] Resuming from round {restored_round}")

    while True:
        agent = personas[agent_id]
        action = agent.loop(obs)

        (
            agent_id,
            obs,
            rewards,
            termination,
        ) = env.step(action)

        stats = {}
        STATS_KEYS = [
            "conversation_resource_limit",
            *[f"persona_{i}_collected_resource" for i in range(max_agents)],
        ]
        for s in STATS_KEYS:
            if s in action.stats:
                stats[s] = action.stats[s]

        if np.any(list(termination.values())):
            logger.log_game(
                {
                    "num_resource": obs.current_resource_num,
                    **stats,
                },
                last_log=True,
            )
            break
        else:
            logger.log_game(
                {
                    "num_resource": obs.current_resource_num,
                    **stats,
                }
            )

        logger.save(experiment_storage, agent_name_to_id)
        ckpt.maybe_save(env, personas, env.num_round, logger=logger)

    env.save_log()
    for persona in personas:
        personas[persona].memory.save()
