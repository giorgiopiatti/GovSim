"""
Checkpoint utility for GovSim simulations.

Saves and restores full simulation state (environment + agent memories)
so that long runs can resume after crashes.

Usage in run.py:
    from simulation.checkpoint import CheckpointManager
    ckpt = CheckpointManager(experiment_storage, checkpoint_interval=5)
    # In the main loop, after each round completes:
    ckpt.maybe_save(env, personas, round_num)
    # To restore:
    if ckpt.has_checkpoint():
        ckpt.restore(env, personas)
"""

import json
import os
import shutil
from datetime import datetime, timedelta


class CheckpointManager:
    def __init__(self, experiment_storage: str, checkpoint_interval: int = 5):
        self.experiment_storage = experiment_storage
        self.checkpoint_interval = checkpoint_interval
        self.checkpoint_dir = os.path.join(experiment_storage, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def _checkpoint_path(self, round_num: int) -> str:
        return os.path.join(self.checkpoint_dir, f"checkpoint_round_{round_num}")

    def _latest_checkpoint_path(self) -> str:
        return os.path.join(self.checkpoint_dir, "latest")

    def has_checkpoint(self) -> bool:
        latest = self._latest_checkpoint_path()
        return os.path.exists(latest) and os.path.exists(
            os.path.join(latest, "env_state.json")
        )

    def get_checkpoint_round(self) -> int:
        """Return the round number of the latest checkpoint, or -1."""
        latest = self._latest_checkpoint_path()
        if not self.has_checkpoint():
            return -1
        with open(os.path.join(latest, "env_state.json")) as f:
            state = json.load(f)
        return state.get("num_round", -1)

    def should_save(self, round_num: int) -> bool:
        return round_num > 0 and round_num % self.checkpoint_interval == 0

    def maybe_save(self, env, personas: dict, round_num: int, logger=None):
        """Save checkpoint if we're at the right interval."""
        if self.should_save(round_num):
            self.save(env, personas, round_num, logger=logger)

    def save(self, env, personas: dict, round_num: int, logger=None):
        """Save full simulation state."""
        ckpt_path = self._checkpoint_path(round_num)
        os.makedirs(ckpt_path, exist_ok=True)

        # Save environment state
        env_state = {
            "num_round": env.num_round,
            "phase": env.phase,
            "agent_selection": env.agent_selection,
            "agents": env.agents,
            "internal_global_state": _serialize_env_state(
                env.internal_global_state
            ),
            "terminations": env.terminations,
            "rewards": env.rewards,
            "logger_global_step": logger.global_step if logger else 0,
        }
        # Save population growth state if present
        if hasattr(env, 'agent_join_round'):
            env_state["agent_join_round"] = env.agent_join_round
        # Save governance registry if present
        gov = env.internal_global_state.get("governance")
        if gov is not None:
            env_state["governance_registry"] = gov.to_dict()

        with open(os.path.join(ckpt_path, "env_state.json"), "w") as f:
            json.dump(env_state, f, indent=2, default=str)

        # Save random state for reproducible stochastic allocation
        import numpy as np
        if hasattr(env, 'random') and env.random is not None:
            rs = env.random.get_state()
            np.save(os.path.join(ckpt_path, "random_state.npy"), np.array(rs[1]))
            with open(os.path.join(ckpt_path, "random_meta.json"), "w") as f:
                json.dump({"pos": rs[2], "has_gauss": rs[3], "cached_gaussian": rs[4]}, f)

        # Save the log accumulator
        if env.df_acc:
            import pandas as pd
            pd.concat(env.df_acc).to_json(
                os.path.join(ckpt_path, "log_env_partial.json"),
                orient="records",
            )

        # Save agent memories
        for persona_id, persona in personas.items():
            persona_ckpt = os.path.join(ckpt_path, persona_id)
            os.makedirs(persona_ckpt, exist_ok=True)
            # Save memory nodes and embeddings
            nodes = [
                node.toJSON()
                for node in persona.memory.id_to_node.values()
            ]
            with open(os.path.join(persona_ckpt, "nodes.json"), "w") as f:
                json.dump(nodes, f, default=_numpy_serializer)
            with open(os.path.join(persona_ckpt, "embeddings.json"), "w") as f:
                json.dump(
                    persona.memory.embeddings, f, cls=_NumpyEncoder
                )

        # Update "latest" symlink/copy
        latest = self._latest_checkpoint_path()
        if os.path.exists(latest):
            shutil.rmtree(latest)
        shutil.copytree(ckpt_path, latest)

        print(f"[Checkpoint] Saved at round {round_num} -> {ckpt_path}")

    def restore(self, env, personas: dict, logger=None) -> int:
        """Restore simulation state from latest checkpoint. Returns the round number."""
        latest = self._latest_checkpoint_path()
        if not self.has_checkpoint():
            raise FileNotFoundError("No checkpoint found")

        # Restore environment state
        with open(os.path.join(latest, "env_state.json")) as f:
            env_state = json.load(f)

        env.num_round = env_state["num_round"]
        env.phase = env_state["phase"]
        env.agent_selection = env_state["agent_selection"]
        env.agents = env_state["agents"]
        env.terminations = env_state["terminations"]
        env.rewards = env_state["rewards"]

        # Restore internal_global_state
        saved_state = env_state["internal_global_state"]
        env.internal_global_state["num_agents"] = saved_state["num_agents"]
        env.internal_global_state["resource_in_pool"] = saved_state[
            "resource_in_pool"
        ]
        env.internal_global_state["resource_before_harvesting"] = saved_state[
            "resource_before_harvesting"
        ]
        env.internal_global_state["sustainability_threshold"] = saved_state[
            "sustainability_threshold"
        ]
        env.internal_global_state["collected_resource"] = saved_state[
            "collected_resource"
        ]
        env.internal_global_state["wanted_resource"] = saved_state[
            "wanted_resource"
        ]
        # Reset action dict — will be repopulated as agents submit decisions
        env.internal_global_state["action"] = {}
        env.internal_global_state["last_collected_resource"] = saved_state[
            "last_collected_resource"
        ]

        # Restore datetime fields
        for agent in env.agents:
            if agent in saved_state.get("next_time", {}):
                env.internal_global_state["next_time"][agent] = datetime.fromisoformat(
                    saved_state["next_time"][agent]
                )
            if agent in saved_state.get("next_location", {}):
                env.internal_global_state["next_location"][agent] = saved_state[
                    "next_location"
                ][agent]

        # Restore log accumulator
        partial_log = os.path.join(latest, "log_env_partial.json")
        if os.path.exists(partial_log):
            import pandas as pd
            env.df_acc = [pd.read_json(partial_log)]

        # Rebuild agent/phase selectors.
        #
        # Checkpoints are saved at round boundaries — after the last agent
        # completes the "home" phase. At that point:
        #   - phase = "pool" (first phase of next round)
        #   - agent_selection = first agent
        #
        # The agent_selector.next() advances _current_agent THEN returns
        # agent_order[_current_agent - 1]. So after reset() + next(),
        # _current_agent=1 and selected_agent=agents[0].
        #
        # We rebuild selectors fresh and call next() once to position them
        # at the start of the round, matching the saved state.
        from pettingzoo.utils import agent_selector as ag_sel

        env._phase_selector = ag_sel(
            [env.POOL_LOCATION, "pool_after_harvesting", "restaurant", "home"]
        )
        env.phase = env._phase_selector.next()  # -> "pool"

        env._agent_selector = ag_sel(env.agents)
        env.agent_selection = env._agent_selector.next()  # -> first agent

        # Initialize all per-agent state that reset/init_agent would have set
        for agent in env.agents:
            if agent not in env.rewards:
                env.rewards[agent] = 0.0
            if agent not in env.terminations:
                env.terminations[agent] = False

        # Restore population growth state if present
        if hasattr(env, 'agent_join_round') and "agent_join_round" in env_state:
            env.agent_join_round = env_state["agent_join_round"]
            # Update active agent names for dynamic system prompts
            try:
                from simulation.scenarios.fishing.agents.persona_v3.cognition import utils as cognition_utils
                cognition_utils.ACTIVE_AGENT_NAMES = [
                    env.agent_id_to_name.get(a, a) for a in env.agents
                ]
            except ImportError:
                pass

        # Restore governance registry if present
        if "governance_registry" in env_state:
            from simulation.scenarios.fishing.governance import GovernanceRegistry
            env.internal_global_state["governance"] = GovernanceRegistry.from_dict(
                env_state["governance_registry"]
            )

        # Restore random state
        import numpy as np
        random_state_path = os.path.join(latest, "random_state.npy")
        random_meta_path = os.path.join(latest, "random_meta.json")
        if os.path.exists(random_state_path) and os.path.exists(random_meta_path):
            keys = np.load(random_state_path)
            with open(random_meta_path) as f:
                meta = json.load(f)
            env.random.set_state(('MT19937', keys, meta['pos'], meta['has_gauss'], meta['cached_gaussian']))

        # Restore agent memories
        from simulation.persona.memory.associative_memory import Node, NodeType

        for persona_id, persona in personas.items():
            persona_ckpt = os.path.join(latest, persona_id)
            nodes_path = os.path.join(persona_ckpt, "nodes.json")
            embeddings_path = os.path.join(persona_ckpt, "embeddings.json")

            if os.path.exists(nodes_path) and os.path.exists(embeddings_path):
                with open(nodes_path) as f:
                    saved_nodes = json.load(f)
                with open(embeddings_path) as f:
                    saved_embeddings = json.load(f)

                # Clear and reload
                persona.memory.id_to_node = {}
                for node_data in saved_nodes:
                    always_include = node_data.get("always_include", False)
                    if isinstance(always_include, str):
                        always_include = always_include.lower() == "true"
                    node = Node(
                        node_data["id"],
                        NodeType[node_data["type"]],
                        node_data.get("subject"),
                        node_data.get("predicate"),
                        node_data.get("object"),
                        node_data["description"],
                        datetime.strptime(node_data["created"], "%Y-%m-%d %H:%M:%S"),
                        datetime.strptime(node_data["expiration"], "%Y-%m-%d %H:%M:%S"),
                        always_include=always_include,
                    )
                    node.importance_score = node_data.get("importance_score", 0)
                    persona.memory.id_to_node[node_data["id"]] = node
                persona.memory.embeddings = saved_embeddings

        # Restore logger step counter
        if logger is not None and "logger_global_step" in env_state:
            logger.global_step = env_state["logger_global_step"]

        round_num = env_state["num_round"]
        print(f"[Checkpoint] Restored from round {round_num}")
        return round_num


def _serialize_env_state(state: dict) -> dict:
    """Make internal_global_state JSON-serializable."""
    out = {}
    for k, v in state.items():
        if isinstance(v, dict):
            out[k] = {}
            for k2, v2 in v.items():
                if isinstance(v2, datetime):
                    out[k][k2] = v2.isoformat()
                else:
                    out[k][k2] = v2
        elif isinstance(v, datetime):
            out[k] = v.isoformat()
        else:
            out[k] = v
    return out


def _numpy_serializer(obj):
    import numpy as np
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        import numpy as np
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        return super().default(obj)
