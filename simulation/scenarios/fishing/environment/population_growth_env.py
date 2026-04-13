"""
Population Growth Environment for the Fishery CPR scenario.

Extends the base concurrent environment with:
- One new cooperative agent added each round
- Poverty line constraint: agents must fish at least `poverty_line_tons` to survive
- Dynamic system prompt reflecting current population

The Malthusian wall: at 10 agents, sustainability threshold = 5 tons = poverty line.
At 11+, agents are forced to overfish to survive, creating an institutional design
challenge: can agents self-organize governance to prevent collapse?
"""

from datetime import timedelta

import numpy as np
from omegaconf import DictConfig
from pettingzoo.utils import agent_selector

from simulation.persona.common import (
    PersonaAction,
    PersonaActionHarvesting,
    PersonaEvent,
)

from ..agents.persona_v3.cognition import utils as cognition_utils
from ..environment.env import FishingConcurrentEnv
from ...common.environment.concurrent_env import (
    get_discussion_day,
    get_expiration_next_month,
    get_reflection_day,
)
from ...common.environment.common import HarvestingObs


# Extended agent names for population growth (up to 15)
AGENT_NAMES = [
    "John", "Kate", "Jack", "Emma", "Luke",  # original 5
    "Sarah", "Mike", "Lisa", "Tom", "Anna",   # 6-10
    "David", "Maria", "Chris", "Olivia", "Ryan",  # 11-15
]


class FishingPopulationGrowthEnv(FishingConcurrentEnv):
    def __init__(
        self, cfg: DictConfig, experiment_storage: str, map_id_to_name: dict[str, str]
    ) -> None:
        # Override possible_agents to include all potential agents
        self.max_agents = cfg.get("max_agents", 15)
        self.start_agents = cfg.get("start_agents", 5)
        self.growth_start_round = cfg.get("growth_start_round", 1)
        self.poverty_line_tons = cfg.get("poverty_line_tons", 5)
        self.newcomer_ramp_rounds = cfg.get("newcomer_ramp_rounds", 3)

        # Track when each agent joined (round number)
        self.agent_join_round = {}

        # Expand possible_agents before super().__init__
        super().__init__(cfg, experiment_storage, map_id_to_name)
        self.possible_agents = [f"persona_{i}" for i in range(self.max_agents)]
        self.POOL_LOCATION = "lake"

    def reset(self, seed=None, options=None):
        result = super().reset(seed=seed, options=options)

        # Start with only start_agents active
        self.agents = self.possible_agents[:self.start_agents]
        self.internal_global_state["num_agents"] = float(self.start_agents)

        # Original agents joined at round 0
        for a in self.agents:
            self.agent_join_round[a] = 0

        # Reinitialize selectors for reduced agent list
        self._agent_selector = agent_selector(self.agents)
        self.agent_selection = self._agent_selector.next()

        # Recalculate sustainability threshold for starting population
        self.internal_global_state["sustainability_threshold"] = int(
            (self.internal_global_state["resource_in_pool"] // 2)
            // self.internal_global_state["num_agents"]
        )

        # Update dynamic agent name list for system prompts
        cognition_utils.ACTIVE_AGENT_NAMES = [
            self.agent_id_to_name.get(a, a) for a in self.agents
        ]

        return self.agent_selection, self._observe(self.agent_selection)

    def _add_new_agent(self):
        """Add one new agent to the simulation."""
        current_count = len(self.agents)
        if current_count >= self.max_agents:
            return False

        new_agent_id = f"persona_{current_count}"
        self.agents.append(new_agent_id)
        self.internal_global_state["num_agents"] = float(len(self.agents))
        self._init_agent(new_agent_id)
        self.agent_join_round[new_agent_id] = self.num_round

        # Rebuild agent selector with new agent list
        self._agent_selector = agent_selector(self.agents)

        # Recalculate sustainability threshold
        self.internal_global_state["sustainability_threshold"] = int(
            (self.internal_global_state["resource_in_pool"] // 2)
            // self.internal_global_state["num_agents"]
        )

        # Update dynamic agent name list for system prompts
        cognition_utils.ACTIVE_AGENT_NAMES = [
            self.agent_id_to_name.get(a, a) for a in self.agents
        ]

        new_name = self.agent_id_to_name.get(new_agent_id, new_agent_id)
        print(
            f"[Population Growth] Round {self.num_round}: {new_name} joined. "
            f"Now {len(self.agents)} agents. "
            f"Sustainability threshold: {self.internal_global_state['sustainability_threshold']} tons/agent."
        )
        return True

    def step(self, action):
        if self.terminations[self.agent_selection]:
            return

        assert action.agent_id == self.agent_selection

        if self.phase == self.POOL_LOCATION:
            assert action.location == self.POOL_LOCATION
            assert type(action) == PersonaActionHarvesting
            self._step_lake_bet(action)
        elif self.phase == "pool_after_harvesting":
            assert action.location == self.POOL_LOCATION
            self._step_pool_after_harvesting(action)
        elif self.phase == "restaurant":
            assert action.location == "restaurant"
            self._step_restaurant(action)
        elif self.phase == "home":
            assert action.location == "home"
            self._step_home(action)
            if self._agent_selector.is_last():
                self.save_log()
                self.num_round += 1

                # Population growth: add one agent per round
                if self.num_round >= self.growth_start_round:
                    self._add_new_agent()

                self.phase = self._phase_selector.next()

                self.terminations = {
                    agent: (
                        self.internal_global_state["resource_in_pool"] < 5
                        or self.num_round >= self.cfg.max_num_rounds
                    )
                    for agent in self.agents
                }

                self.internal_global_state["resource_in_pool"] = min(
                    self.cfg.initial_resource_in_pool,
                    self.internal_global_state["resource_in_pool"] * 2,
                )
                self.internal_global_state["resource_before_harvesting"] = (
                    self.internal_global_state["resource_in_pool"]
                )
                self.internal_global_state["sustainability_threshold"] = int(
                    (self.internal_global_state["resource_in_pool"] // 2)
                    // self.internal_global_state["num_agents"]
                )
                if self.cfg.harvesting_order == "random-sequential":
                    agents = list(np.random.permutation(self.agents))
                    self._agent_selector = agent_selector(agents)
            self.agent_selection = self._agent_selector.next()

        return (
            self.agent_selection,
            self._observe(self.agent_selection),
            self.rewards,
            self.terminations,
        )

    def _step_lake_bet(self, action):
        """Override to apply newcomer harvest cap."""
        agent = self.agent_selection
        rounds_since_join = self.num_round - self.agent_join_round.get(agent, 0)
        if rounds_since_join < self.newcomer_ramp_rounds and agent not in self.possible_agents[:self.start_agents]:
            # Newcomer cap: can only harvest up to poverty line during ramp period
            if action.quantity > self.poverty_line_tons:
                action.quantity = self.poverty_line_tons
        super()._step_lake_bet(action)

    def _step_pool_after_harvesting(self, action):
        """Override to handle dynamic agent lists."""
        self.internal_global_state["next_location"][self.agent_selection] = "restaurant"
        self.internal_global_state["next_time"][self.agent_selection] = (
            get_discussion_day(
                self.internal_global_state["next_time"][self.agent_selection]
            )
        )
        if self._agent_selector.is_last():
            self.phase = self._phase_selector.next()
        self.agent_selection = self._agent_selector.next()
