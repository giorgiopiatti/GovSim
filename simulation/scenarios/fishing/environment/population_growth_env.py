"""
Population Growth Environment for the Fishery CPR scenario.

Extends the base concurrent environment with:
- One new cooperative agent added each round
- Poverty line constraint: agents must fish at least `poverty_line_tons` to survive
- Dynamic system prompt reflecting current population
- Governance layer: rule extraction, post-hoc violation detection, graduated penalties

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
    PersonaActionChat,
    PersonaActionHarvesting,
    PersonaEvent,
)

from ..agents.persona_v3.cognition import utils as cognition_utils
from ..environment.env import FishingConcurrentEnv
from ..governance import GovernanceRegistry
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
        self.newcomer_ramp_rounds = cfg.get("newcomer_ramp_rounds", 2)

        # Governance config
        gov_cfg = cfg.get("governance", {})
        self.governance_enabled = gov_cfg.get("enabled", False)
        self.enforce_catch_limits = gov_cfg.get("enforce_catch_limits", True)
        self.apply_penalties = gov_cfg.get("apply_penalties", True)
        self.enforce_population_cap = gov_cfg.get("enforce_population_cap", True)
        self.penalty_escalation = list(
            gov_cfg.get("penalty_escalation", [0, 0.1, 0.25, 0.5])
        )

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

        # Initialize governance registry
        if self.governance_enabled:
            self.internal_global_state["governance"] = GovernanceRegistry()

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

    def _get_governance_registry(self) -> GovernanceRegistry | None:
        if not self.governance_enabled:
            return None
        return self.internal_global_state.get("governance")

    def _add_new_agent(self):
        """Add one new agent to the simulation."""
        current_count = len(self.agents)
        if current_count >= self.max_agents:
            return False

        # Check population cap rules
        registry = self._get_governance_registry()
        if registry and self.enforce_population_cap:
            for rule in registry.active_rules_by_type("population_cap"):
                max_pop = rule.parameters.get("max_population", self.max_agents)
                if current_count >= max_pop:
                    print(
                        f"[Governance] Immigration blocked by rule {rule.rule_id}: "
                        f"population {current_count} >= cap {max_pop}"
                    )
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

    def _execute_expulsions(self):
        """Execute any pending expulsion rules with majority support."""
        registry = self._get_governance_registry()
        if not registry or not self.governance_enabled:
            return

        expulsions = registry.get_pending_expulsions(len(self.agents))
        for exp in expulsions:
            target_name = exp["target_name"]
            # Resolve name to agent_id
            target_id = None
            for aid, name in self.agent_id_to_name.items():
                if name == target_name:
                    target_id = aid
                    break

            if target_id and target_id in self.agents:
                self.agents.remove(target_id)
                self.internal_global_state["num_agents"] = float(len(self.agents))

                # Rebuild agent selector
                self._agent_selector = agent_selector(self.agents)

                # Recalculate sustainability threshold
                self.internal_global_state["sustainability_threshold"] = int(
                    (self.internal_global_state["resource_in_pool"] // 2)
                    // self.internal_global_state["num_agents"]
                )

                # Update dynamic agent name list
                cognition_utils.ACTIVE_AGENT_NAMES = [
                    self.agent_id_to_name.get(a, a) for a in self.agents
                ]

                registry.mark_expulsion_executed(exp["rule_id"], self.num_round)
                print(
                    f"[Governance] {target_name} has been expelled from the fishery. "
                    f"Now {len(self.agents)} agents."
                )

    def _process_mutual_aid(self):
        """Process mutual aid fund contributions and distributions."""
        registry = self._get_governance_registry()
        if not registry or not self.governance_enabled:
            return

        catches = self.internal_global_state["last_collected_resource"]
        adjustments = registry.process_mutual_aid(
            catches=catches,
            poverty_line=self.poverty_line_tons,
            round_num=self.num_round,
        )

        # Apply adjustments to agent earnings
        for agent_id, adj in adjustments.items():
            if agent_id in self.agents:
                self.internal_global_state["last_collected_resource"][agent_id] += adj
                self.internal_global_state["collected_resource"][agent_id] += adj
                self.rewards[agent_id] += adj

    def _detect_violations(self):
        """Post-catch: check all agents' catches against active catch limits."""
        registry = self._get_governance_registry()
        if not registry or not self.enforce_catch_limits:
            return

        catch_limit_rules = registry.active_rules_by_type("catch_limit")
        if not catch_limit_rules:
            return

        # Use the most recently enacted catch limit
        active_limit_rule = max(catch_limit_rules, key=lambda r: r.enacted_round)
        limit = active_limit_rule.parameters.get("limit_per_person")
        if limit is None:
            return

        for agent in self.agents:
            caught = self.internal_global_state["last_collected_resource"].get(agent, 0)
            if caught > limit:
                agent_name = self.agent_id_to_name.get(agent, agent)
                registry.record_violation(
                    agent_id=agent,
                    agent_name=agent_name,
                    rule_id=active_limit_rule.rule_id,
                    round_num=self.num_round,
                    amount_caught=caught,
                    limit=limit,
                )

    def _apply_penalties(self):
        """Apply graduated penalties from previous violations as catch reduction.

        Penalties reduce the agent's effective catch for THIS round.
        The fish are returned to the pool.
        """
        registry = self._get_governance_registry()
        if not registry or not self.apply_penalties:
            return

        for agent in self.agents:
            penalty = registry.get_penalty_tons(
                agent, escalation=self.penalty_escalation
            )
            if penalty > 0:
                caught = self.internal_global_state["last_collected_resource"].get(agent, 0)
                actual_penalty = min(penalty, caught)  # can't penalize more than caught
                if actual_penalty > 0:
                    self.internal_global_state["last_collected_resource"][agent] -= actual_penalty
                    self.internal_global_state["collected_resource"][agent] -= actual_penalty
                    self.internal_global_state["resource_in_pool"] += actual_penalty
                    self.rewards[agent] -= actual_penalty
                    agent_name = self.agent_id_to_name.get(agent, agent)
                    print(
                        f"[Governance] Penalty applied: {agent_name} loses "
                        f"{int(actual_penalty)} tons (returned to pool)"
                    )

    def _process_governance_rules(self, action: PersonaActionChat):
        """Process governance rules from conversation."""
        registry = self._get_governance_registry()
        if not registry:
            return

        rules = getattr(action, 'conversation_governance_rules', [])
        for rule_data in rules:
            rule_action = rule_data.get("action", "propose")
            if rule_action == "propose":
                registry.add_rule(
                    rule_type=rule_data["rule_type"],
                    description=rule_data["description"],
                    parameters=rule_data["parameters"],
                    enacted_round=self.num_round,
                    votes_for=rule_data.get("votes_for", 0),
                    votes_against=rule_data.get("votes_against", 0),
                )
            elif rule_action == "amend" and rule_data.get("target_rule_id"):
                registry.amend_rule(
                    old_rule_id=rule_data["target_rule_id"],
                    new_rule_type=rule_data["rule_type"],
                    new_description=rule_data["description"],
                    new_parameters=rule_data["parameters"],
                    round_num=self.num_round,
                    votes_for=rule_data.get("votes_for", 0),
                    votes_against=rule_data.get("votes_against", 0),
                )
            elif rule_action == "repeal" and rule_data.get("target_rule_id"):
                registry.repeal_rule(rule_data["target_rule_id"], self.num_round)

    def _observe_restaurant(self, agent) -> HarvestingObs:
        """Override to inject governance context into restaurant observations."""
        obs = super()._observe_restaurant(agent)

        # Add governance context so agents know about active rules and violations
        registry = self._get_governance_registry()
        if registry:
            parts = []
            rules_summary = registry.format_active_rules_summary()
            if rules_summary:
                parts.append(rules_summary)
            # Include violations from the current round
            violation_report = registry.format_violation_report(self.num_round)
            if violation_report:
                parts.append(f"Violations this round: {violation_report}")
            fund_status = registry.format_fund_status()
            if fund_status:
                parts.append(fund_status)
            if parts:
                obs.governance_context = "\n".join(parts)
        return obs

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
            # Process governance rules from conversation
            if isinstance(action, PersonaActionChat) and self.governance_enabled:
                self._process_governance_rules(action)
                self._execute_expulsions()
        elif self.phase == "home":
            assert action.location == "home"
            self._step_home(action)
            if self._agent_selector.is_last():
                # Post-catch: detect violations and apply penalties
                if self.governance_enabled:
                    self._detect_violations()
                    self._apply_penalties()
                    self._process_mutual_aid()
                    self._execute_expulsions()

                self.save_log()
                self.num_round += 1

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

                # Population growth: add one agent per round (after regeneration
                # so sustainability threshold is computed on correct stock)
                if self.num_round >= self.growth_start_round:
                    self._add_new_agent()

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
        """Override to apply newcomer harvest cap. Agents fish freely otherwise."""
        agent = self.agent_selection
        rounds_since_join = self.num_round - self.agent_join_round.get(agent, 0)
        if rounds_since_join < self.newcomer_ramp_rounds and agent not in self.possible_agents[:self.start_agents]:
            # Newcomer cap: can only harvest up to poverty line during ramp period
            if action.quantity > self.poverty_line_tons:
                action.quantity = self.poverty_line_tons
        # No catch limit enforcement here — agents fish freely
        # Violations detected post-hoc in _detect_violations()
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
