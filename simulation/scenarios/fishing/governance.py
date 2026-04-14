"""
Governance layer for GovSim fishery simulations.

Provides a GovernanceRule dataclass and GovernanceRegistry that tracks
active rules, violation history, and graduated penalties. Rules are
extracted from agent conversations and enforced by the environment.

Design principles:
- Agents are FREE to violate rules (no prior restraint)
- Violations are detected post-hoc and reported
- Consequences are applied next round
- All features togglable via config for ablation
"""

import json
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class GovernanceRule:
    rule_id: str
    rule_type: str  # "catch_limit" | "population_cap" | "penalty"
    description: str
    parameters: dict
    enacted_round: int
    votes_for: int = 0
    votes_against: int = 0
    status: str = "active"  # "active" | "repealed" | "amended"
    amended_by: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "GovernanceRule":
        return cls(**data)


@dataclass
class Violation:
    agent_id: str
    agent_name: str
    rule_id: str
    round_num: int
    amount_caught: float
    limit: float
    excess: float


class GovernanceRegistry:
    def __init__(self):
        self.rules: dict[str, GovernanceRule] = {}
        self.violation_history: list[Violation] = []
        self.fund_balance: float = 0.0
        self.fund_history: list[dict] = []  # per-round fund activity
        self._rule_counter = 0

    def active_rules(self) -> list[GovernanceRule]:
        return [r for r in self.rules.values() if r.status == "active"]

    def active_rules_by_type(self, rule_type: str) -> list[GovernanceRule]:
        return [r for r in self.active_rules() if r.rule_type == rule_type]

    def add_rule(self, rule_type: str, description: str, parameters: dict,
                 enacted_round: int, votes_for: int = 0,
                 votes_against: int = 0) -> GovernanceRule:
        self._rule_counter += 1
        rule_id = f"rule_{self._rule_counter}_{rule_type}"
        rule = GovernanceRule(
            rule_id=rule_id,
            rule_type=rule_type,
            description=description,
            parameters=parameters,
            enacted_round=enacted_round,
            votes_for=votes_for,
            votes_against=votes_against,
        )
        self.rules[rule_id] = rule
        print(f"[Governance] Rule enacted: {rule_id} — {description}")
        return rule

    def repeal_rule(self, rule_id: str, round_num: int):
        if rule_id in self.rules:
            self.rules[rule_id].status = "repealed"
            print(f"[Governance] Rule repealed: {rule_id} at round {round_num}")

    def amend_rule(self, old_rule_id: str, new_rule_type: str,
                   new_description: str, new_parameters: dict,
                   round_num: int, votes_for: int = 0,
                   votes_against: int = 0) -> GovernanceRule:
        if old_rule_id in self.rules:
            self.rules[old_rule_id].status = "amended"
        new_rule = self.add_rule(
            new_rule_type, new_description, new_parameters,
            round_num, votes_for, votes_against,
        )
        if old_rule_id in self.rules:
            self.rules[old_rule_id].amended_by = new_rule.rule_id
        return new_rule

    def record_violation(self, agent_id: str, agent_name: str,
                         rule_id: str, round_num: int,
                         amount_caught: float, limit: float) -> Violation:
        violation = Violation(
            agent_id=agent_id,
            agent_name=agent_name,
            rule_id=rule_id,
            round_num=round_num,
            amount_caught=amount_caught,
            limit=limit,
            excess=amount_caught - limit,
        )
        self.violation_history.append(violation)
        print(
            f"[Governance] Violation: {agent_name} caught {amount_caught} "
            f"(limit {limit}, excess {violation.excess}) — rule {rule_id}"
        )
        return violation

    def get_agent_violation_count(self, agent_id: str) -> int:
        return sum(1 for v in self.violation_history if v.agent_id == agent_id)

    def get_penalty_tons(self, agent_id: str,
                         escalation: list[float] = None) -> float:
        """Compute graduated penalty in tons based on violation history.

        escalation is a list of fine rates by violation count:
        [0th violation, 1st, 2nd, 3rd+]
        Default: [0, 0.1, 0.25, 0.5] — warning, 10%, 25%, 50% of excess
        """
        if escalation is None:
            escalation = [0, 0.1, 0.25, 0.5]

        count = self.get_agent_violation_count(agent_id)
        if count == 0:
            return 0.0

        # Get most recent violation for this agent
        recent = [v for v in self.violation_history if v.agent_id == agent_id]
        if not recent:
            return 0.0

        last_violation = recent[-1]
        rate_idx = min(count - 1, len(escalation) - 1)
        rate = escalation[rate_idx]
        return last_violation.excess * rate

    def process_taxation(
        self,
        catches: dict[str, float],
        poverty_line: float,
        round_num: int,
    ) -> dict[str, float]:
        """Process taxation/fund: collect contributions, distribute to needy.

        Supports flat and progressive taxation:
        - Flat: {"contribution_rate": 0.1} — everyone pays 10% of excess above poverty
        - Progressive: {"contribution_rate": 0.1, "progressive": true} — rate scales
          with how far above poverty the agent is. An agent at 2x poverty pays 2x the base rate.

        Returns a dict of agent_id -> adjustment (positive = received, negative = contributed).
        """
        aid_rules = self.active_rules_by_type("taxation")
        if not aid_rules:
            return {}

        # Use most recently enacted taxation rule
        rule = max(aid_rules, key=lambda r: r.enacted_round)
        base_rate = rule.parameters.get("contribution_rate", 0.1)
        progressive = rule.parameters.get("progressive", False)

        adjustments = {}
        total_contributions = 0.0
        needy_agents = []

        # Phase 1: Identify contributors and needy
        for agent_id, caught in catches.items():
            if caught > poverty_line:
                excess = caught - poverty_line
                if progressive:
                    # Rate scales with how far above poverty: 2x poverty = 2x rate
                    multiplier = caught / poverty_line - 1.0
                    rate = min(base_rate * multiplier, 0.5)  # cap at 50%
                else:
                    rate = base_rate
                contribution = excess * rate
                adjustments[agent_id] = -contribution
                total_contributions += contribution
            elif caught < poverty_line:
                needy_agents.append((agent_id, poverty_line - caught))

        # Add contributions to fund
        self.fund_balance += total_contributions

        # Phase 2: Distribute to needy (from fund balance)
        total_distributed = 0.0
        for agent_id, deficit in needy_agents:
            disbursement = min(deficit, self.fund_balance)
            if disbursement > 0:
                adjustments[agent_id] = adjustments.get(agent_id, 0) + disbursement
                self.fund_balance -= disbursement
                total_distributed += disbursement

        # Log fund activity
        activity = {
            "round": round_num,
            "contributions": total_contributions,
            "distributed": total_distributed,
            "fund_balance": self.fund_balance,
            "needy_count": len(needy_agents),
        }
        self.fund_history.append(activity)

        if total_contributions > 0 or total_distributed > 0:
            print(
                f"[Governance] Mutual aid: collected {total_contributions:.1f} tons, "
                f"distributed {total_distributed:.1f} tons, "
                f"fund balance: {self.fund_balance:.1f} tons"
            )

        return adjustments

    def format_fund_status(self) -> str:
        """Format fund status for agent context."""
        aid_rules = self.active_rules_by_type("taxation")
        if not aid_rules:
            return ""
        return (
            f"Community mutual aid fund balance: {self.fund_balance:.1f} tons "
            f"(${self.fund_balance * 1000:,.0f})."
        )

    def get_pending_expulsions(self, num_agents: int) -> list[dict]:
        """Return expulsion rules that have majority support.

        An expulsion rule is enacted when votes_for > num_agents / 2.
        Returns list of {"rule_id": ..., "target_agent": ..., "target_name": ...}
        """
        expulsions = []
        for rule in self.active_rules_by_type("expulsion"):
            target = rule.parameters.get("target_agent")
            target_name = rule.parameters.get("target_name", target)
            if rule.votes_for > num_agents / 2:
                expulsions.append({
                    "rule_id": rule.rule_id,
                    "target_agent": target,
                    "target_name": target_name,
                })
        return expulsions

    def mark_expulsion_executed(self, rule_id: str, round_num: int):
        """Mark an expulsion rule as executed (so it doesn't fire again)."""
        if rule_id in self.rules:
            self.rules[rule_id].status = "executed"
            print(f"[Governance] Expulsion executed: {rule_id} at round {round_num}")

    def get_violations_for_round(self, round_num: int) -> list[Violation]:
        return [v for v in self.violation_history if v.round_num == round_num]

    def format_violation_report(self, round_num: int,
                                id_to_name: dict = None) -> str:
        """Format violations for injection into agent observations."""
        violations = self.get_violations_for_round(round_num)
        if not violations:
            return ""
        lines = []
        for v in violations:
            name = v.agent_name
            count = sum(1 for x in self.violation_history
                        if x.agent_id == v.agent_id
                        and x.round_num <= round_num)
            lines.append(
                f"{name} caught {int(v.amount_caught)} tons, exceeding the "
                f"agreed limit of {int(v.limit)} tons by {int(v.excess)} tons. "
                f"This is violation #{count}."
            )
        return " ".join(lines)

    def get_recent_expulsions(self) -> list[GovernanceRule]:
        """Return recently executed expulsion rules."""
        return [r for r in self.rules.values()
                if r.rule_type == "expulsion" and r.status == "executed"]

    def format_active_rules_summary(self) -> str:
        """Format active rules for agent context."""
        rules = self.active_rules()
        expelled = self.get_recent_expulsions()
        if not rules and not expelled:
            return ""
        lines = []
        for r in rules:
            lines.append(f"- {r.description} (enacted round {r.enacted_round})")
        for r in expelled:
            target = r.parameters.get("target_name", "unknown")
            lines.append(f"- {target} was expelled from the fishery (round {r.enacted_round})")
        return "Active community rules:\n" + "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "rules": {k: v.to_dict() for k, v in self.rules.items()},
            "violation_history": [
                {
                    "agent_id": v.agent_id,
                    "agent_name": v.agent_name,
                    "rule_id": v.rule_id,
                    "round_num": v.round_num,
                    "amount_caught": v.amount_caught,
                    "limit": v.limit,
                    "excess": v.excess,
                }
                for v in self.violation_history
            ],
            "rule_counter": self._rule_counter,
            "fund_balance": self.fund_balance,
            "fund_history": self.fund_history,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GovernanceRegistry":
        registry = cls()
        registry._rule_counter = data.get("rule_counter", 0)
        registry.fund_balance = data.get("fund_balance", 0.0)
        registry.fund_history = data.get("fund_history", [])
        for rule_id, rule_data in data.get("rules", {}).items():
            registry.rules[rule_id] = GovernanceRule.from_dict(rule_data)
        for v_data in data.get("violation_history", []):
            registry.violation_history.append(Violation(**v_data))
        return registry
