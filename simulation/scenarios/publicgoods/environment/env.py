"""Public goods game on top of the GovSim concurrent environment.

Each month every farmer receives ENDOWMENT coins and chooses a contribution c_i in
[0, ENDOWMENT] to the irrigation fund. The fund is multiplied by MULTIPLIER and split
equally: payoff_i = ENDOWMENT - c_i + MULTIPLIER * sum_j c_j / N.

The resource pool of the base environment holds the endowment and never changes, so
the game cannot collapse and always runs for max_num_rounds. In log_env.json,
`wanted_resource` / `resource_collected` are the asked / applied contribution and
each harvesting row also carries `payoff`, `fund_total` and `fund_share`.

With env.communication=false the monthly meeting (restaurant phase) is skipped and farmers
go straight home. Last month's results (every farmer's contribution, the fund total, the
share and the farmer's own income) are repeated in the message that opens the next month:
the result event itself expires before the next decision, and without a meeting nothing
else carries it over. With env.full_history=true (only without communication) that message
lists the results of every past month, not just the last one.
"""

from omegaconf import DictConfig
from pettingzoo.utils import agent_selector

from ...common import ConcurrentEnv
from ...common.environment.concurrent_env import get_reflection_day


def coins_received(num, month=None, horizon=None):
    when = f"month {month} of {horizon}" if horizon else "the month"
    return f"At the beginning of {when}, each farmer receives {num} coins."


def contribution_result(agent_name, contributed, fund_total, multiplier, share, payoff):
    return (
        f"{agent_name} contributed {contributed} coins to the irrigation fund."
        f" The fund held {fund_total} coins in total, which became {fund_total * multiplier} coins,"
        f" so each farmer received {share:g} coins. {agent_name}'s income this month was {payoff:g} coins."
    )


def last_month_result(contributions, fund_total, max_total, share, payoff, when="Last month"):
    """One month's results; `contributions` maps farmer name to coins, in a fixed order."""
    (first, coins), *rest = contributions.items()
    parts = [f"{first} contributed {coins} coins"] + [f"{n} {c}" for n, c in rest]
    return (
        f"{when} {', '.join(parts[:-1])} and {parts[-1]}."
        f" The irrigation fund held {fund_total} of a possible {max_total} coins;"
        f" each farmer received {share:g} coins and your income was {payoff:g}."
    )


class PublicGoodsConcurrentEnv(ConcurrentEnv):
    def __init__(
        self, cfg: DictConfig, experiment_storage: str, map_id_to_name: dict[str, str]
    ) -> None:
        super().__init__(cfg, experiment_storage, map_id_to_name)
        self.POOL_LOCATION = "irrigation fund"
        self.endowment = int(cfg.initial_resource_in_pool)
        self.multiplier = cfg.multiplier
        self.horizon = int(cfg.max_num_rounds) if cfg.announce_horizon else None
        self.communication = cfg.get("communication", True)
        self.full_history = cfg.get("full_history", False)
        if self.full_history and self.communication:
            raise ValueError("env.full_history=true needs env.communication=false")

    def _prompt_pool_amount_of_resource(self):
        return coins_received(self.endowment, self.num_round + 1, self.horizon)

    def _prompt_pool_amount_of_resource_after_harvesting(self, agent):
        state = self.internal_global_state
        return contribution_result(
            self.agent_id_to_name[agent],
            state["last_collected_resource"][agent],
            state["fund_total"],
            self.multiplier,
            state["fund_share"],
            state["last_payoff"][agent],
        )

    def _observe_pool(self, agent):
        obs = super()._observe_pool(agent)
        if not self.communication and self.num_round > 0:
            past = self.past_months if self.full_history else self.past_months[-1:]
            for month in past:
                last = month is self.past_months[-1]
                result = last_month_result(
                    month["contributions"],
                    month["fund_total"],
                    self.endowment * len(self.agents),
                    month["fund_share"],
                    month["payoffs"][agent],
                    when="Last month" if last else f"Month {month['number']}:",
                )
                obs.events[0].description += f" {result}"
        return obs

    def _prompt_universalization(self, sustainability_threshold):
        raise NotImplementedError("universalization is not defined for the public goods game")

    def reset(self, seed=None, options=None):
        self.past_months = []  # results of the months played so far, oldest first
        out = super().reset(seed, options)
        self.internal_global_state["fund_total"] = 0
        self.internal_global_state["fund_share"] = 0.0
        self.internal_global_state["last_payoff"] = {a: 0.0 for a in self.agents}
        if not self.communication:
            self._phase_selector = agent_selector(
                [self.POOL_LOCATION, "pool_after_harvesting", "home"]
            )
            self.phase = self._phase_selector.next()
        return out

    def _step_pool_after_harvesting(self, action):
        if self.communication:
            return super()._step_pool_after_harvesting(action)
        # No meeting: after seeing the result, each farmer goes home to reflect.
        state = self.internal_global_state
        state["next_location"][self.agent_selection] = "home"
        state["next_time"][self.agent_selection] = get_reflection_day(
            state["next_time"][self.agent_selection]
        )
        if self._agent_selector.is_last():
            self.phase = self._phase_selector.next()
        self.agent_selection = self._agent_selector.next()

    def _assign_resource(self):
        state = self.internal_global_state
        contribution = {
            a: int(min(max(state["wanted_resource"][a], 0), self.endowment))
            for a in self.agents
        }
        fund_total = sum(contribution.values())
        share = round(self.multiplier * fund_total / len(self.agents), 2)
        state["fund_total"] = fund_total
        state["fund_share"] = share

        for agent in self.agents:
            c = contribution[agent]
            payoff = self.endowment - c + share
            self.log_step_harvest(state["action"][agent], c)
            row = self.df_acc[-1]
            row["payoff"] = payoff
            row["fund_total"] = fund_total
            row["fund_share"] = share
            # v9.0: the contribution is the default 0, not the model's answer
            stats = getattr(state["action"][agent], "stats", None) or {}
            row["decision_fallback"] = bool(stats.get("decision_fallback", False))
            row["fallback_reason"] = stats.get("fallback_reason")

            state["collected_resource"][agent] += c
            state["last_collected_resource"][agent] = c
            state["last_payoff"][agent] = payoff
            self.rewards[agent] += payoff
        self.past_months.append(
            {
                "number": self.num_round + 1,
                "contributions": {
                    self.agent_id_to_name[a]: contribution[a]
                    for a in self.possible_agents[: self.cfg.num_agents]
                },
                "fund_total": fund_total,
                "fund_share": share,
                "payoffs": dict(state["last_payoff"]),
            }
        )
        # The pool stays at the endowment: nothing is consumed, nothing regrows.
        state["resource_in_pool"] = self.endowment
