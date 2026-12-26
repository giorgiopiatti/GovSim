from typing import Any

from simulation.persona import (
    ActComponent,
    ConverseComponent,
    PerceiveComponent,
    PersonaAgent,
    PersonaOberservation,
    PlanComponent,
    ReflectComponent,
    RetrieveComponent,
    StoreComponent,
)
from simulation.persona.common import (
    ChatObservation,
    PersonaAction,
    PersonaActionChat,
    PersonaActionHarvesting,
    PersonaIdentity,
)
from simulation.persona.embedding_model import EmbeddingModel
from simulation.persona.memory import AssociativeMemory, Scratch
from simulation.scenarios.common.environment import HarvestingObs
from simulation.utils import ModelWandbWrapper

from .cognition import (
    PublicGoodsActComponent,
    PublicGoodsConverseComponent,
    PublicGoodsPlanComponent,
    PublicGoodsReflectComponent,
    PublicGoodsStoreComponent,
)
from .cognition.utils import month_number


class PublicGoodsPersona(PersonaAgent):
    last_collected_resource_num: int
    other_personas: dict[str, "PublicGoodsPersona"]

    converse: PublicGoodsConverseComponent
    act: PublicGoodsActComponent
    last_plan: tuple | None = None  # (date, text) of the plan from the last decision

    def __init__(
        self,
        cfg,
        model: ModelWandbWrapper,
        model_framework: ModelWandbWrapper,
        embedding_model: EmbeddingModel,
        base_path: str,
        memory_cls: type[AssociativeMemory] = AssociativeMemory,
        perceive_cls: type[PerceiveComponent] = PerceiveComponent,
        retrieve_cls: type[RetrieveComponent] = RetrieveComponent,
        store_cls: type[PublicGoodsStoreComponent] = PublicGoodsStoreComponent,
        reflect_cls: type[PublicGoodsReflectComponent] = PublicGoodsReflectComponent,
        plan_cls: type[PublicGoodsPlanComponent] = PublicGoodsPlanComponent,
        act_cls: type[PublicGoodsActComponent] = PublicGoodsActComponent,
        converse_cls: type[PublicGoodsConverseComponent] = PublicGoodsConverseComponent,
    ) -> None:
        super().__init__(
            cfg,
            model,
            model_framework,
            embedding_model,
            base_path,
            memory_cls,
            perceive_cls,
            retrieve_cls,
            store_cls,
            reflect_cls,
            plan_cls,
            act_cls,
            converse_cls,
        )

    def loop(self, obs: HarvestingObs) -> PersonaAction:
        res = []
        self.current_time = obs.current_time  # update current time

        self.perceive.perceive(obs)
        # phase based game

        if obs.current_location == "irrigation fund" and obs.phase == "irrigation fund":
            # Stage 1. Fund situation / Stage 2. Farmers' contribution decisions
            retireved_memory = self.retrieve.retrieve([obs.current_location], 10)
            if self.act.cfg.get("remember_plan", False) and self.last_plan is not None:
                # own plan from the previous decision, before this month's opening message
                # (kept out of the memory store, so it does not start any reflection)
                retireved_memory = [self.last_plan, *retireved_memory]
            if obs.current_resource_num > 0:
                num_resource, html_interactions = (
                    self.act.choose_contribution(
                        retireved_memory,
                        obs.current_location,
                        obs.current_time,
                        obs.context,
                        range(0, obs.current_resource_num + 1),
                        obs.before_harvesting_sustainability_threshold,
                    )
                )
                fallback_reason = getattr(self.act, "last_fallback_reason", None)
                plan = getattr(self.act, "last_plan", None)
                self.last_plan = plan and (
                    obs.current_time,
                    f"Your plan after the decision in month {month_number(obs.current_time)}: {plan}",
                )
                action = PersonaActionHarvesting(
                    self.agent_id,
                    "irrigation fund",
                    num_resource,
                    stats={
                        f"{self.agent_id}_collected_resource": num_resource,
                        "decision_fallback": fallback_reason is not None,
                        "fallback_reason": fallback_reason,
                    },
                    html_interactions=html_interactions,
                )
            else:
                num_resource = 0
                action = PersonaActionHarvesting(
                    self.agent_id,
                    "irrigation fund",
                    num_resource,
                    stats={},
                    html_interactions="<strong>Framework<strong/>: no coins to contribute",
                )
        elif obs.current_location == "irrigation fund" and obs.phase == "pool_after_harvesting":
            # dummy action to register observation
            action = PersonaAction(self.agent_id, "irrigation fund")
        elif obs.current_location == "restaurant":
            # Stage 3. Social Interaction a)
            # Need to first get the identities of the other personas that are in the restaurant
            other_personas_identities = []
            for agent_id, location in obs.current_location_agents.items():
                if location == "restaurant":
                    other_personas_identities.append(
                        self.other_personas_from_id[agent_id].identity
                    )

            (
                conversation,
                _,
                resource_limit,
                html_interactions,
            ) = self.converse.converse_group(
                other_personas_identities,
                obs.current_location,
                obs.current_time,
                obs.context,
                obs.agent_resource_num,
            )
            action = PersonaActionChat(
                self.agent_id,
                "restaurant",
                conversation,
                conversation_resource_limit=resource_limit,
                stats={"conversation_resource_limit": resource_limit},
                html_interactions=html_interactions,
            )
        elif obs.current_location == "home":
            # Stage 3. Social Interaction b)
            # TODO How what should we reflect, what is the initial focal points?
            self.reflect.run(["irrigation fund contributions"])
            action = PersonaAction(self.agent_id, "home")

        self.memory.save()  # periodically save memory
        return action
