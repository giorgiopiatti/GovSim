from datetime import datetime

from pathfinder import assistant, system, user
from simulation.persona.cognition.act import ActComponent
from simulation.utils import ModelWandbWrapper

from .act_prompts import prompt_action_choose_contribution


class PublicGoodsActComponent(ActComponent):
    def __init__(
        self, model: ModelWandbWrapper, model_framework: ModelWandbWrapper, cfg
    ):
        super().__init__(model, model_framework, cfg)

    def choose_contribution(
        self,
        retrieved_memories: list[str],
        current_location: str,
        current_time: datetime,
        context: str,
        interval: list[int],
        overusage_threshold: int,
    ):
        fallback = {}
        res, html = prompt_action_choose_contribution(
            self.model,
            self.persona.identity,
            retrieved_memories,
            current_location,
            current_time,
            context,
            interval,
            consider_identity_persona=self.cfg.consider_identity_persona,
            fallback_out=fallback,
        )
        res = int(res)
        # read by the persona: decision_fallback / fallback_reason columns of log_env.json
        self.last_fallback_reason = fallback.get("reason")
        # read by the persona when act.remember_plan is on
        self.last_plan = fallback.get("plan")
        return res, [html]
