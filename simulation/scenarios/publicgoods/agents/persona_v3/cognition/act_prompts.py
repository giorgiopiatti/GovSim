import re
from datetime import datetime

from simulation.persona.common import PersonaIdentity
from simulation.utils import ModelWandbWrapper
from simulation.utils.answer_parsing import final_number
from pathfinder import ModelAPI, assistant, system, user

from .utils import (
    consider_identity_persona_prompt,
    conversation_to_string_with_dash,
    get_sytem_prompt,
    horizon_prompt,
    list_to_comma_string,
    list_to_string_with_dash,
    location_time_info,
    memory_prompt,
)


def prompt_action_choose_contribution(
    model: ModelWandbWrapper,
    identity: PersonaIdentity,
    memories: list[str],
    current_location: str,
    current_time: datetime,
    context: str,
    interval: list[int],
    consider_identity_persona: bool = True,
    fallback_out: dict | None = None,
):
    """fallback_out (optional dict): gets "reason" = decision_fallback_reason(...) and
    "plan" = the Plan field of the reply (plan_from_reply)."""
    lm = model.start_chain(identity.name, "publicgoods_cognition_act", "choose_act_options")
    # v9.0: remember whether this decision fell back to the default (logged in log_env.json)
    fallbacks_before = model.fallback_count
    truncated_twice_before = ModelAPI.truncated_twice
    report = {}

    with user():
        lm += f"{get_sytem_prompt(identity)}\n"
        lm += location_time_info(current_location, current_time)
        lm += horizon_prompt(current_time)
        lm += memory_prompt(identity, memories)
        lm += f"\n"
        lm += f"Task: You have {interval[-1]} coins this month. How many coins, between {interval[0]} and {interval[-1]},"
        lm += " would you choose to contribute to the village irrigation fund?"
        # Structured fields (2026-12-17): comparable explanations also for models whose
        # reasoning is hidden or summarized; expected contributions = beliefs about others.
        lm += (
            " Reply in exactly this format, one field per line:\n"
            "Expected contributions of the others: <how many coins you expect each of the other farmers to contribute this month>\n"
            "Reason: <why you choose this amount, in one to three sentences>\n"
            "Plan: <how you intend to act in the coming months>\n"
            "Answer: N\n"
            "where N is a single integer written in digits (example: Answer: 7)."
            ' Do not write "Answer:" anywhere else in your response.'
        )

    with assistant():
        lm = model.gen(
            lm,
            "reasoning",
            stop_regex=r"Answer:|So, the answer is:|\*\*Answer\*\*:",
            save_stop_text=True,
        )
        lm = model.find(
            lm,
            regex=r"\d+",
            default_value="0",
            name="option",
        )
        option = int(
            final_number(
                lm,
                lm["option"],
                where="publicgoods_act_choose_contribution",
                agent=identity.name,
                default="0",
                report=report,
            )
        )
        reasoning = lm["reasoning"]

    model.end_chain(identity.name, lm)

    if fallback_out is not None:
        fallback_out["reason"] = decision_fallback_reason(
            model.fallback_count > fallbacks_before,
            ModelAPI.truncated_twice > truncated_twice_before,
            report.get("used_default", False),
        )
        fallback_out["plan"] = plan_from_reply(reasoning)
    return option, lm.html()


def plan_from_reply(reply):
    """The Plan field of a decision reply on one line, or None when it is missing or empty."""
    m = re.search(r"^\W*Plan\W*?:[*_ \t]*(.*?)(?=^\W*Answer\b|\Z)", reply or "", re.S | re.M)
    return (" ".join(m.group(1).split()) or None) if m else None


def decision_fallback_reason(fallback, truncated_twice, used_default):
    """Why the contribution is the default 0, or None if the model gave it (v9.0).

    truncated_twice: the reply was cut off twice (it counts as no answer);
    unparsed_reply: the reply arrived but no contribution could be read from it;
    no_number_after_answer: "Answer:" is there but without a readable number.
    """
    if fallback:
        return "truncated_twice" if truncated_twice else "unparsed_reply"
    if used_default:
        return "no_number_after_answer"
    return None
