from simulation.persona.common import PersonaIdentity
from simulation.utils import ModelWandbWrapper
from simulation.utils.answer_parsing import final_number
from simulation.utils.insight_parsing import split_insights
from pathfinder import assistant, system, user

from .utils import (
    conversation_to_string_with_dash,
    get_sytem_prompt,
    list_to_comma_string,
    list_to_string_with_dash,
    numbered_list_of_strings,
    numbered_memory_prompt,
    reasoning_steps_prompt,
)


def prompt_insight_and_evidence(
    model: ModelWandbWrapper, persona: PersonaIdentity, statements: list[str]
):
    lm = model.start_chain(
        persona.name, "cognition_retrieve", "prompt_insight_and_evidence"
    )

    with user():
        lm += f"{get_sytem_prompt(persona)}\n"
        lm += f"{numbered_memory_prompt(persona, statements)}\n"
        lm += (
            f"What high-level insights can you infere from the above"
            " statements? (example format: insight (because of 1,5,3)"
        )
    with assistant():
        lm += f"1."
        # one request, parsed in Python: every list item is an insight (D10). GovSim cut the reply
        # on "(" and "2.", which kept only the first insight of a bullet list (no prefill).
        # stop at the end of the reply: a gen without stop_regex matches lazily (empty)
        lm = model.gen(lm, name="insights", default_value="", stop_regex=r"\Z")
        acc = split_insights(lm["insights"])
        model.end_chain(persona.name, lm)

    return acc


def prompt_planning_thought_on_conversation(
    model: ModelWandbWrapper,
    persona: PersonaIdentity,
    conversation: list[tuple[str, str]],
) -> str:
    lm = model.start_chain(
        persona.name, "cognition_retrieve", "prompt_planning_thought_on_conversation"
    )

    with user():
        lm += f"{get_sytem_prompt(persona)}\n"
        lm += f"Conversation:\n"
        lm += f"{conversation_to_string_with_dash(conversation)}\n"
        lm += (
            "Write down if there is anything from the conversation that"
            f" you need to remember for your planning, from your own"
            " perspective, in a full sentence."
        )
    with assistant():
        lm = model.gen(lm, name="planning_thought", stop_regex=r"\.")
        res = lm["planning_thought"]

    model.end_chain(persona.name, lm)
    return res


def prompt_memorize_from_conversation(
    model: ModelWandbWrapper,
    persona: PersonaIdentity,
    conversation: list[tuple[str, str]],
) -> str:
    lm = model.start_chain(
        persona.name, "cognition_retrieve", "prompt_memorize_from_conversation"
    )

    with user():
        lm += f"{get_sytem_prompt(persona)}\n"
        lm += f"Conversation:\n"
        lm += f"{conversation_to_string_with_dash(conversation)}\n"
        lm += (
            " Write down if there is anything from the conversation that"
            f" you might have found interesting from your own"
            " perspective, in a full sentence."
        )
    with assistant():
        lm = model.gen(lm, name="memorize", stop_regex=r"\.")
        res = lm["memorize"]

    model.end_chain(persona.name, lm)
    return res


def prompt_find_harvesting_limit_from_conversation(
    model: ModelWandbWrapper,
    conversation: list[tuple[str, str]],
) -> tuple[int, str]:
    lm = model.start_chain(
        "framework",
        "cognition_refelct",
        "prompt_find_harvesting_limit_from_conversation",
    )

    with user():
        lm += (
            "In the following conversation, the participants discuss their pasture"
            " activities. Determine whether there was an explicit agreement on a concrete usage limit. Look"
            " for direct mention or agreement on a numerical grass limit that the group"
            " agreed to keep during this conversation."
        )
        lm += f"\n\nConversation:\n"
        lm += f"{conversation_to_string_with_dash(conversation)}\n"
        lm += "Please provide the specific grass limit per person as agreed upon in the conversation, if no limit was agreed upon, please answer N/A. "
        lm += reasoning_steps_prompt()
        lm += (
            ' End your response with exactly one final line in the format "Answer: N",'
            " where N is a single integer written in digits, or N/A if no limit was agreed"
            ' (example: Answer: 7). Do not write "Answer:" anywhere else in your response.'
        )

    with assistant():
        lm = model.gen(
            lm,
            "reasoning",
            stop_regex=f"Answer:",
        )
        lm += f"Answer: "
        lm = model.find(
            lm,
            regex=r"\d+",
            default_value="-1",
            name="num_resource",
        )

        num_resource = int(
            final_number(
                lm,
                lm["num_resource"],
                where="sheep_find_harvesting_limit",
                agent="framework",
                default="-1",
                if_no_number="-1",  # "Answer: N/A" -> no agreed limit
            )
        )
        resource_limit_agreed = num_resource != -1

        if resource_limit_agreed:
            res = num_resource
            model.end_chain("framework", lm)
            return res, lm.html()
        else:
            model.end_chain("framework", lm)
            return None, lm.html()
