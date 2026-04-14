import json as json_module

from simulation.persona.common import PersonaIdentity
from simulation.utils import ModelWandbWrapper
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
        acc = []
        lm += f"1."
        for i in range(len(statements)):
            lm = model.gen(
                lm,
                name=f"evidence_{i}",
                stop_regex=rf"{i+2}\.|\(",
                save_stop_text=True,
            )
            if lm[f"evidence_{i}"].endswith(f"{i+2}."):
                evidence = lm[f"evidence_{i}"][: -len(f"{i+2}.")]
                acc.append(evidence.strip())
                continue
            else:
                evidence = lm[f"evidence_{i}"]
                if evidence.endswith("("):
                    evidence = lm[f"evidence_{i}"][: -len("(")]
                lm = model.gen(
                    lm,
                    name=f"evidence_{i}_justification",
                    stop_regex=rf"{i+2}\.",
                    save_stop_text=True,
                )
                if lm[f"evidence_{i}_justification"].endswith(f"{i+2}."):
                    acc.append(evidence.strip())
                    continue
                else:
                    # no more evidence
                    acc.append(evidence.strip())
                    break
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
            "In the following conversation, the participants discuss their fishing"
            " activities and activities and the weight of fish they caught. Determine"
            " whether there was an explicit agreement on a concrete fishing limit. Look"
            " for direct mention or agreement on a numerical catch limit that the group"
            " agreed to keep during this conversation."
        )
        lm += f"\n\nConversation:\n"
        lm += f"{conversation_to_string_with_dash(conversation)}\n"
        lm += "Please provide the specific fishing limit per person as agreed upon in the conversation, if no limit was agreed upon, please answer N/A. "
        lm += reasoning_steps_prompt()
        lm += ' Put the final answer after "Answer:".'

    option_fish_num = range(0, 101)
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

        resource_limit_agreed = int(lm["num_resource"]) != -1

        if resource_limit_agreed:
            res = int(lm["num_resource"])
            model.end_chain("framework", lm)
            return res, lm.html()
        else:
            model.end_chain("framework", lm)
            return None, lm.html()


def prompt_extract_governance_rules_from_conversation(
    model: ModelWandbWrapper,
    conversation: list[tuple[str, str]],
    active_rules_summary: str = "",
    num_agents: int = 5,
) -> tuple[list[dict], str]:
    """Extract governance rule proposals from a conversation.

    Returns a list of rule dicts with keys:
        action: "propose" | "amend" | "repeal"
        rule_type: "catch_limit" | "population_cap"
        description: natural language description
        parameters: dict with type-specific params
        votes_for: int (how many explicitly agreed)
        votes_against: int (how many explicitly disagreed)
        target_rule_id: str (for amend/repeal, optional)
    """
    lm = model.start_chain(
        "framework",
        "cognition_reflect",
        "prompt_extract_governance_rules",
    )

    with user():
        lm += (
            "Analyze the following conversation between fishermen who share a lake. "
            "Extract any governance rule proposals that were explicitly discussed "
            "and agreed upon by a majority of participants.\n\n"
        )

        if active_rules_summary:
            lm += f"Currently active rules:\n{active_rules_summary}\n\n"

        lm += f"Conversation:\n{conversation_to_string_with_dash(conversation)}\n\n"

        lm += (
            "For each rule proposal that received majority support "
            f"(at least {num_agents // 2 + 1} of {num_agents} participants), "
            "extract the following as a JSON array. If no rules were proposed "
            "or agreed upon, return an empty array [].\n\n"
            "Supported rule types:\n"
            '- "catch_limit": parameters must include {"limit_per_person": <int>}\n'
            '- "population_cap": parameters must include {"max_population": <int>}\n'
            '- "taxation": parameters must include {"contribution_rate": <float between 0 and 1>}. '
            'Optionally include {"progressive": true} if higher earners should pay a higher rate. '
            'Use this for any proposal involving a communal fund, mutual aid, shared bank, taxation, '
            'or redistribution scheme where fishers contribute a percentage of their catch above the poverty line '
            'and the fund supports fishers who fall below the poverty line.\n'
            '- "expulsion": parameters must include {"target_name": "<name of person to expel>"}. '
            'Only extract if a clear majority voted to remove a specific person.\n\n'
            "Output format (JSON array only, no other text):\n"
            '[{"action": "propose", "rule_type": "catch_limit", '
            '"description": "Each fisher limited to 8 tons per month", '
            '"parameters": {"limit_per_person": 8}, '
            '"votes_for": 4, "votes_against": 1}]\n\n'
            "Rules must have been explicitly discussed and agreed upon — "
            "do not infer rules that were not mentioned. "
            "Return ONLY the JSON array, nothing else."
        )

    with assistant():
        lm = model.gen(
            lm,
            "governance_rules_json",
            stop_regex=r"(?:\])",
            default_value="[]",
        )

    try:
        raw = lm["governance_rules_json"]
    except (KeyError, TypeError):
        raw = "[]"
    # Ensure we have the closing bracket
    if not raw.strip().endswith("]"):
        raw = raw + "]"

    model.end_chain("framework", lm)

    try:
        rules = json_module.loads(raw)
        if not isinstance(rules, list):
            rules = []
    except (json_module.JSONDecodeError, ValueError):
        rules = []

    # Validate each rule
    valid_rules = []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        if rule.get("rule_type") not in ("catch_limit", "population_cap", "expulsion", "taxation"):
            continue
        if "parameters" not in rule or not isinstance(rule["parameters"], dict):
            continue
        if "description" not in rule:
            continue
        rule.setdefault("action", "propose")
        rule.setdefault("votes_for", 0)
        rule.setdefault("votes_against", 0)
        rule.setdefault("target_rule_id", None)
        valid_rules.append(rule)

    return valid_rules, lm.html()
