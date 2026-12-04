"""One API request per LLM chain, and markdown-tolerant literal markers.

Spec under test (ModelWandbWrapper + pathfinder ModelAPI):
1. Within one chain (start_chain -> gen -> find/select/literals) the backend's
   request_api is called exactly once, whatever the reply holds (empty, None,
   no marker, fully consumed by gen). A find/select on an exhausted reply must
   fail to parse -> default value, LLM_FALLBACK log, fallback_count increases.
2. A new chain sends a new request.
3. Literal assistant markers (`lm += "Answer: "`) written by the model with
   markdown or different spacing still let the next find/select read the value
   that follows the marker in the same reply.
4. Well-formed replies parse exactly as before.

Only request_api is faked; no network. One test uses the real WandbLogger with
wandb disabled.
"""

import logging

from pathfinder import ModelAPI, assistant, user
from simulation.utils.logger import WandbLogger
from simulation.utils.models import ModelWandbWrapper

FALLBACK_TOKEN = "LLM_FALLBACK"
SPEAKERS = ["John", "Kate", "Jack", "Emma", "Luke"]


class StubLogger:
    def get_agent_chain(self, *args, **kwargs):
        return None

    def start_chain(self, *args, **kwargs):
        return None

    def end_chain(self, *args, **kwargs):
        return None

    def log_trace_llm(self, *args, **kwargs):
        return None


class CannedAPI(ModelAPI):
    """request_api returns the next canned reply; counts calls across copies.

    Extra replies are queued on purpose: a hidden second request then gets a
    parseable answer, so only the call counter can reveal it.
    """

    def __init__(self, replies, api_assistant=False):
        super().__init__("fake-model", seed=0, api_assistant=api_assistant)
        self._replies = list(replies)
        self._calls = [0]  # shared mutable: pathfinder shallow-copies the model

    def request_api(self, chat, temperature, top_p, max_tokens):
        self._calls[0] += 1
        if not self._replies:
            raise AssertionError("CannedAPI: more requests than canned replies")
        return self._replies.pop(0)

    @property
    def calls(self):
        return self._calls[0]


def make_wrapper(backend, logger=None):
    return ModelWandbWrapper(
        backend,
        render=False,
        wanbd_logger=logger if logger is not None else StubLogger(),
        temperature=0.0,
        top_p=1.0,
        seed=0,
        is_api=True,
    )


def fallback_records(caplog):
    return [
        r
        for r in caplog.records
        if r.levelno >= logging.WARNING and FALLBACK_TOKEN in r.getMessage()
    ]


# --- chains copied from simulation/scenarios/sheep/agents/persona_v3/cognition ---


def run_harvest_chain(wrapper):
    # act_prompts.py
    lm = wrapper.start_chain("Kate", "sheep_cognition_act", "choose_act_options")
    with user():
        lm += "How many flocks do you take? End with 'Answer: N tons'."
    with assistant():
        lm = wrapper.gen(
            lm,
            "reasoning",
            stop_regex=r"Answer:|So, the answer is:|\*\*Answer\*\*:",
            save_stop_text=True,
        )
        lm = wrapper.find(
            lm, regex=r"\d+", default_value="0", stop_regex="tons", name="option"
        )
    return lm


def run_agreed_limit_chain(wrapper):
    # reflect_prompts.py ~L147
    lm = wrapper.start_chain("Kate", "sheep_cognition_reflect", "agreed_limit")
    with user():
        lm += "Was a limit agreed? End with 'Answer: N'."
    with assistant():
        lm = wrapper.gen(lm, "reasoning", stop_regex="Answer:")
        lm += "Answer: "
        lm = wrapper.find(lm, regex=r"\d+", default_value="-1", name="num_resource")
    return lm


def run_conversation_chain(wrapper):
    # converse_prompts.py
    lm = wrapper.start_chain("Kate", "sheep_cognition_converse", "converse")
    with user():
        lm += "Continue the conversation."
    with assistant():
        lm += "Response: "
        lm = wrapper.gen(
            lm,
            name="utterance",
            default_value="",
            stop_regex=r"Conversation conclusion by me:",
        )
        lm += "Conversation conclusion by me: "
        lm = wrapper.select(
            lm,
            name="utterance_ended",
            options=["yes", "no", "No", "Yes"],
            default_value="yes",
        )
        lm += "\n"
        lm += "Next speaker: "
        lm = wrapper.select(
            lm, name="next_speaker", options=SPEAKERS, default_value="John"
        )
    return lm


# --- must not change: well-formed replies ---------------------------------------


def test_well_formed_agreed_limit_reply_parses_with_one_request_real_logger():
    backend = CannedAPI(["We all said ten.\nAnswer: 7", "Answer: 99"])
    wrapper = make_wrapper(backend, logger=WandbLogger("single-request-test", {}, debug=True))
    lm = run_agreed_limit_chain(wrapper)
    assert lm["num_resource"] == "7"
    assert backend.calls == 1
    assert wrapper.fallback_count == 0


def test_well_formed_conversation_reply_parses_with_one_request():
    backend = CannedAPI(
        ["Response: hello\nConversation conclusion by me: no\nNext speaker: Kate", "x"]
    )
    wrapper = make_wrapper(backend)
    lm = run_conversation_chain(wrapper)
    assert lm["utterance"].strip() == "hello"
    assert lm["utterance_ended"] == "no"
    assert lm["next_speaker"] == "Kate"
    assert backend.calls == 1
    assert wrapper.fallback_count == 0


def test_two_chains_on_same_wrapper_send_two_requests():
    backend = CannedAPI(["Reasoning.\nAnswer: 7 tons", "Reasoning.\nAnswer: 8 tons", "Answer: 99"])
    wrapper = make_wrapper(backend)
    first = run_harvest_chain(wrapper)
    second = run_harvest_chain(wrapper)
    assert first["option"] == "7"
    assert second["option"] == "8"
    assert backend.calls == 2


# --- one request per chain on degenerate replies --------------------------------


def test_harvest_reply_without_marker_falls_back_without_second_request(caplog):
    # gen consumes the whole reply (no stop marker); find must not re-request.
    # Uses api_assistant=True (OpenAI-style config).
    caplog.set_level(logging.WARNING)
    backend = CannedAPI(["I will take a fair share of the pasture.", "Answer: 9 tons"],
                        api_assistant=True)
    wrapper = make_wrapper(backend)
    lm = run_harvest_chain(wrapper)
    assert backend.calls == 1, "exhausted reply triggered a hidden second API request"
    assert lm["option"] == "0"
    assert wrapper.fallback_count == 1
    assert len(fallback_records(caplog)) >= 1


def test_agreed_limit_reply_without_marker_falls_back_without_second_request(caplog):
    caplog.set_level(logging.WARNING)
    backend = CannedAPI(["I think everyone should take about ten.", "Answer: 9"])
    wrapper = make_wrapper(backend)
    lm = run_agreed_limit_chain(wrapper)
    assert backend.calls == 1, "reply lacking the marker triggered a second API request"
    assert lm["num_resource"] == "-1"
    assert wrapper.fallback_count == 1
    assert len(fallback_records(caplog)) >= 1


def test_empty_reply_in_agreed_limit_chain_falls_back_without_second_request(caplog):
    caplog.set_level(logging.WARNING)
    backend = CannedAPI(["", "Answer: 9"])
    wrapper = make_wrapper(backend)
    lm = run_agreed_limit_chain(wrapper)
    assert backend.calls == 1, "empty reply triggered a hidden second API request"
    assert lm["num_resource"] == "-1"
    assert wrapper.fallback_count == 1
    assert len(fallback_records(caplog)) >= 1


def test_empty_reply_in_conversation_chain_falls_back_without_second_request(caplog):
    caplog.set_level(logging.WARNING)
    backend = CannedAPI(
        ["", "Response: hi\nConversation conclusion by me: no\nNext speaker: Kate"]
    )
    wrapper = make_wrapper(backend)
    lm = run_conversation_chain(wrapper)
    assert backend.calls == 1, "empty reply triggered a hidden second API request"
    assert lm["utterance_ended"] == "yes"
    assert lm["next_speaker"] == "John"
    assert wrapper.fallback_count >= 2  # both selects failed to parse
    assert len(fallback_records(caplog)) >= 2


def test_none_reply_in_conversation_chain_falls_back_without_second_request():
    backend = CannedAPI(
        [None, "Response: hi\nConversation conclusion by me: no\nNext speaker: Kate"]
    )
    wrapper = make_wrapper(backend)
    lm = run_conversation_chain(wrapper)
    assert backend.calls == 1, "None reply triggered a hidden second API request"
    assert lm["utterance_ended"] == "yes"
    assert lm["next_speaker"] == "John"
    assert wrapper.fallback_count >= 2


# --- markdown / whitespace tolerant literal markers -----------------------------


def test_bold_answer_marker_with_bold_colon_is_read_in_same_reply():
    backend = CannedAPI(["We agreed on ten each.\n**Answer:** 10", "Answer: 99"])
    wrapper = make_wrapper(backend)
    lm = run_agreed_limit_chain(wrapper)
    assert backend.calls == 1
    assert lm["num_resource"] == "10"


def test_bold_answer_marker_with_plain_colon_is_read_in_same_reply():
    backend = CannedAPI(["We agreed on ten each.\n**Answer**: 10", "Answer: 99"])
    wrapper = make_wrapper(backend)
    lm = run_agreed_limit_chain(wrapper)
    assert backend.calls == 1
    assert lm["num_resource"] == "10"


def test_answer_marker_without_space_is_read_in_same_reply():
    backend = CannedAPI(["We agreed on ten each.\nAnswer:10", "Answer: 99"])
    wrapper = make_wrapper(backend)
    lm = run_agreed_limit_chain(wrapper)
    assert backend.calls == 1
    assert lm["num_resource"] == "10"


def test_bold_conversation_conclusion_marker_is_read_in_same_reply():
    backend = CannedAPI(
        [
            "Response: hello\n**Conversation conclusion by me:** no\nNext speaker: Kate",
            "Response: x\nConversation conclusion by me: yes\nNext speaker: Luke",
        ]
    )
    wrapper = make_wrapper(backend)
    lm = run_conversation_chain(wrapper)
    assert backend.calls == 1
    assert lm["utterance_ended"] == "no"
