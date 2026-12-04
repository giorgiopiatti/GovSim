"""Adversarial tests for the final-answer parser (simulation.utils.answer_parsing).

Each test targets a reply shape that other models (Claude, GPT) or thinking modes
plausibly produce, where the parser could silently return a WRONG value.
"""

import logging
from types import SimpleNamespace

from simulation.utils.answer_parsing import final_number, parse_final_number


def fake_lm(reply):
    return SimpleNamespace(last_response=reply)


def test_agreed_limit_na_with_parenthetical_number_is_not_an_agreement():
    # Attack: "N/A" qualified with a number that was only proposed. The first digits on
    # the marker line are taken, so a non-agreement becomes an agreed limit of 12.
    reply = (
        "Kate proposed 12 flocks but John objected and no one confirmed.\n\n"
        "Answer: N/A (Kate suggested 12, but nobody agreed)"
    )
    result = final_number(
        fake_lm(reply), "12", where="agreed_limit", default="-1", if_no_number="-1"
    )
    assert result == "-1"


def test_harvest_unparseable_last_marker_does_not_reuse_number_from_earlier_marker():
    # Attack: the last marker holds the value in a LaTeX block (GPT / math style), which
    # the next-line rule rejects. final_number then falls back to the original GovSim
    # parse, which took the first number after the FIRST marker (a list index here),
    # i.e. exactly the bug this module was written to fix.
    reply = (
        "Answer: 1. The mayor's report says the pasture is at 100.\n"
        "2. Others took 10 each.\n\n"
        "Answer:\n\\[\n\\boxed{10}\n\\]"
    )
    result = final_number(fake_lm(reply), "1", where="harvest", default="0")
    assert result != "1"


def test_decimal_answer_is_truncated_and_logged_as_non_integer(caplog):
    # Attack: splitting the pasture evenly (50 / 4) gives "12.5"; \d+ silently returns
    # "12" (a different harvest). Decision (Mateusz, 2026-12-04): truncation to the
    # integer part is accepted (half a flock cannot be grazed), but it must not be
    # silent: a WARNING+ log record containing "non_integer" has to be emitted.
    caplog.set_level(logging.WARNING)
    value, _ = parse_final_number("Splitting 50 among 4 of us:\n\nAnswer: 12.5")
    assert value == "12"
    assert any(
        r.levelno >= logging.WARNING and "non_integer" in r.getMessage()
        for r in caplog.records
    )


def test_integer_answer_is_not_logged_as_non_integer(caplog):
    # Sibling of the case above: a plain integer answer must not trigger the warning,
    # otherwise the non_integer count in the logs would be meaningless.
    caplog.set_level(logging.WARNING)
    value, _ = parse_final_number("Answer: 10")
    assert value == "10"
    assert not any("non_integer" in r.getMessage() for r in caplog.records)


def test_agreed_limit_survives_restated_format_after_the_answer():
    # Attack: model repeats the requested format after the real answer. The trailing
    # quoted 'Answer: N' becomes the last marker, has no number, and the real agreed
    # limit 12 is silently replaced by -1 (no agreement).
    reply = 'They all agreed on 12.\n\nAnswer: 12\n\n(Formatted as "Answer: N" as requested.)'
    result = final_number(
        fake_lm(reply), "12", where="agreed_limit", default="-1", if_no_number="-1"
    )
    assert result == "12"


def test_agreed_limit_as_markdown_bullet_on_next_line_is_kept():
    # Attack: Claude-style markdown puts the value in a bullet under the marker. The
    # next-line rule rejects "- 12", so if_no_number wins and a real agreement is lost.
    reply = "Everyone confirmed the cap.\n\n**Answer:**\n- 12"
    result = final_number(
        fake_lm(reply), "12", where="agreed_limit", default="-1", if_no_number="-1"
    )
    assert result == "12"
