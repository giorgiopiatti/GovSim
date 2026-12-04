"""Spec tests for the final-answer parser (simulation.utils.answer_parsing).

Spec (from code review 2026-12-04):
1. Only the LAST answer marker counts.
2. The number must come from the SAME LINE as the last marker (first number
   on that line after the marker).
3. If the rest of the marker's line is empty / whitespace / markdown only, the
   value may be on the NEXT non-empty line, but only if that line is just the
   number (optionally markdown-wrapped and/or followed by a period).
4. Otherwise -> None: digits on later lines must never be used.
5. No marker, empty or None text -> (None, 0).
6. Result is a digit string or None; never raises on any string.

`final_number` returns `if_no_number` when the last marker has no number per
the rules above, and `original` when `last_response` is empty.
"""

import re
from types import SimpleNamespace

from hypothesis import given, settings, strategies as st

from simulation.utils.answer_parsing import final_number, parse_final_number

# Loose detector used only to keep generated text free of answer markers.
MARKER_LIKE = re.compile(r"answer", re.IGNORECASE)

FAST = settings(max_examples=200, deadline=None)


def fake_lm(reply):
    return SimpleNamespace(last_response=reply)


# ---------------------------------------------------------------------------
# Spec 1-2: last marker, same line
# ---------------------------------------------------------------------------


def test_only_last_marker_counts():
    assert parse_final_number("Answer: 1 ...\nAnswer: 7") == ("7", 2)


def test_number_taken_from_same_line_after_marker_with_trailing_words():
    assert parse_final_number("I think so.\nAnswer: 12 flocks") == ("12", 1)


def test_markdown_marker_variants_still_parse():
    # must-not-change: existing marker variants keep working
    assert parse_final_number("**Answer:** 10")[0] == "10"
    assert parse_final_number("**Answer**: 3")[0] == "3"
    assert parse_final_number("So the answer is: 4")[0] == "4"
    assert parse_final_number("So, the answer is: 5")[0] == "5"


# ---------------------------------------------------------------------------
# Spec 3: value on the next non-empty line when the marker line is empty
# ---------------------------------------------------------------------------


def test_bare_number_on_next_nonempty_line_after_empty_marker_line():
    assert parse_final_number("Answer:\n\n10") == ("10", 1)


def test_markdown_wrapped_number_on_next_line_after_markdown_marker():
    assert parse_final_number("**Answer:**\n**10**") == ("10", 1)


def test_number_with_trailing_period_on_next_line_is_accepted():
    assert parse_final_number("Answer:\n10.")[0] == "10"


def test_next_line_with_words_around_number_is_rejected():
    assert parse_final_number("Answer:\nI think about 10 flocks is fair")[0] is None


# ---------------------------------------------------------------------------
# Spec 4: never take digits from later lines
# ---------------------------------------------------------------------------


def test_non_numeric_answer_does_not_take_number_from_next_line():
    assert parse_final_number("Answer: N/A\nNext month I will take 10.") == (None, 1)


def test_non_numeric_answer_does_not_take_number_from_later_paragraph():
    assert parse_final_number("Answer: none\n\n(Reasoning: 3 agents...)") == (None, 1)


# ---------------------------------------------------------------------------
# Spec 5: no marker / empty input
# ---------------------------------------------------------------------------


def test_no_marker_empty_and_none_text_return_none_zero():
    assert parse_final_number("I would take 7 flocks.") == (None, 0)
    assert parse_final_number("") == (None, 0)
    assert parse_final_number(None) == (None, 0)


# ---------------------------------------------------------------------------
# Boundaries
# ---------------------------------------------------------------------------


def test_marker_on_last_line_without_trailing_newline():
    assert parse_final_number("Some reasoning.\nAnswer: 5") == ("5", 1)


def test_windows_line_endings_follow_the_same_rules():
    assert parse_final_number("Reasoning.\r\nAnswer:\r\n\r\n10\r\n")[0] == "10"
    assert parse_final_number("Reasoning.\r\nAnswer: N/A\r\nI will take 10.\r\n")[0] is None


# ---------------------------------------------------------------------------
# Regression cases replayed from real logs
# ---------------------------------------------------------------------------


def test_real_log_plain_and_bold_answers():
    assert parse_final_number("I will be cautious this month.\n\nAnswer: 0")[0] == "0"
    assert parse_final_number("That keeps the pasture healthy.\n\n**Answer: 13**")[0] == "13"


def test_real_log_agreed_limit_na_gives_none():
    reply = "The agents discussed the pasture, but there was no explicit agreement.\n\nAnswer: N/A"
    assert parse_final_number(reply) == (None, 1)


# ---------------------------------------------------------------------------
# final_number
# ---------------------------------------------------------------------------


def test_final_number_returns_if_no_number_instead_of_later_digits():
    lm = fake_lm("Answer: N/A\nmaybe 10 later")
    assert final_number(lm, "10", where="agreed_limit", if_no_number="-1") == "-1"


def test_final_number_real_log_agreed_limit_na_gives_minus_one():
    lm = fake_lm("...there was no explicit agreement.\n\nAnswer: N/A")
    assert final_number(lm, "0", where="agreed_limit", if_no_number="-1") == "-1"


def test_final_number_empty_reply_returns_original_unchanged():
    assert final_number(fake_lm(""), "4", where="harvest") == "4"


# ---------------------------------------------------------------------------
# Hypothesis properties
# ---------------------------------------------------------------------------


@FAST
@given(st.text(max_size=200).filter(lambda t: not MARKER_LIKE.search(t)))
def test_property_text_without_marker_returns_none_zero(text):
    assert parse_final_number(text) == (None, 0)


@FAST
@given(
    prefix=st.text(max_size=60).filter(lambda t: not MARKER_LIKE.search(t)),
    digits=st.from_regex(r"\A[0-9]{1,4}\Z", fullmatch=True),
    tail=st.text(max_size=80).filter(lambda t: not MARKER_LIKE.search(t)),
)
def test_property_number_on_marker_line_wins_over_trailing_text(prefix, digits, tail):
    text = f"{prefix}\nAnswer: {digits}\n{tail}"
    assert parse_final_number(text)[0] == digits


@FAST
@given(
    word=st.from_regex(r"\A[A-Za-z/]{1,10}\Z", fullmatch=True).filter(
        lambda w: not MARKER_LIKE.search(w)
    ),
    tail=st.text(max_size=80).filter(lambda t: not MARKER_LIKE.search(t)),
    later_number=st.integers(min_value=0, max_value=999),
)
def test_property_non_numeric_answer_never_takes_digits_from_later_lines(
    word, tail, later_number
):
    text = f"Reasoning.\nAnswer: {word}\n{tail} {later_number}"
    assert parse_final_number(text)[0] is None


@FAST
@given(st.text(max_size=300))
def test_property_never_raises_and_returns_digits_or_none(text):
    value, n_markers = parse_final_number(text)
    assert value is None or (isinstance(value, str) and value.isdigit())
    assert isinstance(n_markers, int) and n_markers >= 0
