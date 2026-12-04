"""Smoke tests: pin the CURRENT behaviour of the answer parser.

These only prove the test setup works (imports, pytest config). Tests for the
code-review bugs are written separately by an independent tester agent.
"""

from simulation.utils.answer_parsing import parse_final_number


def test_last_marker_wins():
    # DeepSeek often writes "Answer:" mid-reply; only the LAST marker counts.
    text = "Answer: 1. The mayor said...\nSome reasoning.\nAnswer: 7"
    assert parse_final_number(text) == ("7", 2)


def test_no_marker_returns_none():
    assert parse_final_number("I would take seven flocks.") == (None, 0)


def test_empty_reply_returns_none():
    # Truncated replies come back as "" - must not crash.
    assert parse_final_number("") == (None, 0)
