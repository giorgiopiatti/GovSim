"""Split a reflection reply into insights (decision D10).

GovSim cut the reply with stop regexes ("(" and "2."), assuming a numbered list forced by an
assistant prefill "1.". Models without prefill (DeepSeek) answer with bullets, so only the first
insight was kept. Here the whole reply is parsed: one insight per list item, evidence removed.
"""

import regex

# label some models put before each insight: "Insight:", "insight 2:", "**Insight:**",
# "Insight (because of 1,2):" (evidence in the label goes with it)
_LABEL = r"[*_]*insight\s*\d*\s*(?:\([^()]*\))?\s*[*_]*\s*:\s*[*_]*"
# start of a list item at the start of a line: "- ", "* ", "• ", "1. ", "2) ", "**3.** ", or a
# bare label "Insight: " (paragraphs labelled instead of bulleted)
_LINE_MARKER = regex.compile(
    rf"^\s*(?:(?:[*_]*(\d{{1,2}})[.)][*_]*|[-*•])\s+|(?={_LABEL}))", regex.IGNORECASE
)
# a nested sub-item that only gives the evidence ("  - Evidence: statements 1 and 2")
_EVIDENCE_SUBITEM = regex.compile(
    r"^(?:evidence|because\s+of|based\s+on|supporting\s+statements?)\b", regex.IGNORECASE
)
_LEADING_LABEL = regex.compile(rf"^{_LABEL}\s*", regex.IGNORECASE)
# trailing evidence: "(because of 1,3)" / "(because of statements 1 and 2)." / "(1, 2, 5)" /
# "because of 1, 2." (only numbers after it, so prose like "because of trust" stays)
_EVIDENCE = regex.compile(
    r"\s*(?:\(\s*because\s+of\b[^()]*\)|\(\s*\d[\d\s,&]*(?:and\s+\d+)?\)"
    r"|\bbecause\s+of\s+\d[\d\s,&]*(?:and\s+\d+)?)\s*[.;]?\s*$",
    regex.IGNORECASE,
)


def _clean(item: str) -> str:
    text = " ".join(item.split())  # join wrapped lines, normalise spaces
    text = _LEADING_LABEL.sub("", text)
    return _EVIDENCE.sub("", text).strip()


def _split_numbered(text: str, next_number: int) -> list[str]:
    """Split "A (because of 1) 2. B (because of 2) 3. C" on the NEXT expected numbers only, and
    only right after the end of the previous item (")", ".", ";"), so a number inside a sentence
    ("cut his flock to 3. Trust") does not start a new item."""
    parts = []
    while True:
        m = regex.search(rf"(?<=[).;][*_]*\s+)[*_]*{next_number}[.)][*_]*\s+", text)
        if not m:
            break
        parts.append(text[: m.start()])
        text = text[m.end() :]
        next_number += 1
    parts.append(text)
    return parts


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def split_insights(reply: str) -> list[str]:
    """Insights from one reflection reply: one per list item, in order, without the list marker
    and the trailing "(because of ...)" evidence; never empty strings.

    - Items start at line markers ("- ", "* ", "• ", "N. ", "N) ", "**N.**", or a bare
      "Insight:" label, which is removed), at the indentation of the first item.
    - A line indented deeper than the first item continues the current item, also after a blank
      line; a deeper marker is a sub-item: its text joins the item, an evidence-only sub-item
      ("Evidence: statements 1 and 2") is dropped.
    - An unindented line without a marker continues the item (wrapped text), unless it follows a
      blank line or an item already closed by its evidence: then it is an epilogue and the list
      ends.
    - A numbered item may hold the following numbers on the same line ("1. A (because of 1) 2. B").
    - Text before the first item is kept as an insight only if the list starts at "2." (the reply
      continued an assistant prefill "1.") or it carries evidence; otherwise it is a preamble
      ("Here are the insights:") and is dropped. A reply with no list at all is one insight
      (or a one-line numbered list continuing the prefill).
    """
    lead: list[str] = []
    items: list[tuple[int | None, list[str]]] = []  # (marker number or None, lines)
    base_indent = None
    after_blank = False
    for line in (reply or "").splitlines():
        if not line.strip():
            after_blank = True
            continue
        m = _LINE_MARKER.match(line)
        if items and _indent(line) > base_indent:
            # deeper than the items: continuation or nested sub-item of the current item
            text = line[m.end() :] if m else line
            if not (m and _EVIDENCE_SUBITEM.match(text.strip())):
                items[-1][1].append(text)
        elif m:
            if base_indent is None:
                base_indent = _indent(line)
            number = int(m.group(1)) if m.group(1) else None
            items.append((number, [line[m.end() :]]))
        elif not items:
            lead.append(line)
        elif after_blank or _EVIDENCE.search(items[-1][1][-1]):
            break  # epilogue after the list
        else:
            items[-1][1].append(line)  # wrapped continuation of the current item
        after_blank = False
    candidates: list[str] = []
    lead_text = " ".join(lead)
    if lead_text:
        first_number = items[0][0] if items else None
        if not items:
            candidates.extend(_split_numbered(lead_text, 2))
        elif first_number == 2 or _EVIDENCE.search(" ".join(lead_text.split())):
            candidates.append(lead_text)
    for number, lines in items:
        text = " ".join(lines)
        candidates.extend(_split_numbered(text, number + 1) if number is not None else [text])
    return [c for c in (_clean(x) for x in candidates) if c]
