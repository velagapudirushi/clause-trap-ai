"""Split sentences while preserving exact offsets and short clauses."""
import re
from clause_trap.schemas import ClauseSegment

_SPLIT = re.compile(
    r"(?:\r?\n){2,}|(?<=[.!?;])\s+(?=[A-Z0-9\"'(])|\r?\n(?=[ \t]*(?:[-•]|\d+[.)])\s)"
)
_NUMBERED_MARKER = re.compile(r"\s*\d+\.")


def segment_contract_into_clauses(raw_text, min_chars=1):
    segments = []
    def add(start, end):
        raw = raw_text[start:end]
        text = raw.strip()
        if len(text) < min_chars or not text:
            return
        start += len(raw) - len(raw.lstrip())
        segments.append(ClauseSegment(clause_index=len(segments), text=text,
                                      start_char=start, end_char=start + len(text)))
    cursor = 0
    for match in _SPLIT.finditer(raw_text):
        if _NUMBERED_MARKER.fullmatch(raw_text[cursor:match.start()]):
            continue
        add(cursor, match.start())
        cursor = match.end()
    add(cursor, len(raw_text))
    return segments
