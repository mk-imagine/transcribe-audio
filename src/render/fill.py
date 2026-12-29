"""Gap fill: speech the rendered stream lost, recovered from the record's other stream (D26).

CrisperWhisper's two streams fail in different places. The intended stream
drops quiet far-field speech: across 38 records it lost 990 words in gaps of
10 s or more, nearly all of them student questions in PSY498 (§6, measured
2026-12-04). The verbatim stream keeps that speech but occasionally repeats a
short sentence in a loop and skips ahead, losing instructor speech the intended
stream has. Neither stream alone is complete, so the lecture
view keeps the intended stream as its base and fills only the stretches where
it is silent while the verbatim stream has words.

What goes into a gap is the verbatim stream with its disfluencies removed: the
tokens stage 1 already flagged (filled pauses, vocalizations, partial words,
unknown markers, silences) and the abandoned material of repetitions and
repairs, by the same rules as ``annotate.py --disfluencies``
(``pipeline/disfluency.py``). Removing words never invents punctuation. The
verbatim stream often writes a filler where the intended stream writes a period
("magazines [UM] But"), so a filled passage can lose a sentence-final period. A
rule that adds one before a capitalized word would also put a period before
names and acronyms ("like [UH] Cattell", "about [UM] CFA"), so there is no such rule.

The record is not touched (D3). Filled words carry the render-time flag
``filled`` so the formats can show them, and the spans go into the stamp. A
filled word's index is ``-(1 + its index in the other stream)``: unique among
the rendered words, which anchors need, and still traceable to the record.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline import disfluency, flags as flagsmod

#: Token-level flags stage 1 assigns that mark a token as not part of the
#: fluent text (plan §5).
DROP_FLAGS = frozenset({"filled_pause", "vocalization", "partial_word", "silence", "unknown_marker"})
#: The context-derived flags, for the abandoned half of a repetition or repair.
ABANDONED_FLAGS = frozenset({"repetition", "repair"})


@dataclass(frozen=True)
class Span:
    gap_start: float        # end of the last rendered-stream word before the gap
    gap_end: float          # start of the next one (the recording's end for a trailing gap)
    n_words: int


def _token_flags(w: Dict[str, Any]) -> Tuple[str, ...]:
    """The stored flags plus the current tagger's verdict on the token's text.

    Token flags are a pure function of the text (``pipeline/flags.py``), so they
    are recomputed here, as D3 asks of anything recomputable: a tagger fix then
    reaches records written before it. The one that prompted this: "[laughter]."
    went unflagged in records before 2026-12-04.
    """
    stored = tuple(w.get("flags") or ())
    return stored + tuple(f for f in flagsmod.tag(w["text"]) if f not in stored)


def fluent(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The words of a stream minus its disfluencies, in order."""
    tagged = [(w, _token_flags(w)) for w in words]
    spoken = [(w, fl) for w, fl in tagged if "silence" not in fl]
    res = disfluency.tag([(w["text"], fl) for w, fl in spoken])
    return [w for pos, (w, fl) in enumerate(spoken)
            if not (set(fl) & (DROP_FLAGS | ABANDONED_FLAGS)) and pos not in res.flags]


def _timed(w: Dict[str, Any]) -> bool:
    return w.get("start") is not None and w.get("end") is not None


def fill_gaps(base: List[Dict[str, Any]], other: List[Dict[str, Any]], *,
              min_gap: float, min_words: int) -> Tuple[List[Dict[str, Any]], List[Span]]:
    """``base`` with the other stream's fluent words spliced into its silent gaps.

    A gap is the time between consecutive timed base words (and before the
    first and after the last) lasting at least ``min_gap`` seconds. It is
    filled when the other stream's fluent words lying wholly inside it number
    at least ``min_words``. Base words keep their order and are never removed.
    """
    candidates = [w for w in fluent(other) if _timed(w)]
    if not candidates:
        return list(base), []

    out: List[Dict[str, Any]] = []
    spans: List[Span] = []
    ci = 0                                   # cursor into candidates, which are in time order

    def take(a: float, b: float) -> None:
        nonlocal ci
        while ci < len(candidates) and candidates[ci]["start"] < a:
            ci += 1
        inside = []
        k = ci
        while k < len(candidates) and candidates[k]["start"] < b:
            if candidates[k]["end"] <= b:
                inside.append(candidates[k])
            k += 1
        if b - a >= min_gap and len(inside) >= min_words:
            out.extend(_filled(w) for w in inside)
            spans.append(Span(a, b, len(inside)))

    last_end = 0.0
    for w in base:
        if _timed(w) and "silence" not in (w.get("flags") or ()):
            take(last_end, w["start"])
            last_end = max(last_end, w["end"])
        out.append(w)
    take(last_end, max(c["end"] for c in candidates) + 1.0)
    return out, spans


def _filled(w: Dict[str, Any]) -> Dict[str, Any]:
    return dict(w, i=-(1 + w["i"]), flags=list(w.get("flags") or ()) + ["filled"])


def stream_words(doc: Dict[str, Any], mode: str) -> Optional[List[Dict[str, Any]]]:
    """The record's words for ``mode``, from the primary or the secondary stream, or None."""
    primary_mode = (doc.get("asr", {}).get("params") or {}).get("mode") or "verbatim"
    if primary_mode == mode:
        return doc.get("words")
    sec = doc.get("secondary_stream") or {}
    if sec.get("mode") == mode and sec.get("words"):
        return sec["words"]
    return None


def summary(spans: Sequence[Span], source: str, min_gap: float, min_words: int) -> Dict[str, Any]:
    """What the stamp records about a fill."""
    return {
        "from": source,
        "min_gap_s": min_gap,
        "min_words": min_words,
        "spans": len(spans),
        "words": sum(s.n_words for s in spans),
        "at": [round(s.gap_start, 1) for s in spans],
    }
