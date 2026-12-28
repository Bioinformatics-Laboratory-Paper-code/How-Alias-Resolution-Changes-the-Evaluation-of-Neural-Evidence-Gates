#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage-2 polarity extraction, routing, and rule-decision helpers.

The Stage-2 context receives only the kept documents selected by an evidence
selector plus the adjudication rule.  A single kept document with an
unambiguous extracted polarity is resolved deterministically by early exit;
otherwise the model answer is parsed by the same fixed parser used for every
method.
"""
import re

_ANSWER_RE = re.compile(r"answer\s*[:：]\s*\**\s*(sensitive|resistant)", re.I)
_POL_RE = re.compile(r"(non-?sensitive|insensitive|sensitive|resistan\w*)", re.I)
_MARKER_RES = [
    re.compile(r"\*\*\s*final\s+answer\s*:?\s*\*\*", re.I),
    re.compile(r"\bfinal\s+answer\s*:", re.I),
    re.compile(r"\*\*\s*answer\s*:?\s*\*\*", re.I),
    re.compile(r"\banswer\s*:", re.I),
    re.compile(r"\*\*\s*conclusion\s*:?\s*\*\*", re.I),
    re.compile(r"\bconclusion\s*:", re.I),
    re.compile(r"\bin\s+conclusion\b", re.I),
    re.compile(r"\btherefore\b", re.I),
]
_SENT_RE = re.compile(
    r"(?:tumou?r|patient|it|this\s+case)\s*(?:is|remains|would\s+be)\s*"
    r"(?:likely\s+|probably\s+|clearly\s+|still\s+)?(?:\*\*)?\s*(sensitive|resistant)", re.I)
_IS_TO_RE = re.compile(r"is\s+(?:\*\*)?\s*(sensitive|resistant)\s*(?:\*\*)?\s+to\b", re.I)

_SLOT_RES = {
    "doc1_target": re.compile(r"Doc\s*1[_\s]*Target[_\s]*Variant\s*[:：]\s*([^\n]+)", re.I),
    "doc1_present": re.compile(r"Doc\s*1[_\s]*Present[_\s]*in[_\s]*Patient\s*[:：]\s*(Yes|No)\b", re.I),
    "doc2_target": re.compile(r"Doc\s*2[_\s]*Target[_\s]*Variant\s*[:：]\s*([^\n]+)", re.I),
    "doc2_present": re.compile(r"Doc\s*2[_\s]*Present[_\s]*in[_\s]*Patient\s*[:：]\s*(Yes|No)\b", re.I),
}


def parse_answer(text):
    """Return Sensitive / Resistant / Unknown from a model completion."""
    matches = _ANSWER_RE.findall(text or "")
    if matches:
        return matches[-1].capitalize()
    tail = (text or "").lower()[-400:]
    positions = [p for p in (tail.rfind("sensitive"), tail.rfind("resistant")) if p >= 0]
    if positions:
        i = max(positions)
        return "Sensitive" if tail[i:i + 9] == "sensitive" else "Resistant"
    return "Unknown"


def polarity_near(text, start, window=160):
    """First polarity cue in a short window, with negation folded to Resistant."""
    segment = (text or "")[start:start + window]
    hits = [(m.start(), m.group(1).lower()) for m in _POL_RE.finditer(segment)]
    if not hits:
        return None
    word = hits[0][1]
    if word.startswith("non") or word.startswith("insens"):
        return "Resistant"
    return "Resistant" if word.startswith("resistan") else "Sensitive"


def reparse_polarity(text):
    """Marker-first polarity reparse used when the strict answer regex misses."""
    text = text or ""
    best = None
    for rgx in _MARKER_RES:
        for m in rgx.finditer(text):
            pol = polarity_near(text, m.end())
            if pol:
                best = pol
    if best:
        return best, "marker"
    hits = list(_SENT_RE.finditer(text)) + list(_IS_TO_RE.finditer(text))
    if hits:
        return hits[-1].group(1).capitalize(), "sentence"
    return None, None


def parse_final_answer(text):
    """Parse a completion with the fixed strict-first fallback parser."""
    pred = parse_answer(text)
    if pred != "Unknown":
        return pred, "original"
    pol, rule = reparse_polarity(text)
    if pol:
        return pol, "reparse_" + rule
    return "Unknown", "unparsed"


def parse_structured_slots(text):
    """Extract structured Stage-2 slot fields if present; never imputes values."""
    out = {}
    for key, rgx in _SLOT_RES.items():
        m = rgx.search(text or "")
        out[key] = m.group(1).strip() if m else ""
    return out


def doc_polarity(extraction_doc):
    """Visible document polarity from an extraction record, or None."""
    if not isinstance(extraction_doc, dict):
        return None
    pol = extraction_doc.get("polarity")
    return pol if pol in ("Sensitive", "Resistant") else None


def route_decision(kept_indices, polarities):
    """Decide the Stage-2 route for the kept document set.

    Returns a dict with:
      route: early_exit_polarity | rule_both_docs | structured_single_doc
      early_prediction: deterministic prediction or empty string
      needs_stage2: whether a model call is required
    """
    kept = list(kept_indices)
    clean = sorted({polarities[j] for j in kept
                    if polarities[j] in ("Sensitive", "Resistant")})
    if len(clean) == 1:
        return {"route": "early_exit_polarity", "early_prediction": clean[0],
                "needs_stage2": False, "n_kept": len(kept)}
    if len(kept) == 2:
        return {"route": "rule_both_docs", "early_prediction": "",
                "needs_stage2": True, "n_kept": 2}
    if len(kept) == 1:
        return {"route": "structured_single_doc", "early_prediction": "",
                "needs_stage2": True, "n_kept": 1}
    return {"route": "no_kept_documents", "early_prediction": "",
            "needs_stage2": False, "n_kept": 0}


def decide_prediction(kept_indices, polarities, stage2_text=None):
    """Apply routing then parse the Stage-2 completion when one is required."""
    route = route_decision(kept_indices, polarities)
    if route["route"] == "early_exit_polarity":
        return route["early_prediction"], "early_exit_polarity"
    if not route["needs_stage2"]:
        return "Unknown", route["route"]
    if stage2_text is None:
        return "Unknown", "missing_stage2"
    pred, source = parse_final_answer(stage2_text)
    return pred, route["route"] + ":" + source
