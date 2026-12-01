"""Rule-based baseline: dictionary lookup + NegEx-style negation + regexes.

This mirrors a typical pre-LLM clinical NLP pipeline. It handles negation but,
like most dictionary systems, does not model *who* a mention is about (family
history) or *when* (discontinued medications).
"""
from __future__ import annotations

import re

from .synth import LOINC, RXNORM, SNOMED
from .vocab import CONDITIONS, FREQUENCIES, MEDICATIONS, OBSERVATIONS, canonical_frequency

NEG_TRIGGERS = ["no history of", "denies", "negative for", "no "]

_FREQ_ALTS = sorted({v for vs in FREQUENCIES.values() for v in vs} | set(FREQUENCIES), key=len, reverse=True)
_FREQ_RE = re.compile(r"\b(" + "|".join(re.escape(f) for f in _FREQ_ALTS) + r")\b", re.I)
_DOSE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|mcg|units)\b", re.I)

_OBS_PATTERNS = [
    ("systolic_bp", re.compile(r"\bBP\s*(\d{2,3})/\d{2,3}")),
    ("diastolic_bp", re.compile(r"\bBP\s*\d{2,3}/(\d{2,3})")),
    ("heart_rate", re.compile(r"\bHR\s*(\d{2,3})")),
    ("temperature", re.compile(r"\bTemp\s*(\d{2}(?:\.\d)?)")),
    ("spo2", re.compile(r"\bSpO2\s*(\d{2,3})")),
    ("hba1c", re.compile(r"\bHbA1c\s*(\d+(?:\.\d+)?)")),
    ("creatinine", re.compile(r"\bCreatinine\s*(\d+(?:\.\d+)?)", re.I)),
    ("ldl", re.compile(r"\bLDL\s*(\d+(?:\.\d+)?)")),
    ("tsh", re.compile(r"\bTSH\s*(\d+(?:\.\d+)?)")),
]


def _sentence_prefix(text: str, start: int) -> str:
    """Text from the start of the current sentence/line up to `start`."""
    cut = max(text.rfind(".", 0, start), text.rfind("\n", 0, start))
    return text[cut + 1:start].lower()


def _is_negated(text: str, start: int) -> bool:
    prefix = _sentence_prefix(text, start)
    return any(t in prefix for t in NEG_TRIGGERS)


def extract(text: str) -> list[dict]:
    preds: dict[tuple, dict] = {}

    # Conditions
    for key, c in CONDITIONS.items():
        for surface in c["surface"]:
            for m in re.finditer(r"\b" + re.escape(surface) + r"\b", text, re.I):
                if _is_negated(text, m.start()):
                    continue
                preds.setdefault(("condition", c["snomed"]), {
                    "type": "condition", "key": key, "system": SNOMED, "code": c["snomed"],
                    "display": c["display"], "evidence": m.group(0), "span": [m.start(), m.end()]})

    # Medications
    for key, med in MEDICATIONS.items():
        names = {med["display"], med.get("surface", med["display"])}
        for name in names:
            for m in re.finditer(r"\b" + re.escape(name) + r"\b", text, re.I):
                line_end = text.find("\n", m.end())
                line_end = len(text) if line_end == -1 else line_end
                tail = text[m.end():line_end]
                dose_m, freq_m = _DOSE_RE.search(tail), _FREQ_RE.search(tail)
                end = m.end() + max(dose_m.end() if dose_m else 0, freq_m.end() if freq_m else 0)
                cand = {"type": "medication", "key": key, "system": RXNORM, "code": med["rxnorm"],
                        "display": med["display"], "evidence": text[m.start():end], "span": [m.start(), end],
                        "dose": f"{dose_m.group(1)} {dose_m.group(2).lower()}" if dose_m else None,
                        "frequency": canonical_frequency(freq_m.group(1)) if freq_m else None}
                prev = preds.get(("medication", med["rxnorm"]))
                if prev is None or (prev["dose"] is None and cand["dose"]):
                    preds[("medication", med["rxnorm"])] = cand

    # Observations
    for key, pat in _OBS_PATTERNS:
        m = pat.search(text)
        if m:
            o = OBSERVATIONS[key]
            preds[("observation", o["loinc"])] = {
                "type": "observation", "key": key, "system": LOINC, "code": o["loinc"],
                "display": o["display"], "value": float(m.group(1)), "unit": o["unit"],
                "evidence": m.group(1), "span": [m.start(1), m.end(1)]}

    return list(preds.values())
