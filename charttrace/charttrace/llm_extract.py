"""LLM extractor with deterministic grounding.

The model is asked for a *closed-vocabulary* JSON list: each item names a concept
key from our vocabulary plus a verbatim evidence quote. We never trust the model's
offsets -- we locate the quote in the note ourselves. If the quote is not in the
note, the item is flagged `grounded: False` (a likely hallucination) and dropped
from the FHIR output.

Providers (set CHARTTRACE_PROVIDER):
  gemini  -> pip install google-genai ; export GEMINI_API_KEY=...
  openai  -> pip install openai       ; export OPENAI_API_KEY=...
Raw responses are cached in data/llm_cache/ so reruns are free and reproducible.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .synth import LOINC, RXNORM, SNOMED
from .vocab import CONDITIONS, MEDICATIONS, OBSERVATIONS, canonical_frequency

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "llm_cache"


def build_prompt(note: str) -> str:
    conds = "\n".join(f"  {k}: {v['display']}" for k, v in CONDITIONS.items())
    meds = "\n".join(f"  {k}: {v['display']}" for k, v in MEDICATIONS.items())
    obs = "\n".join(f"  {k}: {v['display']} ({v['unit']})" for k, v in OBSERVATIONS.items())
    return f"""You are a clinical information extraction system. Extract facts about THIS patient from the note.

Rules:
- Only include conditions the patient currently HAS. Exclude negated mentions ("no history of X"),
  family history ("mother had X") and anything ruled out.
- Only include medications the patient is CURRENTLY taking. Exclude discontinued/previous medications.
- Include each concept once. Use ONLY the keys listed below; skip anything not in the list.
- "evidence" must be copied VERBATIM from the note (the shortest exact phrase that supports the fact).
- For medications give "dose" exactly as written (e.g. "10 mg") and "frequency" as one of:
  "once daily", "twice daily", "at bedtime", "as needed".
- For observations give "value" as a number.

Condition keys:
{conds}
Medication keys:
{meds}
Observation keys:
{obs}

Return ONLY JSON of the form:
{{"facts": [{{"type": "condition|medication|observation", "key": "...", "evidence": "...",
             "dose": null, "frequency": null, "value": null}}]}}

NOTE:
\"\"\"
{note}
\"\"\""""


def _call_llm(prompt: str, provider: str, model: str | None) -> str:
    if provider == "gemini":
        from google import genai
        client = genai.Client()
        resp = client.models.generate_content(
            model=model or "gemini-2.5-flash", contents=prompt,
            config={"response_mime_type": "application/json", "temperature": 0})
        return resp.text
    if provider == "openai":
        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model=model or "gpt-4o-mini", temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}])
        return resp.choices[0].message.content
    raise ValueError(f"Unknown provider: {provider}")


def locate(note: str, quote: str) -> list[int] | None:
    """Find the evidence quote in the note: exact, then case-insensitive, then whitespace-tolerant."""
    if not quote:
        return None
    i = note.find(quote)
    if i == -1:
        i = note.lower().find(quote.lower())
    if i != -1:
        return [i, i + len(quote)]
    pattern = r"\s+".join(re.escape(tok) for tok in quote.split())
    m = re.search(pattern, note, re.I)
    return [m.start(), m.end()] if m else None


def parse_response(raw: str, note: str) -> list[dict]:
    """Turn the model's JSON into normalised, grounded facts."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0)) if m else {"facts": []}
    items = data.get("facts", data if isinstance(data, list) else [])

    out, seen = [], set()
    for it in items:
        t, key = it.get("type"), it.get("key")
        if t == "condition" and key in CONDITIONS:
            c = CONDITIONS[key]
            fact = {"type": t, "key": key, "system": SNOMED, "code": c["snomed"], "display": c["display"]}
        elif t == "medication" and key in MEDICATIONS:
            m = MEDICATIONS[key]
            fact = {"type": t, "key": key, "system": RXNORM, "code": m["rxnorm"], "display": m["display"],
                    "dose": (it.get("dose") or None), "frequency": canonical_frequency(it.get("frequency") or "")}
        elif t == "observation" and key in OBSERVATIONS:
            o = OBSERVATIONS[key]
            try:
                value = float(it.get("value"))
            except (TypeError, ValueError):
                value = None
            fact = {"type": t, "key": key, "system": LOINC, "code": o["loinc"], "display": o["display"],
                    "value": value, "unit": o["unit"]}
        else:
            continue  # out-of-vocabulary key: ignored
        if (t, fact["code"]) in seen:
            continue
        seen.add((t, fact["code"]))
        evidence = it.get("evidence") or ""
        span = locate(note, evidence)
        fact.update({"evidence": note[span[0]:span[1]] if span else evidence, "span": span,
                     "grounded": span is not None})
        out.append(fact)
    return out


def extract(note: str, note_id: str, provider: str | None = None, model: str | None = None,
            use_cache: bool = True) -> list[dict]:
    provider = provider or os.environ.get("CHARTTRACE_PROVIDER", "gemini")
    cache = CACHE_DIR / f"{provider}_{model or 'default'}_{note_id}.json"
    if use_cache and cache.exists():
        raw = cache.read_text(encoding="utf-8")
    else:
        raw = _call_llm(build_prompt(note), provider, model)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(raw, encoding="utf-8")
    return parse_response(raw, note)
