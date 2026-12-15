"""LLM extractor with deterministic grounding.

The model is asked for a *closed-vocabulary* JSON list: each item names a concept
key from our vocabulary plus a verbatim evidence quote. We never trust the model's
offsets -- we locate the quote in the note ourselves. If the quote is not in the
note, the item is flagged `grounded: False` (a likely hallucination) and dropped
from the FHIR output.

Providers (set CHARTTRACE_PROVIDER):
  gemini  -> pip install google-genai ; set GEMINI_API_KEY (default model: gemini-3.6-flash)
  openai  -> pip install openai       ; export OPENAI_API_KEY=...
Raw responses are cached in data/llm_cache/ so reruns are free and reproducible.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from .synth import LOINC, RXNORM, SNOMED
from .vocab import CONDITIONS, MEDICATIONS, OBSERVATIONS, canonical_frequency

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "llm_cache"
PROMPT_VERSION = "v2"  # bump whenever build_prompt changes, so old cached answers are not reused
DEFAULT_MODELS = {"gemini": "gemini-3.6-flash", "openai": "gpt-4o-mini"}


def build_prompt(note: str) -> str:
    conds = "\n".join(f"  {k}: {v['display']}" for k, v in CONDITIONS.items())
    meds = "\n".join(f"  {k}: {v['display']}" for k, v in MEDICATIONS.items())
    obs = "\n".join(f"  {k}: {v['display']} ({v['unit']})" for k, v in OBSERVATIONS.items())
    return f"""You are a clinical information extraction system. Extract facts about THIS patient from the note.

Rules:
- Only include conditions the patient currently HAS, as confirmed diagnoses. Exclude negated mentions
  ("no history of X"), family history ("mother had X"), resolved past conditions, and possible / suspected /
  unconfirmed diagnoses.
- Only include medications the patient is CURRENTLY taking. Exclude discontinued, previous and planned or
  proposed medications. Brand names map to their generic key. If a dose was changed, give the current dose.
- Include each concept once. Use ONLY the keys listed below; skip anything not in the list.
- "evidence" must be copied VERBATIM from the note (the shortest exact phrase that supports the fact).
- For medications give "dose" exactly as written (e.g. "10 mg") and "frequency" as one of:
  "once daily", "twice daily", "at bedtime", "as needed".
- For observations give "value" as a number in the unit listed below (convert if needed, e.g. Fahrenheit to
  Celsius). If something was measured more than once, give the most recent value.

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
            model=model, contents=prompt, config={"response_mime_type": "application/json"})
        return resp.text
    if provider == "openai":
        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model=model, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}])
        return resp.choices[0].message.content
    raise ValueError(f"Unknown provider: {provider}")


class QuotaExhausted(Exception):
    """The daily free-tier quota is used up; further calls today will fail."""


class NetworkDown(Exception):
    """The API could not be reached (no internet / DNS / dropped connection)."""


def _is_rate_limit(exc: Exception) -> bool:
    msg = str(exc).lower()
    return getattr(exc, "code", None) == 429 or "429" in msg or "resource_exhausted" in msg or "rate limit" in msg


def _is_daily_quota(exc: Exception) -> bool:
    return _is_rate_limit(exc) and "perday" in str(exc).lower().replace("_", "").replace(" ", "")


def _is_network(exc: Exception) -> bool:
    msg = str(exc).lower()
    names = {"ConnectError", "ConnectTimeout", "ReadTimeout", "RemoteProtocolError", "ReadError", "WriteError"}
    return (isinstance(exc, (ConnectionError, TimeoutError)) or exc.__class__.__name__ in names
            or any(t in msg for t in ("getaddrinfo", "10053", "10054", "10060", "10051", "timed out",
                                       "connection aborted", "connection reset")))


def _call_with_retry(prompt: str, provider: str, model: str, retries: int = 5) -> str:
    """Call the LLM, retrying per-minute rate limits, server errors and network drops with backoff.

    Raises QuotaExhausted when the daily quota is used up (no point retrying until it resets),
    and NetworkDown when the API stays unreachable.
    """
    for attempt in range(retries):
        try:
            return _call_llm(prompt, provider, model)
        except Exception as exc:
            if _is_daily_quota(exc):
                raise QuotaExhausted(str(exc)[:300]) from exc
            network = _is_network(exc)
            transient = network or _is_rate_limit(exc) or getattr(exc, "code", 0) in (500, 502, 503, 504)
            if not transient:
                raise
            if attempt == retries - 1:
                if network:
                    raise NetworkDown(str(exc)[:300]) from exc
                if _is_rate_limit(exc):  # still limited after ~2.5 min of backoff: treat as the daily cap
                    raise QuotaExhausted(str(exc)[:300]) from exc
                raise
            wait = (10 if network else 5) * 2 ** attempt
            why = "network unreachable" if network else "rate-limited or server busy"
            print(f"\n  {why}; retrying in {wait}s ({exc.__class__.__name__})")
            time.sleep(wait)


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


def cache_path(note_id: str, provider: str | None = None, model: str | None = None) -> Path:
    provider = provider or os.environ.get("CHARTTRACE_PROVIDER", "gemini")
    model = model or os.environ.get("CHARTTRACE_MODEL") or DEFAULT_MODELS[provider]
    return CACHE_DIR / f"{provider}_{model}_{PROMPT_VERSION}_{note_id}.json"


def extract(note: str, note_id: str, provider: str | None = None, model: str | None = None,
            use_cache: bool = True) -> list[dict]:
    provider = provider or os.environ.get("CHARTTRACE_PROVIDER", "gemini")
    model = model or os.environ.get("CHARTTRACE_MODEL") or DEFAULT_MODELS[provider]
    cache = cache_path(note_id, provider, model)
    if use_cache and cache.exists():
        raw = cache.read_text(encoding="utf-8")
    else:
        raw = _call_with_retry(build_prompt(note), provider, model)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(raw, encoding="utf-8")
    return parse_response(raw, note)
