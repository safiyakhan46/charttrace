"""Generate synthetic outpatient clinic notes with gold-standard facts.

Because each note is built from structured facts, we know the exact character
span of every mention -- the gold labels and their evidence come for free.

The notes deliberately include traps that break naive extractors:
  * negated mentions        ("No history of asthma.", "Denies chest pain.")
  * family history          ("Mother had heart failure.")
  * discontinued medications ("Previously on amlodipine, stopped due to ankle oedema.")
  * abbreviations           (HTN, T2DM, BID, QHS)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .vocab import CONDITIONS, FREQUENCIES, MEDICATIONS, NEGATABLE_SYMPTOMS, OBSERVATIONS

SNOMED = "http://snomed.info/sct"
RXNORM = "http://www.nlm.nih.gov/research/umls/rxnorm"
LOINC = "http://loinc.org"

FIRST = ["Amira", "Omar", "Leila", "Daniel", "Priya", "Hassan", "Sofia", "Yusuf", "Mei", "Lucas",
         "Fatima", "Noah", "Aisha", "Ethan", "Zara", "Karim", "Nadia", "Ravi", "Elena", "Samir"]
LAST = ["Haddad", "Okafor", "Rahman", "Silva", "Novak", "Kaur", "Mansour", "Chen", "Ibrahim", "Weber",
        "Farouk", "Patel", "Nasser", "Kowalski", "Mendes", "Qureshi", "Lindqvist", "Osei", "Torres", "Aziz"]
REASONS = ["routine follow-up", "medication review", "a 3-month check-up", "follow-up of chronic conditions",
           "review of recent blood results"]
RELATIVES = ["Mother", "Father", "Brother", "Sister"]
STOP_REASONS = ["ankle oedema", "cough", "GI upset", "dizziness", "patient preference"]


class NoteBuilder:
    """Appends text and records character spans of tagged mentions."""

    def __init__(self):
        self.parts: list[str] = []
        self.length = 0

    def add(self, text: str) -> tuple[int, int]:
        start = self.length
        self.parts.append(text)
        self.length += len(text)
        return start, self.length

    @property
    def text(self) -> str:
        return "".join(self.parts)


def _pick_surface(rng, options):
    return rng.choice(options)


def generate_note(rng: random.Random, note_id: str) -> dict:
    nb = NoteBuilder()
    facts: dict[str, dict] = {}
    distractors: list[dict] = []

    def fact(fid, base, span):
        if fid not in facts:
            facts[fid] = {**base, "spans": []}
        facts[fid]["spans"].append(list(span))

    # ---- patient profile -------------------------------------------------
    age = rng.randint(35, 86)
    sex = rng.choice(["male", "female"])
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    cond_keys = rng.sample(list(CONDITIONS), k=rng.randint(2, 5))
    med_keys = [m for m, v in MEDICATIONS.items() if v["treats"] in cond_keys and rng.random() < 0.85]
    absent_conds = [c for c in CONDITIONS if c not in cond_keys]
    absent_meds = [m for m in MEDICATIONS if m not in med_keys and "surface" not in MEDICATIONS[m]]

    # ---- header + HPI ----------------------------------------------------
    nb.add(f"OUTPATIENT CLINIC NOTE\nPatient: {name} | Age: {age} | Sex: {sex}\n\n")
    nb.add(f"HPI: {age}-year-old {sex} seen for {rng.choice(REASONS)}. ")
    for sym in rng.sample(NEGATABLE_SYMPTOMS, k=rng.randint(1, 3)):
        lead = rng.choice(["Denies ", "No ", "Negative for "])
        nb.add(lead)
        s = nb.add(sym)
        distractors.append({"kind": "negated_symptom", "text": sym, "span": list(s)})
        nb.add(". ")
    nb.add("\n\n")

    # ---- past medical history -------------------------------------------
    nb.add("PMH: ")
    for i, ck in enumerate(cond_keys):
        c = CONDITIONS[ck]
        s = nb.add(_pick_surface(rng, c["surface"]))
        fact(f"cond:{ck}", {"type": "condition", "key": ck, "system": SNOMED, "code": c["snomed"],
                             "icd10": c["icd10"], "display": c["display"]}, s)
        nb.add(", " if i < len(cond_keys) - 1 else ".")
    if absent_conds and rng.random() < 0.6:
        neg = rng.choice(absent_conds)
        nb.add(" No history of ")
        s = nb.add(_pick_surface(rng, CONDITIONS[neg]["surface"]))
        distractors.append({"kind": "negated_condition", "key": neg, "text": nb.text[s[0]:s[1]], "span": list(s)})
        nb.add(".")
    nb.add("\n")

    # ---- family history (distractor) --------------------------------------
    if absent_conds and rng.random() < 0.6:
        fh = rng.choice(absent_conds)
        nb.add(f"Family history: {rng.choice(RELATIVES)} had ")
        s = nb.add(_pick_surface(rng, CONDITIONS[fh]["surface"]))
        distractors.append({"kind": "family_history", "key": fh, "text": nb.text[s[0]:s[1]], "span": list(s)})
        nb.add(".\n")
    nb.add("\n")

    # ---- medications --------------------------------------------------------
    nb.add("Current medications:\n")
    if not med_keys:
        nb.add("- None\n")
    for mk in med_keys:
        m = MEDICATIONS[mk]
        dose = rng.choice(m["doses"])
        if "freq_override" in m:
            canon_freq = "as needed"
            freq_surface = rng.choice(m["freq_override"])
        else:
            canon_freq = rng.choice(["once daily", "once daily", "twice daily", "at bedtime"])
            freq_surface = rng.choice(FREQUENCIES[canon_freq])
        nb.add("- ")
        start = nb.length
        nb.add(m.get("surface", m["display"]))
        nb.add(f" {dose} {freq_surface}")
        fact(f"med:{mk}", {"type": "medication", "key": mk, "system": RXNORM, "code": m["rxnorm"],
                           "display": m["display"], "dose": dose, "frequency": canon_freq},
             (start, nb.length))
        nb.add("\n")
    if absent_meds and rng.random() < 0.5:
        stopped = rng.choice(absent_meds)
        nb.add("Previously on ")
        s = nb.add(MEDICATIONS[stopped]["display"].lower())
        distractors.append({"kind": "discontinued_med", "key": stopped, "text": nb.text[s[0]:s[1]], "span": list(s)})
        nb.add(f", stopped due to {rng.choice(STOP_REASONS)}.\n")
    nb.add("\n")

    # ---- vitals ------------------------------------------------------------
    def obs(key, value, span):
        o = OBSERVATIONS[key]
        fact(f"obs:{key}", {"type": "observation", "key": key, "system": LOINC, "code": o["loinc"],
                            "display": o["display"], "value": value, "unit": o["unit"]}, span)

    sbp = rng.randint(105, 165) if "hypertension" not in cond_keys else rng.randint(125, 175)
    dbp = rng.randint(60, 98)
    hr = rng.randint(55, 105)
    temp = round(rng.uniform(36.2, 37.9), 1)
    spo2 = rng.randint(90, 100) if "copd" in cond_keys else rng.randint(95, 100)
    style = rng.choice(["compact", "compact", "prose"])
    if style == "compact":
        nb.add("Vitals: BP ")
        obs("systolic_bp", sbp, nb.add(str(sbp)))
        nb.add("/")
        obs("diastolic_bp", dbp, nb.add(str(dbp)))
        nb.add(", HR ")
        obs("heart_rate", hr, nb.add(str(hr)))
        nb.add(", Temp ")
        obs("temperature", temp, nb.add(str(temp)))
        nb.add(" C, SpO2 ")
        obs("spo2", spo2, nb.add(str(spo2)))
        nb.add("% on room air.\n")
    else:
        nb.add("On examination, blood pressure was ")
        obs("systolic_bp", sbp, nb.add(str(sbp)))
        nb.add(" over ")
        obs("diastolic_bp", dbp, nb.add(str(dbp)))
        nb.add(rng.choice([", pulse ", ", heart rate "]))
        obs("heart_rate", hr, nb.add(str(hr)))
        nb.add(rng.choice([" bpm, afebrile at ", ", temperature "]))
        obs("temperature", temp, nb.add(str(temp)))
        nb.add(rng.choice(["\u00b0C, sats ", " C, oxygen saturation "]))
        obs("spo2", spo2, nb.add(str(spo2)))
        nb.add("% on air.\n")

    # ---- labs --------------------------------------------------------------
    labs = []
    if "t2dm" in cond_keys or rng.random() < 0.2:
        labs.append(("hba1c", rng.choice(["HbA1c", "HbA1c", "A1c of"]), round(rng.uniform(5.4, 10.5), 1), "%"))
    if "ckd" in cond_keys or rng.random() < 0.4:
        labs.append(("creatinine", rng.choice(["Creatinine", "Cr"]), round(rng.uniform(0.7, 2.8), 2), " mg/dL"))
    if "hyperlipidemia" in cond_keys or rng.random() < 0.2:
        labs.append(("ldl", rng.choice(["LDL", "LDL-C"]), rng.randint(60, 190), " mg/dL"))
    if "hypothyroidism" in cond_keys:
        labs.append(("tsh", "TSH", round(rng.uniform(0.4, 9.0), 1), " mIU/L"))
    if labs:
        nb.add("Labs: ")
        for i, (key, label, val, unit) in enumerate(labs):
            nb.add(f"{label} ")
            obs(key, val, nb.add(str(val)))
            nb.add(unit + ("; " if i < len(labs) - 1 else ".\n"))
    nb.add("\n")

    # ---- assessment & plan (second mentions) ------------------------------
    nb.add("Assessment/Plan:\n")
    for i, ck in enumerate(cond_keys, 1):
        nb.add(f"{i}. ")
        s = nb.add(_pick_surface(rng, CONDITIONS[ck]["surface"]))
        fact(f"cond:{ck}", {}, s)
        treating = [MEDICATIONS[m]["display"].lower() for m in med_keys if MEDICATIONS[m]["treats"] == ck]
        nb.add(f" - continue {treating[0]}.\n" if treating else " - monitor, lifestyle advice given.\n")

    return {"note_id": note_id, "text": nb.text, "facts": list(facts.values()), "distractors": distractors}


def generate_corpus(n: int = 200, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    return [generate_note(rng, f"note-{i:04d}") for i in range(n)]


def save_jsonl(records: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
