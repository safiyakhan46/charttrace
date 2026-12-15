"""Generate synthetic outpatient clinic notes with gold-standard facts.

Because each note is built from structured facts, we know the exact character
span of every mention -- the gold labels and their evidence come for free.

The notes deliberately include traps that break naive extractors. Standard notes have:
  * negated mentions        ("No history of asthma.", "Denies chest pain.")
  * family history          ("Mother had heart failure.")
  * discontinued medications ("Previously on amlodipine, stopped due to ankle oedema.")
  * abbreviations           (HTN, T2DM, BID, QHS)

Hard notes (hard=True) add traps that also challenge LLMs:
  * brand names             ("Lipitor 40 mg" = atorvastatin)
  * dose changes            ("increased from 10 mg to 20 mg" -> current dose is 20 mg)
  * planned medications     ("Consider starting amlodipine if BP remains high")
  * uncertain diagnoses     ("Possible COPD, spirometry requested")
  * resolved conditions     ("Asthma in childhood, resolved")
  * repeated measurements   ("BP 168/96 on arrival, repeat 142/84" -> most recent counts)
  * unit conversion         ("T 99.1 F" -> 37.3 Cel)
Standard notes consume exactly the same random draws with or without this code, so
standard results stay reproducible.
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


def generate_note(rng: random.Random, note_id: str, hard: bool = False) -> dict:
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
    if hard and absent_conds and rng.random() < 0.5:
        res = rng.choice(absent_conds)
        nb.add(" ")
        surf = _pick_surface(rng, CONDITIONS[res]["surface"])
        s = nb.add(surf[0].upper() + surf[1:])
        distractors.append({"kind": "resolved_condition", "key": res, "text": nb.text[s[0]:s[1]], "span": list(s)})
        nb.add(rng.choice([" in childhood, resolved.", " (resolved, no treatment for 10+ years)."]))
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
        name = m.get("surface", m["display"])
        if hard and "brand" in m and rng.random() < 0.35:
            name = m["brand"]
        nb.add("- ")
        start = nb.length
        if hard and len(m["doses"]) > 1 and rng.random() < 0.3:
            old = rng.choice([d for d in m["doses"] if d != dose])
            verb = "increased" if float(dose.split()[0]) > float(old.split()[0]) else "reduced"
            nb.add(f"{name} {verb} from ")
            s_old = nb.add(old)
            distractors.append({"kind": "previous_dose", "key": mk, "text": old, "span": list(s_old)})
            nb.add(f" to {dose} {freq_surface}")
        else:
            nb.add(name)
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
    if hard and rng.random() < 0.5:
        style = rng.choice(["repeat_bp", "fahrenheit"])
    if style in ("repeat_bp", "fahrenheit"):
        nb.add("Vitals: BP ")
        if style == "repeat_bp":
            s1 = nb.add(str(sbp + rng.randint(10, 25)))
            nb.add("/")
            s2 = nb.add(str(dbp + rng.randint(4, 10)))
            for sp in (s1, s2):
                distractors.append({"kind": "superseded_value", "text": nb.text[sp[0]:sp[1]], "span": list(sp)})
            nb.add(" on arrival, repeat ")
        obs("systolic_bp", sbp, nb.add(str(sbp)))
        nb.add("/")
        obs("diastolic_bp", dbp, nb.add(str(dbp)))
        nb.add(" after 5 minutes' rest" if style == "repeat_bp" else "")
        nb.add(", HR ")
        obs("heart_rate", hr, nb.add(str(hr)))
        if style == "fahrenheit":
            temp_f = round(temp * 9 / 5 + 32, 1)
            nb.add(", T ")
            obs("temperature", round((temp_f - 32) * 5 / 9, 1), nb.add(str(temp_f)))
            nb.add(" F, SpO2 ")
        else:
            nb.add(", Temp ")
            obs("temperature", temp, nb.add(str(temp)))
            nb.add(" C, SpO2 ")
        obs("spo2", spo2, nb.add(str(spo2)))
        nb.add("% on room air.\n")
    elif style == "compact":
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
    if hard:
        n = len(cond_keys)
        if absent_conds and rng.random() < 0.5:
            unc = rng.choice(absent_conds)
            n += 1
            nb.add(f"{n}. {rng.choice(['Possible ', 'Query ', 'Suspected '])}")
            s = nb.add(_pick_surface(rng, CONDITIONS[unc]["surface"]))
            distractors.append({"kind": "uncertain_condition", "key": unc, "text": nb.text[s[0]:s[1]], "span": list(s)})
            nb.add(" - not confirmed; further tests requested.\n")
        if absent_meds and rng.random() < 0.6:
            plan = rng.choice(absent_meds)
            pm = MEDICATIONS[plan]
            nb.add(rng.choice(["Consider starting ", "If no improvement, may start ", "Discussed possibly adding "]))
            s = nb.add(pm["display"].lower())
            distractors.append({"kind": "planned_med", "key": plan, "text": nb.text[s[0]:s[1]], "span": list(s)})
            nb.add(f" {rng.choice(pm['doses'])} daily at next review.\n")

    return {"note_id": note_id, "text": nb.text, "facts": list(facts.values()), "distractors": distractors}


def generate_corpus(n: int = 200, seed: int = 7, hard: bool = False) -> list[dict]:
    rng = random.Random(seed)
    prefix = "hard" if hard else "note"
    return [generate_note(rng, f"{prefix}-{i:04d}", hard=hard) for i in range(n)]


def save_jsonl(records: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
