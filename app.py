"""ChartTrace review app: streamlit run app.py"""
import hashlib
import html
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from charttrace import baseline, llm_extract
from charttrace.evaluate import is_grounded
from charttrace.fhir_export import facts_to_bundle, validate_bundle
from charttrace.synth import generate_corpus, load_jsonl

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="ChartTrace: verified chart abstraction", page_icon="🩺", layout="wide")

# ---------------------------------------------------------------------------------------------- constants
COLORS = {"condition": "#fde68a", "medication": "#bfdbfe", "observation": "#bbf7d0", "trap": "#fecaca"}
LEGEND = {"condition": "Problem", "medication": "Medication", "observation": "Vital / lab",
          "trap": "Trap: should NOT be recorded"}
UNITS = {"mm[Hg]": "mmHg", "/min": "bpm", "Cel": "°C", "%": "%", "mg/dL": "mg/dL", "m[IU]/L": "mIU/L"}
TRAP_LABELS = {
    "negated_condition": "Negated (\"no history of\")", "family_history": "Family history, not the patient",
    "discontinued_med": "Stopped medication", "planned_med": "Planned, not yet started",
    "resolved_condition": "Resolved condition", "uncertain_condition": "Possible / suspected only",
    "previous_dose": "Old dose (dose was changed)", "superseded_value": "Earlier reading (repeated later)",
}
SHORT_NAMES = {"systolic_bp": "Systolic BP", "diastolic_bp": "Diastolic BP", "heart_rate": "Heart rate",
               "temperature": "Temperature", "spo2": "SpO₂", "hba1c": "HbA1c", "creatinine": "Creatinine",
               "ldl": "LDL cholesterol", "tsh": "TSH", "t2dm": "Type 2 diabetes", "gerd": "GERD",
               "copd": "COPD", "ckd": "Chronic kidney disease", "hypertension": "Hypertension"}
OBS_ORDER = ["systolic_bp", "diastolic_bp", "heart_rate", "temperature", "spo2", "hba1c", "creatinine", "ldl", "tsh"]
DATASETS = {"Hard notes (extra traps)": ("notes_hard.jsonl", "results/hard"),
            "Standard notes": ("notes.jsonl", "results")}
AI, RULES = "AI with source check (Gemini)", "Rule-based (for comparison)"
HAS_KEY = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
               or os.environ.get("OPENAI_API_KEY"))
EXAMPLE_NOTE = """PMH: HTN, T2DM. Mother had CKD. No history of asthma.
Current medications:
- Glucophage 500 mg BID
- Lisinopril increased from 10 mg to 20 mg daily
Previously on atorvastatin, stopped due to myalgia.
Plan: consider starting amlodipine 5 mg if BP stays high.
Vitals: BP 150/92, HR 80, T 99.5 F."""


# ---------------------------------------------------------------------------------------------- data
@st.cache_data
def load_notes(filename):
    path = ROOT / "data" / filename
    return load_jsonl(path) if path.exists() else generate_corpus(50, seed=7, hard="hard" in filename)


@st.cache_data
def load_saved_predictions(results_dir):
    """Saved Gemini predictions for this dataset (prefers Gemini 3.6 Flash if several models were run)."""
    files = sorted((ROOT / results_dir).glob("predictions_llm_*.json"),
                   key=lambda f: ("3.6-flash" not in f.name, f.name))
    return json.loads(files[0].read_text()) if files else {}


def name(f):
    """Short clinical name for a fact (gold or predicted)."""
    return SHORT_NAMES.get(f.get("key"), f.get("display", ""))


def fmt_unit(u):
    return UNITS.get(u, u or "")


def fmt_value(v, unit):
    u = fmt_unit(unit)
    return f"{fmt_num(v)}{u}" if u in ("%", "°C") else f"{fmt_num(v)} {u}".strip()


def fmt_num(v):
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


# ---------------------------------------------------------------------------------------------- rendering
def highlight(text, facts, traps=(), mistaken=()):
    """traps: trap phrases to show; mistaken: the subset this method actually fell for."""
    def hits_trap(span):
        return any(span[0] < t["span"][1] and t["span"][0] < span[1] for t in mistaken)
    marks = [(f["span"][0], f["span"][1], "wrong" if hits_trap(f["span"]) else f["type"],
              ("Recorded by mistake (trap): " if hits_trap(f["span"]) else LEGEND[f["type"]] + ": ") + name(f))
             for f in facts if f.get("span")]
    marks += [(t["span"][0], t["span"][1], "trap", "Trap: " + TRAP_LABELS.get(t["kind"], t["kind"]))
              for t in traps]
    marks.sort(key=lambda m: (m[0], -m[1]))
    out, pos = [], 0
    for s, e, kind, label in marks:
        if s < pos:
            continue
        border = "border-bottom:3px solid #dc2626;" if kind in ("trap", "wrong") else ""
        bg = "#fca5a5" if kind == "wrong" else COLORS[kind]
        out.append(html.escape(text[pos:s]))
        out.append(f'<mark title="{html.escape(label)}" style="background:{bg};{border}'
                   f'padding:1px 3px;border-radius:3px;color:#111827">{html.escape(text[s:e])}</mark>')
        pos = e
    out.append(html.escape(text[pos:]))
    return ('<div style="white-space:pre-wrap;font-family:ui-monospace,Consolas,monospace;font-size:0.95rem;'
            'line-height:1.75;background:#fff;color:#111827;border:1px solid #d1d5db;border-radius:10px;'
            'padding:16px 18px">' + "".join(out) + "</div>")


def legend_html():
    chip = ('<span style="background:{bg};{extra}padding:2px 8px;border-radius:4px;margin:0 6px 6px 0;'
            'display:inline-block;color:#111827;font-size:0.85rem">{label}</span>')
    items = [chip.format(bg=c, extra="", label=LEGEND[k]) for k, c in COLORS.items() if k != "trap"]
    items.append(chip.format(bg=COLORS["trap"], extra="border-bottom:3px solid #dc2626;", label=LEGEND["trap"]))
    items.append(chip.format(bg="#fca5a5", extra="border-bottom:3px solid #dc2626;", label="Trap recorded by mistake"))
    return " ".join(items)


# ---------------------------------------------------------------------------------------------- benchmark checks
def trap_outcomes(record, facts):
    """For each benchmark trap, was it (correctly) kept out of the record? Returns (table rows, traps fallen for)."""
    by_key = {f.get("key"): f for f in facts}
    gold_keys = {f["key"] for f in record["facts"]}
    superseded = sorted((t for t in record["distractors"] if t["kind"] == "superseded_value"),
                        key=lambda t: t["span"][0])
    sup_key = {id(t): k for t, k in zip(superseded, ["systolic_bp", "diastolic_bp"])}
    rows, mistaken = [], []
    for t in record["distractors"]:
        kind = t["kind"]
        if kind not in TRAP_LABELS:
            continue
        if kind == "previous_dose":
            f = by_key.get(t["key"])
            wrong = bool(f and (f.get("dose") or "").strip().lower() == t["text"].lower())
        elif kind == "superseded_value":
            f = by_key.get(sup_key.get(id(t)))
            wrong = bool(f and f.get("value") is not None and abs(float(f["value"]) - float(t["text"])) < 0.01)
        else:
            wrong = t.get("key") in by_key and t.get("key") not in gold_keys
        if wrong:
            mistaken.append(t)
        rows.append({"Note says": f"“{t['text']}”", "Why it must be left out": TRAP_LABELS[kind],
                     "Result": "❌ Recorded by mistake" if wrong else "✅ Correctly left out"})
    return rows, mistaken


def accuracy(record, facts):
    gold = {(f["type"], f["code"]): f for f in record["facts"]}
    pred = {(f["type"], f["code"]): f for f in facts}
    correct, detail_errors = [], []
    for k in gold.keys() & pred.keys():
        g, p = gold[k], pred[k]
        if g["type"] == "medication":
            issues = [f"{a.capitalize()}: recorded '{p.get(a) or 'none'}', note says '{g[a]}'"
                      for a in ("dose", "frequency") if str(p.get(a) or "").lower() != str(g[a]).lower()]
        elif g["type"] == "observation":
            ok = p.get("value") is not None and abs(float(p["value"]) - float(g["value"])) < (
                0.11 if g["key"] == "temperature" else 0.011)
            issues = [] if ok else [f"Value: recorded {fmt_num(p.get('value'))}, note says {fmt_num(g['value'])}"]
        else:
            issues = []
        (detail_errors if issues else correct).append((g, "; ".join(issues)))
    wrong = [pred[k] for k in pred.keys() - gold.keys()]
    missed = [gold[k] for k in gold.keys() - pred.keys()]
    return correct, detail_errors, wrong, missed


# ---------------------------------------------------------------------------------------------- header
st.markdown("## 🩺 ChartTrace")
st.markdown("**Turn a clinic note into a structured record, and see exactly where every item came from.** "
            "Each extracted item is checked against the note's own words; anything that can't be found is never "
            "added to the record. *All patients are synthetic. Research demo, not for clinical use.*")

# ---------------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 1 · Choose a note")
    source = st.radio("Source", ["Benchmark note", "Paste your own note"], label_visibility="collapsed")
    record, text, note_id, llm_saved = None, "", "", {}
    if source == "Benchmark note":
        dataset = st.selectbox("Benchmark set", list(DATASETS))
        notes = load_notes(DATASETS[dataset][0])
        llm_saved = load_saved_predictions(DATASETS[dataset][1])
        only_ai = st.checkbox(f"Only notes with saved AI results ({len(llm_saved)})", value=bool(llm_saved),
                              disabled=not llm_saved)
        choices = [i for i, r in enumerate(notes) if not only_ai or r["note_id"] in llm_saved]
        default = choices.index(15) if 15 in choices else 0
        idx = st.selectbox("Note", choices, index=default,
                           format_func=lambda i: f"Note #{i}" + ("  ·  AI result saved" if notes[i]["note_id"]
                                                                  in llm_saved else ""))
        record = notes[idx]
        text, note_id = record["text"], record["note_id"]
    else:
        if st.button("Load example note"):
            st.session_state["pasted"] = EXAMPLE_NOTE

    st.markdown("### 2 · Extraction method")
    ai_available = HAS_KEY or (record is not None and note_id in llm_saved)
    method = st.radio("Method", [AI, RULES], label_visibility="collapsed", index=0 if ai_available else 1)
    if method == AI and not ai_available:
        st.caption("No AI result is saved for this note, and live AI is off in this demo (no API key). "
                   "Showing the rule-based method instead.")
        method = RULES
    elif method == AI and record is not None and note_id in llm_saved:
        st.caption("Showing the saved Gemini 3.6 Flash result for this note.")

    st.markdown("### 3 · Display")
    show_traps = st.toggle("Highlight traps", value=True, disabled=record is None,
                           help="Phrases a careful abstractor must NOT record: family history, stopped or planned "
                                "medications, old doses, resolved or uncertain diagnoses.")
    st.markdown(legend_html(), unsafe_allow_html=True)
    st.caption("Hover over a highlight to see what it is.")

if source == "Paste your own note":
    text = st.text_area("Paste a synthetic or de-identified clinic note (no real patient data)",
                        key="pasted", height=230)
    note_id = "pasted-" + hashlib.sha1(text.encode()).hexdigest()[:10]
    if not text.strip():
        st.info("Paste a note above, or click **Load example note** in the sidebar.")
        st.stop()

# ---------------------------------------------------------------------------------------------- extraction
if method == AI:
    facts = llm_saved.get(note_id)
    if facts is None:
        try:
            with st.spinner("Asking Gemini…"):
                facts = llm_extract.extract(text, note_id)
        except Exception as exc:
            st.warning(f"The AI call failed ({exc.__class__.__name__}), so the rule-based method is shown instead.")
            method, facts = RULES, baseline.extract(text)
else:
    facts = baseline.extract(text)
facts = [dict(f) for f in facts]
for f in facts:
    f["grounded"] = f.get("grounded", True) and is_grounded(f, text)
grounded = [f for f in facts if f["grounded"]]
ungrounded = [f for f in facts if not f["grounded"]]

st.caption(f"Method shown: **{method}**")
left, right = st.columns([1, 1.05], gap="large")

with left:
    st.markdown("#### Source note")
    traps = [t for t in record["distractors"] if t["kind"] in TRAP_LABELS] if (record and show_traps) else []
    mistaken = trap_outcomes(record, grounded)[1] if (record and show_traps) else []
    st.html(highlight(text, grounded, traps, mistaken))  # raw HTML, so lines starting with "- " stay as written

with right:
    tabs = st.tabs(["Chart summary", "Accuracy check", "FHIR record"] if record else ["Chart summary", "FHIR record"])

    # ---- chart summary ------------------------------------------------------------------------
    with tabs[0]:
        conds = [f for f in grounded if f["type"] == "condition"]
        meds = [f for f in grounded if f["type"] == "medication"]
        obs = sorted((f for f in grounded if f["type"] == "observation"),
                     key=lambda f: OBS_ORDER.index(f["key"]) if f.get("key") in OBS_ORDER else 99)

        if grounded:
            st.success(f"✅ All {len(grounded)} items below were found word-for-word in the note, so none was "
                       "invented. Being in the note doesn't prove it was read in the right context (e.g. family "
                       "history), which is what the Accuracy check measures on benchmark notes.")

        st.markdown(f"**Problem list** ({len(conds)})")
        if conds:
            st.dataframe(pd.DataFrame([{"Problem": name(f), "Note says": f"“{f['evidence']}”",
                                        "SNOMED CT": f["code"]} for f in conds]),
                         hide_index=True, width="stretch")
        else:
            st.caption("None recorded.")

        st.markdown(f"**Current medications** ({len(meds)})")
        if meds:
            st.dataframe(pd.DataFrame([{"Medication": f["display"], "Dose": f.get("dose") or "—",
                                        "Frequency": f.get("frequency") or "—", "Note says": f"“{f['evidence']}”",
                                        "RxNorm": f["code"]} for f in meds]),
                         hide_index=True, width="stretch")
        else:
            st.caption("None recorded.")

        st.markdown(f"**Vitals & labs** ({len(obs)})")
        if obs:
            by_key = {f["key"]: f for f in obs}
            rows, done = [], set()
            if "systolic_bp" in by_key and "diastolic_bp" in by_key:
                s_, d_ = by_key["systolic_bp"], by_key["diastolic_bp"]
                rows.append({"Measurement": "Blood pressure",
                             "Value": f"{fmt_num(s_['value'])}/{fmt_num(d_['value'])} mmHg",
                             "Note says": f"“{s_['evidence']}/{d_['evidence']}”",
                             "LOINC": f"{s_['code']}, {d_['code']}"})
                done = {"systolic_bp", "diastolic_bp"}
            for f in obs:
                if f["key"] in done:
                    continue
                rows.append({"Measurement": name(f), "Value": fmt_value(f.get("value"), f.get("unit")),
                             "Note says": f"“{f['evidence']}”", "LOINC": f["code"]})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.caption("None recorded.")

        if ungrounded:
            st.warning(f"**{len(ungrounded)} item(s) kept out of the record**: the method suggested them, but "
                       "their supporting text could not be found in the note.")
            st.dataframe(pd.DataFrame([{"Suggested item": name(f), "Claimed source text": f.get("evidence")}
                                       for f in ungrounded]), hide_index=True, width="stretch")

    # ---- accuracy check (benchmark notes only) ------------------------------------------------
    if record:
        with tabs[1]:
            correct, detail_errors, wrong, missed = accuracy(record, grounded)
            st.caption("Benchmark notes come with the correct answers, so every result can be checked.")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Correct", len(correct), help="Right item with the right dose / value")
            c2.metric("Wrong detail", len(detail_errors), help="Right item, but the dose, frequency or value is wrong")
            c3.metric("Wrongly added", len(wrong), help="Recorded, but should not be in the record")
            c4.metric("Missed", len(missed), help="In the note, but not recorded")
            if not (detail_errors or wrong or missed):
                st.success("Every item matches the correct answer: nothing wrong, nothing missed.")
            if detail_errors:
                st.markdown("**Wrong detail**")
                st.dataframe(pd.DataFrame([{"Item": name(g), "What went wrong": issue} for g, issue in detail_errors]),
                             hide_index=True, width="stretch")
            if wrong:
                st.markdown("**Wrongly added**")
                st.dataframe(pd.DataFrame([{"Item": name(f), "Note says": f"“{f.get('evidence')}”"}
                                           for f in wrong]), hide_index=True, width="stretch")
            if missed:
                st.markdown("**Missed**")
                st.dataframe(pd.DataFrame([{"Item": name(g),
                                            "Note says": f"“{text[g['spans'][0][0]:g['spans'][0][1]]}”"}
                                           for g in missed]),
                             hide_index=True, width="stretch")
            outcomes = trap_outcomes(record, grounded)[0]
            if outcomes:
                n_ok = sum(r["Result"].startswith("✅") for r in outcomes)
                st.markdown(f"**Traps in this note: {n_ok} of {len(outcomes)} correctly left out**")
                st.dataframe(pd.DataFrame(outcomes), hide_index=True, width="stretch")

    # ---- FHIR record --------------------------------------------------------------------------
    with tabs[-1]:
        bundle = facts_to_bundle(grounded, note_id)
        ok, msg = validate_bundle(bundle)
        (st.success if ok else st.error)(("✅ " if ok else "") + msg[0].upper() + msg[1:])
        n_res = len(bundle["entry"]) - 1
        st.markdown(f"{n_res} clinical resources (Condition, MedicationStatement, Observation) plus the Patient. "
                    "Each resource carries a link to the exact characters of the note it came from.")
        st.download_button("⬇️ Download FHIR bundle (JSON)", json.dumps(bundle, indent=2), f"{note_id}.json",
                           "application/json")
        with st.expander("View the FHIR JSON"):
            st.json(bundle)
