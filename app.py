"""ChartTrace demo: streamlit run app.py"""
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
COLORS = {"condition": "#fde68a", "medication": "#bfdbfe", "observation": "#bbf7d0", "trap": "#fecaca"}

st.set_page_config(page_title="ChartTrace", layout="wide")
st.title("ChartTrace")
st.caption("Clinical notes → FHIR R4, where every extracted value links back to the exact words it came from. "
           "All patients are synthetic.")


@st.cache_data
def load_notes():
    path = ROOT / "data" / "notes.jsonl"
    return load_jsonl(path) if path.exists() else generate_corpus(50, seed=7)


@st.cache_data
def load_saved_predictions(method):
    path = ROOT / "results" / f"predictions_{method}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def highlight(text, facts, traps=()):
    marks = [(f["span"][0], f["span"][1], f["type"], f.get("display", "")) for f in facts if f.get("span")]
    marks += [(t["span"][0], t["span"][1], "trap", t["kind"].replace("_", " ")) for t in traps]
    marks.sort()
    out, pos = [], 0
    for s, e, kind, label in marks:
        if s < pos:
            continue
        out.append(html.escape(text[pos:s]))
        out.append(f'<mark title="{html.escape(label)}" style="background:{COLORS[kind]};padding:0 2px;'
                   f'border-radius:3px">{html.escape(text[s:e])}</mark>')
        pos = e
    out.append(html.escape(text[pos:]))
    return ('<div style="white-space:pre-wrap;font-family:ui-monospace,monospace;font-size:0.9rem;'
            'line-height:1.6;border:1px solid #e5e7eb;border-radius:8px;padding:12px">' + "".join(out) + "</div>")


notes = load_notes()
llm_saved = load_saved_predictions("llm")

with st.sidebar:
    source = st.radio("Note", ["Benchmark note", "Paste your own"])
    methods = ["Rule-based baseline"]
    if llm_saved or os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY"):
        methods.append("LLM + grounding")
    method = st.radio("Extractor", methods, index=len(methods) - 1)
    show_traps = st.checkbox("Show traps (negation, family history, stopped meds)", value=True)
    st.markdown(" ".join(f'<span style="background:{c};padding:1px 6px;border-radius:3px;margin-right:4px">'
                         f'{k}</span>' for k, c in COLORS.items()), unsafe_allow_html=True)

record = None
if source == "Benchmark note":
    idx = st.sidebar.number_input("Note #", 0, len(notes) - 1, 0)
    record = notes[idx]
    text, note_id = record["text"], record["note_id"]
else:
    text = st.text_area("Paste a (synthetic, de-identified) clinic note", height=250)
    note_id = "pasted-" + str(abs(hash(text)))[:10]
    show_traps = False
    if not text.strip():
        st.stop()

if method.startswith("LLM"):
    facts = llm_saved.get(note_id) if note_id in llm_saved else None
    if facts is None:
        with st.spinner("Calling the LLM…"):
            facts = llm_extract.extract(text, note_id)
else:
    facts = baseline.extract(text)

for f in facts:
    f["grounded"] = f.get("grounded", True) and is_grounded(f, text)
grounded = [f for f in facts if f["grounded"]]

left, right = st.columns([1.1, 1])
with left:
    st.subheader("Source note")
    traps = record["distractors"] if (record and show_traps) else []
    st.markdown(highlight(text, grounded, traps), unsafe_allow_html=True)

with right:
    st.subheader("Extracted facts")
    rows = [{"type": f["type"], "concept": f["display"], "code": f"{f['code']}",
             "detail": f.get("dose") and f"{f.get('dose')} {f.get('frequency') or ''}" or
                       (f"{f['value']} {f['unit']}" if f.get("value") is not None else ""),
             "evidence": f.get("evidence"), "grounded": "✅" if f["grounded"] else "⚠️ not in note"}
            for f in facts]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    if record:
        gold = {(f["type"], f["code"]) for f in record["facts"]}
        pred = {(f["type"], f["code"]) for f in grounded}
        c1, c2, c3 = st.columns(3)
        c1.metric("Correct", len(gold & pred))
        c2.metric("Wrong (false positives)", len(pred - gold))
        c3.metric("Missed", len(gold - pred))

    bundle = facts_to_bundle(grounded, note_id)
    ok, msg = validate_bundle(bundle)
    st.subheader("FHIR R4 Bundle")
    (st.success if ok else st.error)(msg)
    st.download_button("Download bundle.json", json.dumps(bundle, indent=2), f"{note_id}.json", "application/json")
    with st.expander("View JSON"):
        st.json(bundle)
