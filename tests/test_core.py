import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from charttrace import baseline  # noqa: E402
from charttrace.evaluate import evaluate  # noqa: E402
from charttrace.fhir_export import facts_to_bundle, validate_bundle  # noqa: E402
from charttrace.llm_extract import locate, parse_response  # noqa: E402
from charttrace.synth import generate_corpus  # noqa: E402

CORPUS = generate_corpus(20, seed=1)


def test_gold_spans_match_text():
    for r in CORPUS:
        for f in r["facts"]:
            for s, e in f["spans"]:
                assert 0 <= s < e <= len(r["text"])
                assert r["text"][s:e].strip() == r["text"][s:e]


def test_perfect_predictions_score_one():
    preds = {r["note_id"]: [{**f, "span": f["spans"][0],
                             "evidence": r["text"][f["spans"][0][0]:f["spans"][0][1]]} for f in r["facts"]]
             for r in CORPUS}
    res = evaluate(CORPUS, preds)
    assert res["overall"]["f1"] == 1.0
    assert res["grounding_rate"] == 1.0


def test_gold_bundles_are_valid_fhir():
    for r in CORPUS[:5]:
        facts = [{**f, "span": f["spans"][0]} for f in r["facts"]]
        ok, msg = validate_bundle(facts_to_bundle(facts, r["note_id"], r["text"]))
        assert ok, msg


def test_llm_parse_grounds_and_flags_hallucinations():
    note = "PMH: HTN, T2DM.\nCurrent medications:\n- Metformin 500 mg BID\n"
    raw = json.dumps({"facts": [
        {"type": "condition", "key": "hypertension", "evidence": "HTN"},
        {"type": "condition", "key": "asthma", "evidence": "history of asthma"},   # not in note
        {"type": "medication", "key": "metformin", "evidence": "metformin 500 mg BID",
         "dose": "500 mg", "frequency": "BID"},
        {"type": "condition", "key": "not_a_key", "evidence": "x"},               # out of vocab
    ]})
    facts = {f["key"]: f for f in parse_response(raw, note)}
    assert facts["hypertension"]["grounded"] and note[slice(*facts["hypertension"]["span"])] == "HTN"
    assert facts["asthma"]["grounded"] is False
    assert facts["metformin"]["frequency"] == "twice daily"
    assert "not_a_key" not in facts


def test_locate_is_whitespace_tolerant():
    assert locate("BP 120/80,  HR 70", "BP 120/80, HR 70") == [0, 17]


def test_baseline_respects_negation():
    preds = baseline.extract("PMH: HTN. No history of asthma.")
    keys = {p["key"] for p in preds}
    assert "hypertension" in keys and "asthma" not in keys
