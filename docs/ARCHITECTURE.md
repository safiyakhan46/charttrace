# System Architecture

ChartTrace has four layers: **data**, **extraction**, **trust** (grounding and validation) and **delivery**
(benchmark reports and the review app). Every extractor plugs into the same trust layer, so the rule-based baseline
and the LLM are judged by identical rules.

![System architecture](images/system-architecture.png)

```mermaid
flowchart LR
    subgraph DATA["1 · Data layer"]
        V["vocab.py<br/>SNOMED · ICD-10 · RxNorm · LOINC · UCUM"]
        G["synth.py<br/>Synthetic note generator"]
        N[("data/notes.jsonl<br/>notes + gold facts<br/>+ spans + traps")]
        V --> G --> N
    end

    subgraph EXTRACT["2 · Extraction layer"]
        B["baseline.py<br/>Dictionary + NegEx + regex"]
        L["llm_extract.py<br/>Closed-vocabulary prompt"]
        API(["LLM API<br/>Gemini / OpenAI"])
        C[("data/llm_cache/<br/>raw responses")]
        L <--> API
        L <--> C
    end

    subgraph TRUST["3 · Trust layer"]
        GR["Grounding<br/>locate verbatim quote<br/>→ span or flag"]
        F["fhir_export.py<br/>FHIR R4 Bundle<br/>+ source-span extension"]
        VAL["FHIR R4 validation<br/>fhir.resources"]
        GR --> F --> VAL
    end

    subgraph DELIVER["4 · Delivery layer"]
        E["evaluate.py<br/>P / R / F1 · attributes<br/>grounding · error causes"]
        R[("results/<br/>metrics · predictions<br/>results.md")]
        APP["app.py<br/>Streamlit review UI"]
        E --> R
    end

    N --> B & L
    B --> GR
    L --> GR
    VAL --> APP
    GR --> E
    N -. gold labels .-> E
    R --> APP
    U(["Reviewer"]) <--> APP
```

## Components

| Layer | Component | Responsibility | Key design choice |
|---|---|---|---|
| Data | `vocab.py` | Concept vocabulary and code mappings | One source of truth for codes, shared by generator, extractors and FHIR export |
| Data | `synth.py` | Generates notes with gold facts, character spans and traps | Notes are built from facts, so gold labels and positions are exact by construction |
| Extraction | `baseline.py` | Rule-based extractor | Represents pre-LLM clinical NLP; handles negation but not family history or discontinuation |
| Extraction | `llm_extract.py` | LLM extractor | Closed vocabulary (model picks concept keys, code mapping is deterministic); temperature 0; cached responses |
| Trust | Grounding (`locate`, `is_grounded`) | Verifies every value against the note | Exact → case-insensitive → whitespace-tolerant search; model offsets are never trusted |
| Trust | `fhir_export.py` | Builds and validates the FHIR R4 transaction Bundle | Each resource validated against its own R4 model; provenance via `source-span` extension |
| Delivery | `evaluate.py` | Scores any extractor | Matches by code system + code; attributes scored only on true positives; false positives traced to the trap that caused them |
| Delivery | `app.py` | Review interface | Uses saved predictions, so the public demo works without an API key |

## Data model

### Gold record (`data/notes.jsonl`, one per line)

```json
{
  "note_id": "note-0003",
  "text": "OUTPATIENT CLINIC NOTE\n...",
  "facts": [
    {"type": "medication", "key": "lisinopril", "system": "http://www.nlm.nih.gov/research/umls/rxnorm",
     "code": "29046", "display": "Lisinopril", "dose": "20 mg", "frequency": "once daily",
     "spans": [[304, 326]]}
  ],
  "distractors": [
    {"kind": "family_history", "key": "ckd", "text": "CKD", "span": [275, 278]}
  ]
}
```

### Extracted fact (output of any extractor)

```json
{"type": "condition", "key": "hypertension", "system": "http://snomed.info/sct", "code": "38341003",
 "display": "Essential hypertension", "evidence": "HTN", "span": [202, 205], "grounded": true}
```

## FHIR mapping

| Fact type | FHIR resource | Coding | Value |
|---|---|---|---|
| Condition | `Condition` (clinicalStatus = active) | SNOMED CT + ICD-10-CM | — |
| Medication | `MedicationStatement` (status = active) | RxNorm | `dosage.text` = dose + frequency |
| Observation | `Observation` (status = final) | LOINC | `valueQuantity` in UCUM |
| Patient | `Patient` | identifier = note ID | — |
| Source note | `DocumentReference` (optional) | — | note text as attachment |

Every clinical resource carries:

```json
"extension": [{
  "url": "https://github.com/safiyakhan46/charttrace/fhir/StructureDefinition/source-span",
  "valueString": "304-326"
}]
```

## Technology stack

| Concern | Technology |
|---|---|
| Language | Python 3.11+ |
| FHIR models and validation | `fhir.resources` (R4B models, R4-compatible) |
| LLM | Google Gemini via `google-genai` (OpenAI supported as an alternative) |
| Interface | Streamlit, pandas |
| Testing | pytest |
| Terminologies | SNOMED CT, ICD-10-CM, RxNorm, LOINC, UCUM |
