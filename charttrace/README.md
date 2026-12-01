# ChartTrace

**Clinical notes → FHIR R4, with a source for every value.**

Most of what matters about a patient is locked inside free-text clinic notes. LLMs can pull it out into structured
FHIR records, but they also invent things, miss negation ("no history of asthma") and confuse the patient with their
family ("mother had heart failure"). In healthcare, an extracted value you cannot verify is a liability.

ChartTrace extracts conditions, medications and vital signs/labs from a note into a validated FHIR R4 Bundle, and
**links every value to the exact words in the note it came from**. If the model's evidence cannot be found in the
note, the value is flagged and kept out of the record. A built-in benchmark measures how often each extractor gets it
right.

> Built for GenHacks 2026 (Healthcare & Environmental track). All patient data is synthetic.

## What it does

- **Grounded extraction.** The LLM must quote its evidence verbatim; ChartTrace locates the quote itself and never
  trusts model-supplied offsets. Unfindable quotes are flagged as likely hallucinations.
- **Standards-based output.** Conditions (SNOMED CT + ICD-10-CM), MedicationStatements (RxNorm) and Observations
  (LOINC + UCUM) in a FHIR R4 transaction Bundle, validated against the official resource models. Each resource
  carries a `source-span` extension pointing back to the note.
- **A benchmark with traps.** A synthetic note generator produces notes with known gold-standard facts *and* their
  exact character positions, plus realistic traps: negated conditions, family history, discontinued medications,
  abbreviations (HTN, T2DM, BID, QHS) and varied phrasing ("BP 142/88" vs "blood pressure was 142 over 88").
- **Review interface.** A Streamlit app shows the note with highlighted evidence, the extracted facts, correct /
  wrong / missed counts and the downloadable FHIR Bundle.

## Results

200 synthetic notes, 2,768 gold facts, 759 traps.

| Method | Condition F1 | Medication F1 | Observation F1 | Overall F1 | Dose acc. | Freq. acc. | Grounded |
|---|---|---|---|---|---|---|---|
| Rule-based baseline (dictionary + NegEx + regex) | 0.917 | 0.931 | 0.800 | 0.871 | 1.000 | 1.000 | 100% |
| LLM + grounding | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

Baseline false positives come entirely from traps it cannot model: family history (129) and discontinued
medications (102). Its missed observations come from prose-style vitals.

## Quick start

```bash
pip install -r requirements.txt
python scripts/generate_data.py --n 200 --seed 7       # build the benchmark
python scripts/run_benchmark.py --methods baseline      # score the baseline

export GEMINI_API_KEY=...                               # free key from Google AI Studio
python scripts/run_benchmark.py --methods baseline llm --limit 50

streamlit run app.py                                    # demo
pytest -q                                               # tests
```

LLM responses are cached in `data/llm_cache/`, so reruns are free and results are reproducible.

## How it works

```
synthetic note ──► extractor (baseline | LLM) ──► grounding check ──► FHIR R4 Bundle ──► validation
      │                                                  │
      └── gold facts + spans + traps ──► evaluation ◄────┘   (P/R/F1, attribute accuracy, grounding, error causes)
```

| File | Purpose |
|---|---|
| `charttrace/vocab.py` | Concept vocabulary with SNOMED, ICD-10, RxNorm, LOINC and UCUM codes |
| `charttrace/synth.py` | Synthetic note generator with gold spans and traps |
| `charttrace/baseline.py` | Rule-based extractor (dictionary + NegEx-style negation + regex) |
| `charttrace/llm_extract.py` | Closed-vocabulary LLM extractor with deterministic evidence grounding |
| `charttrace/fhir_export.py` | FHIR R4 Bundle builder with source-span provenance, plus validation |
| `charttrace/evaluate.py` | Metrics and false-positive analysis by trap type |
| `app.py` | Streamlit review interface |

## Limitations

- Notes are template-generated, so they are cleaner and more regular than real clinical text. Results show relative
  behaviour of methods, not real-world accuracy.
- The vocabulary is closed (10 conditions, 11 medications, 9 observations); unseen concepts are ignored.
- Not a medical device, and not for use with real patient data.

## Next steps

Evaluate on de-identified real notes under appropriate access; open vocabulary via terminology services; add
temporal reasoning (onset dates, medication changes) for longitudinal patient records.

## Built with

Python, Streamlit, pandas, [fhir.resources](https://github.com/nazrulworld/fhir.resources), Google Gemini API
(`google-genai`), pytest. AI coding assistance (Claude) was used during development.
