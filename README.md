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

**▶️ [Demo video (2:43)](https://youtu.be/TyVedPScnt0)** · **🏆 [Devpost submission](https://devpost.com/software/charttrace)**

![ChartTrace review app on a hard benchmark note](docs/images/app-demo.png)

## Documentation

- [Problem statement](docs/PROBLEM_STATEMENT.md): the problem, who it affects, objectives and success criteria
- [System architecture](docs/ARCHITECTURE.md): layers, components, data model and FHIR mapping
- [Process flows](docs/FLOW.md): extraction sequence, grounding decision, benchmark and reviewer flows

![System architecture](docs/images/system-architecture.png)

## What it does

- **Grounded extraction.** The LLM must quote its evidence verbatim; ChartTrace locates the quote itself and never
  trusts model-supplied offsets. Unfindable quotes are flagged as likely hallucinations.
- **Standards-based output.** Conditions (SNOMED CT + ICD-10-CM), MedicationStatements (RxNorm) and Observations
  (LOINC + UCUM) in a FHIR R4 transaction Bundle, validated against the official resource models. Each resource
  carries a `source-span` extension pointing back to the note.
- **A benchmark with traps.** A synthetic note generator produces notes with known gold-standard facts *and* their
  exact character positions, plus realistic traps: negated conditions, family history, discontinued medications,
  abbreviations (HTN, T2DM, BID, QHS) and varied phrasing ("BP 142/88" vs "blood pressure was 142 over 88").
- **Clinician-friendly review app.** The note with every extracted item highlighted at its source, a chart
  summary (problem list, current medications with dose and frequency, vitals and labs), an accuracy check that
  shows exactly which traps a method fell for, and the downloadable FHIR Bundle.

## Results

Two benchmark sets, both fully synthetic:

- **Standard** (200 notes, 2,768 gold facts, 759 traps): negation, family history, discontinued medications,
  abbreviations, varied phrasing.
- **Hard** (100 notes, 1,353 gold facts, 681 traps): everything above, plus brand names, dose changes, planned
  medications, possible/suspected diagnoses, resolved conditions, repeated measurements and Fahrenheit temperatures.

The LLM was run on the notes the Gemini free tier allowed (about 20 requests per day): 20 standard and 18 hard
notes, **498 gold facts and 196 traps** in total. The baseline is scored on exactly the same notes.

| Set (notes) | Method | Overall F1 | Dose acc. | Value acc. | False positives | Ungrounded removed |
|---|---|---|---|---|---|---|
| Standard (20)¹ | Rule-based baseline | 0.860 | 1.000 | 1.000 | 25 | — |
| Standard (20)¹ | Gemini 3.6 Flash + grounding | **1.000** | 1.000 | 1.000 | **0** | 0 |
| Hard (18) | Rule-based baseline | 0.819 | 0.673 | 0.850 | 51 | — |
| Hard (18) | Gemini 3.6 Flash, raw | **1.000** | 1.000 | 1.000 | **0** | — |
| Hard (18) | Gemini 3.6 Flash + grounding | **1.000** | 1.000 | 1.000 | **0** | 0 |

¹ Pilot run with the first prompt version (before hard-set rules were added).

Full-set baseline: 0.871 F1 (standard, 200 notes) and 0.835 F1 (hard, 100 notes); see `results/summary.md`.

![Results](docs/images/results.png)

**What the results show**

- **The LLM handled every trap.** Gemini 3.6 Flash extracted all 498 facts correctly with no false positives,
  including dose changes, planned medications, uncertain diagnoses and repeated measurements.
- **The rule-based baseline was fooled 76 times on the same notes**, by exactly the context it cannot model:
  planned medications, family history, resolved conditions, uncertain diagnoses and stopped medications. On the hard
  notes it read the old dose in "reduced from 100 mcg to 75 mcg" and missed brand names (dose accuracy 0.673).
- **Grounding verified all 498 values against the note, and none needed removing.** The value of grounding here is
  not a higher score but a guarantee: every value in the FHIR record is proven to come from the note, instead of
  trusting that the model was right.

## Quick start

```bash
pip install -r requirements.txt
python scripts/generate_data.py --n 200 --seed 7               # standard set
python scripts/generate_data.py --hard --n 100 --seed 11       # hard set
python scripts/run_benchmark.py --methods baseline              # score the baseline

# free key from Google AI Studio; on Windows PowerShell: $env:GEMINI_API_KEY="..."
export GEMINI_API_KEY=...
python scripts/run_benchmark.py --methods baseline llm --data data/notes_hard.jsonl --out results/hard --delay 5
python scripts/run_benchmark.py --methods baseline llm --limit 100 --delay 5
python scripts/summarize.py                                     # one table across sets and models

streamlit run app.py                                    # demo
pytest -q                                               # tests
```

LLM responses are cached in `data/llm_cache/`, so reruns are free and results are reproducible. Rate-limit errors
are retried with backoff; if the daily quota runs out, rerun the same command later and it continues where it
stopped. Default model: `gemini-3.6-flash` (override with `--model` or `CHARTTRACE_MODEL`).

## How it works

```
synthetic note ──► extractor (baseline | LLM) ──► grounding check ──► FHIR R4 Bundle ──► validation
      │                                                  │
      └── gold facts + spans + traps ──► evaluation ◄────┘   (P/R/F1, attribute accuracy, grounding, error causes)
```

| File | Purpose |
|---|---|
| `charttrace/vocab.py` | Concept vocabulary with SNOMED, ICD-10, RxNorm, LOINC and UCUM codes |
| `charttrace/synth.py` | Synthetic note generator with gold spans and traps (standard and hard sets) |
| `charttrace/baseline.py` | Rule-based extractor (dictionary + NegEx-style negation + regex) |
| `charttrace/llm_extract.py` | Closed-vocabulary LLM extractor with deterministic evidence grounding |
| `charttrace/fhir_export.py` | FHIR R4 Bundle builder with source-span provenance, plus validation |
| `charttrace/evaluate.py` | Metrics and false-positive analysis by trap type |
| `app.py` | Streamlit review interface |
| `scripts/summarize.py` | Combines all results into `results/summary.md` |

## Limitations

- The LLM sample is small (38 notes) because of free-tier quotas; a perfect score on 38 synthetic notes does not
  mean the model never errs on real clinical text.
- Grounding catches **fabricated** values (evidence not in the note). It does not catch a **reasoning** error where
  the quote is real but misread, such as recording a planned medication as current. That is what the trap
  benchmark measures.
- Notes are template-generated, so they are cleaner and more regular than real clinical text. Results show relative
  behaviour of methods, not real-world accuracy.
- The vocabulary is closed (10 conditions, 11 medications, 9 observations); unseen concepts are ignored.
- Not a medical device, and not for use with real patient data.

## Next steps

Evaluate on de-identified real notes under appropriate access; open vocabulary via terminology services; add
temporal reasoning (onset dates, medication changes) for longitudinal patient records.

## Built with

Python, Streamlit, pandas, [fhir.resources](https://github.com/nazrulworld/fhir.resources), Google Gemini API
(`google-genai`, Gemini 3.6 Flash), pytest. AI coding assistance (Claude) was used during development.
