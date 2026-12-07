# Problem Statement

## Context

A clinic note is where a clinician records what actually happened: the patient's conditions, what they take, what
was measured and what was decided. It is written for people, in free text, full of abbreviations, negations and
references to other people. Almost everything that depends on patient data — care coordination between providers,
decision support, population health, research — needs that information in a **structured, standard format**. In
modern health systems that format is **HL7 FHIR**.

Turning notes into FHIR is still largely manual. Large language models can now do much of this work, which makes
them an obvious tool for the job. But they bring a new problem with them.

## The problem

**LLM extraction is fluent but unverifiable.** A model can return a perfectly formatted FHIR record that contains:

1. **Fabricated facts** — a diagnosis or dose that appears nowhere in the note.
2. **Negation errors** — "No history of asthma" recorded as asthma.
3. **Experiencer errors** — "Mother had heart failure" recorded as the patient's heart failure.
4. **Temporal errors** — "Previously on amlodipine, stopped due to ankle oedema" recorded as a current medication.

Each of these looks exactly like a correct record. Once it enters a structured system it is copied, aggregated and
acted on, and nobody can tell where it came from. In healthcare, a value that cannot be traced to its source is a
safety risk, not a convenience.

Existing approaches fall short in complementary ways:

| Approach | Strength | Weakness |
|---|---|---|
| Rule-based NLP (dictionaries, NegEx, regex) | Transparent, every match has a location | Brittle with varied phrasing; cannot tell *who* or *when* a fact refers to |
| Plain LLM extraction | Handles varied language and context | No evidence trail; hallucinations look identical to correct output |
| Manual abstraction | Accurate | Slow and expensive; does not scale |

There is also no easy way for a student, researcher or developer to **measure** how often an extractor falls into
these traps, because real annotated clinical notes are scarce and access-restricted.

## Who is affected

- **Clinicians and health-data teams** who need structured records they can trust without re-reading every note.
- **Developers of health AI tools** who need to show their extraction is safe before it touches real data.
- **Patients**, whose care increasingly depends on what is in the structured record.

## Our solution: ChartTrace

ChartTrace makes clinical extraction **auditable by design**:

- **Every value has a source.** The extractor must quote its evidence verbatim. ChartTrace locates that quote in
  the note itself and never trusts model-reported positions. If the quote cannot be found, the value is flagged as a
  likely fabrication and excluded from the record.
- **Standards-based output.** Results are a validated FHIR R4 Bundle coded in SNOMED CT, ICD-10-CM, RxNorm, LOINC and
  UCUM, and every resource carries a link back to its evidence span.
- **A benchmark with traps.** A synthetic note generator produces notes with known correct answers, their exact
  positions, and deliberate traps (negation, family history, discontinued medications, abbreviations, varied
  phrasing). Any extractor can be scored on it.
- **A review interface** that shows the note, the highlighted evidence and the resulting FHIR record side by side.

## Objectives

1. Extract conditions, current medications (with dose and frequency) and vital signs/labs into FHIR R4.
2. Guarantee that every value in the output is traceable to an exact span of the source note.
3. Quantify how a rule-based baseline and an LLM extractor perform on each trap type.
4. Present the result in a form a clinician or reviewer can verify in seconds.

## Success criteria

| Measure | Target |
|---|---|
| FHIR validity | 100% of output Bundles pass R4 validation |
| Traceability | 100% of values in the output Bundle link to a verified evidence span |
| Accuracy | LLM + grounding beats the rule-based baseline on overall F1 (baseline: 0.871) |
| Trap robustness | Fewer false positives from family history and discontinued medications than the baseline (baseline: 129 and 102) |
| Usability | A reviewer can confirm any extracted value from the demo in one click |

## Scope

**In scope:** single outpatient notes in English; a closed vocabulary of 10 conditions, 11 medications and 9
observations; synthetic data only.

**Out of scope:** real patient data, diagnosis or treatment recommendations, open-vocabulary coding, timelines across
multiple encounters.

## Ethics and constraints

- All patients and notes are synthetic. No real or de-identified patient data is used.
- ChartTrace is a research and demonstration tool, not a medical device.
- Template-generated notes are cleaner than real ones, so results compare methods against each other rather than
  predicting real-world accuracy.
