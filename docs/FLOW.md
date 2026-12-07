# Process Flows

Four flows describe how ChartTrace works: how one note becomes a FHIR record, how each extracted value is trusted or
rejected, how the benchmark is run, and what a reviewer does in the app.

## 1. End-to-end extraction flow

How a single note becomes a validated, traceable FHIR Bundle.

![Extraction sequence](images/extraction-sequence.png)

```mermaid
sequenceDiagram
    autonumber
    actor R as Reviewer
    participant App as Review app
    participant X as Extractor (LLM)
    participant C as Response cache
    participant LLM as LLM API
    participant G as Grounding
    participant F as FHIR export
    participant V as Validator

    R->>App: Select or paste a note
    App->>X: extract(note)
    X->>C: Cached response for this note?
    alt cached
        C-->>X: Raw JSON
    else not cached
        X->>LLM: Closed-vocabulary prompt (temperature 0)
        LLM-->>X: JSON facts + verbatim evidence quotes
        X->>C: Save raw response
    end
    X->>X: Map concept keys to codes, normalise dose / frequency / value
    X->>G: Facts with evidence quotes
    G->>G: Locate each quote in the note
    G-->>App: Facts with spans, grounded = true / false
    App->>F: Grounded facts only
    F->>V: FHIR R4 Bundle with source-span extensions
    V-->>App: Valid / error details
    App-->>R: Highlighted note + fact table + FHIR Bundle
```

## 2. Grounding decision flow

The rule every extracted value must pass before it can enter the record.

![Grounding decision](images/grounding-decision.png)

```mermaid
flowchart TD
    A["Extracted item from model"] --> B{"Concept key in<br/>vocabulary?"}
    B -- No --> X1["Discard<br/>(out of vocabulary)"]
    B -- Yes --> C{"Duplicate of a<br/>concept already kept?"}
    C -- Yes --> X2["Discard duplicate"]
    C -- No --> D["Map key → standard code<br/>(SNOMED / RxNorm / LOINC)"]
    D --> E{"Evidence quote found<br/>in the note?<br/>exact → case-insensitive<br/>→ whitespace-tolerant"}
    E -- No --> X3["Flag: ⚠️ not in note<br/>shown to reviewer,<br/>excluded from FHIR"]
    E -- Yes --> F["Attach character span<br/>grounded = true"]
    F --> G["Build FHIR resource<br/>+ source-span extension"]
    G --> H{"Passes FHIR R4<br/>validation?"}
    H -- No --> X4["Report validation error"]
    H -- Yes --> I["✅ Enters the FHIR Bundle"]
```

## 3. Benchmark flow

How extractors are compared on the same synthetic notes.

![Benchmark flow](images/benchmark-flow.png)

```mermaid
flowchart LR
    S["generate_data.py<br/>--n 200 --seed 7"] --> N[("notes.jsonl<br/>2,768 gold facts<br/>759 traps")]
    N --> B["Baseline<br/>extractor"]
    N --> L["LLM<br/>extractor"]
    B --> P1[("predictions_baseline.json")]
    L --> P2[("predictions_llm.json")]
    P1 & P2 --> E["evaluate.py"]
    N -. gold facts + trap spans .-> E
    E --> M1["Precision · Recall · F1<br/>per resource type"]
    E --> M2["Dose / frequency / value<br/>accuracy"]
    E --> M3["Grounding rate"]
    E --> M4["False positives<br/>by trap type"]
    M1 & M2 & M3 & M4 --> R[("results.md<br/>comparison table")]
```

**How scoring works**

- A prediction is correct when its code system and code match a gold fact in the same note.
- Dose, frequency and value are scored only on correct predictions, so attribute accuracy is not diluted by misses.
- A false positive whose span overlaps a trap is attributed to that trap (negation, family history, discontinued
  medication); anything else is labelled "other".

## 4. Reviewer flow in the app

![Reviewer flow](images/reviewer-flow.png)

```mermaid
flowchart TD
    A["Open ChartTrace"] --> B{"Note source"}
    B -- Benchmark note --> C["Pick a note number"]
    B -- Paste your own --> D["Paste a synthetic note"]
    C & D --> E{"Extractor"}
    E --> F["Rule-based baseline"]
    E --> G["LLM + grounding"]
    F & G --> H["Note with highlighted evidence<br/>yellow condition · blue medication<br/>green observation · red trap"]
    H --> I["Fact table: code, dose / value,<br/>evidence, grounded status"]
    I --> J{"Benchmark note?"}
    J -- Yes --> K["Correct / wrong / missed counts"]
    J -- No --> L
    K --> L["FHIR R4 Bundle:<br/>validation status, JSON view,<br/>download"]
```
