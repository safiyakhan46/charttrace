| Method | Condition F1 | Medication F1 | Observation F1 | Overall F1 | Dose acc. | Freq. acc. | Grounded |
|---|---|---|---|---|---|---|---|
| Rule-based baseline | 0.910 | 0.906 | 0.798 | 0.860 | 1.000 | 1.000 | 100.0% |
| LLM, raw (gemini) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 100.0% |
| LLM + grounding (gemini) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 100.0% |

False positives by cause:
- **Rule-based baseline**: discontinued_med: 13, family_history: 12
- **LLM, raw (gemini)**: none
- **LLM + grounding (gemini)**: none