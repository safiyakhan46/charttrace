| Method | Condition F1 | Medication F1 | Observation F1 | Overall F1 | Dose acc. | Freq. acc. | Grounded |
|---|---|---|---|---|---|---|---|
| Rule-based baseline | 0.814 | 0.838 | 0.848 | 0.835 | 0.606 | 0.782 | 100.0% |
| gemini-3.6-flash, raw | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 100.0% |
| gemini-3.6-flash + grounding | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 100.0% |
| Rule-based baseline (same 18 notes) | 0.778 | 0.840 | 0.834 | 0.819 | 0.673 | 0.855 | 100.0% |

False positives by cause:
- **Rule-based baseline**: discontinued_med: 50, family_history: 56, planned_med: 64, resolved_condition: 51, uncertain_condition: 48
- **gemini-3.6-flash, raw**: none
- **gemini-3.6-flash + grounding**: none
- **Rule-based baseline (same 18 notes)**: discontinued_med: 8, family_history: 11, planned_med: 11, resolved_condition: 11, uncertain_condition: 10