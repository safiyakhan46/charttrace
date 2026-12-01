# GenHacks build plan (target: submit by Sun 13 Dec, buffer to Tue 15 Dec)

Official deadline: 26 Dec 2026, 5:00 PM ET (01:00 Sun 27 Dec, Riyadh time).

| Date | Task | Time |
|---|---|---|
| Tue 1 / Wed 2 Dec | Create public GitHub repo `charttrace`, push this starter as the first commit. Nothing else; focus on KAUST. | 15 min |
| Thu 3 – Fri 4 Dec | IELTS. No project work. | — |
| Sat 5 Dec | Free Gemini API key (Google AI Studio). Run `run_benchmark.py --methods baseline llm --limit 20`, check outputs, fix prompt if needed. Commit. | 3 h |
| Sun 6 Dec | Run the LLM on all 200 notes (split across days if rate-limited; cache keeps progress). Fill in the results table. Commit. | 3 h |
| Mon 7 – Wed 9 Dec | Evenings: error analysis (which traps fool the LLM?), add 1–2 findings to README. Commit each evening. | 1 h/day |
| Thu 10 Dec | Deploy the app (Deployxa for the bonus prize if it supports Streamlit; otherwise Streamlit Community Cloud). Commit `results/` so the demo works without an API key. | 1–2 h |
| Fri 11 Dec | Write Devpost page (sections below), save as draft. Script the video. | 2 h |
| Sat 12 Dec | Record + upload video (YouTube, unlisted is fine, embedding ON). | 2 h |
| Sun 13 Dec | Final check, submit. Post on LinkedIn, add to portfolio site. | 1 h |
| Mon 14 – Tue 15 Dec | Buffer only. | — |

## Devpost page sections
Inspiration · What it does · How we built it · Challenges · Accomplishments · What we learned · What's next ·
Built with (list every library, API and AI tool, as the rules require). Track: **Healthcare & Environmental**.

## Video (≤ 3 min)
1. 0:00–0:20 Problem: notes are unstructured; LLMs extract but hallucinate and miss negation/family history.
2. 0:20–1:50 Live demo: benchmark note with traps highlighted → extracted facts with evidence → valid FHIR Bundle;
   paste a tricky note ("mother had diabetes", "stopped amlodipine") and show it is handled.
3. 1:50–2:30 Results table: baseline vs LLM, false positives by trap type, grounding rate.
4. 2:30–3:00 Limitations (synthetic data, closed vocabulary) and next steps.

## Rules to keep in mind
- Commit little and often; judges score how much was built during the hackathon.
- Synthetic data only. No code from earlier repos (readmission-api, MOSAIC, mosaic-link, RAG study).
- No Alfaisal or internship material.
