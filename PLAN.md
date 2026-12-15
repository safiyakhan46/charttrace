# GenHacks build plan (target: submit this week)

Official deadline: 26 Dec 2026, 5:00 PM ET (01:00 Sun 27 Dec, Riyadh time).

| Date | Task | Time |
|---|---|---|
| Mon 7 Dec ✅ | Gemini key set up; 20-note test run: Gemini scored 1.000 on standard notes, so a hard set was added. | — |
| Tue 15 Dec ✅ | Hard-set run: 18 notes before the daily free quota ran out. Gemini 1.000 F1; baseline 0.819 on the same notes. README, Devpost page, video script, LinkedIn post and deployment guide written (`drafts/`). | — |
| Next | Commit + push, deploy (`drafts/DEPLOY.md`). | 30 min |
| Next | Record video from `drafts/VIDEO_SCRIPT.md`, upload, fill links in `drafts/DEVPOST.md`, submit. | 2 h |
| Optional | Each day after 11:00 Riyadh, rerun the hard-set command to add ~20 notes, then `summarize.py`. | 15 min/day |
| Sat 26 Dec, 5 PM ET (Sun 27 Dec, 01:00 Riyadh) | Official deadline. | — |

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
