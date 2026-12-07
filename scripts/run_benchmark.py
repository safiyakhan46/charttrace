"""Run extractors and score them.

  python scripts/run_benchmark.py --methods baseline
  python scripts/run_benchmark.py --methods baseline llm --provider gemini --limit 50
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from charttrace import baseline, llm_extract  # noqa: E402
from charttrace.evaluate import evaluate, to_markdown  # noqa: E402
from charttrace.fhir_export import facts_to_bundle, validate_bundle  # noqa: E402
from charttrace.synth import load_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/notes.jsonl")
ap.add_argument("--methods", nargs="+", default=["baseline"], choices=["baseline", "llm"])
ap.add_argument("--provider", default=None)
ap.add_argument("--model", default=None)
ap.add_argument("--limit", type=int, default=None, help="score only the first N notes")
ap.add_argument("--out", default="results")
ap.add_argument("--delay", type=float, default=0.0, help="seconds to wait between uncached LLM calls (free tier)")
a = ap.parse_args()

records = load_jsonl(a.data)[: a.limit]
out = Path(a.out)
out.mkdir(exist_ok=True)
all_results = {}
for method in a.methods:
    preds, invalid, failed = {}, 0, []
    for i, r in enumerate(records, 1):
        if method == "baseline":
            p = baseline.extract(r["text"])
        else:
            was_cached = llm_extract.cache_path(r["note_id"], a.provider, a.model).exists()
            try:
                p = llm_extract.extract(r["text"], r["note_id"], a.provider, a.model)
            except Exception as exc:  # keep going; cached notes are never lost
                failed.append(r["note_id"])
                print(f"\n  {r['note_id']} failed: {str(exc)[:200]}")
                if len(failed) >= 5 and len(failed) == i:
                    sys.exit("First 5 notes all failed: check GEMINI_API_KEY and the model name, then rerun.")
                continue
            print(f"\r  llm {i}/{len(records)}", end="", flush=True)
            if a.delay and not was_cached:
                time.sleep(a.delay)
        preds[r["note_id"]] = p
        ok, _ = validate_bundle(facts_to_bundle([f for f in p if f.get("grounded", True)], r["note_id"]))
        invalid += not ok
    print()
    if failed:
        print(f"  {len(failed)} notes failed (likely daily quota). Rerun the same command later; "
              f"finished notes come from the cache. Scoring only the {len(preds)} completed notes.")
    scored = [r for r in records if r["note_id"] in preds]
    (out / f"predictions_{method}.json").write_text(json.dumps(preds, indent=1))
    variants = {"baseline": preds} if method == "baseline" else {
        "llm_raw": preds,
        "llm_grounded": {k: [f for f in v if f.get("grounded", True)] for k, v in preds.items()},
    }
    labels = {"baseline": "Rule-based baseline", "llm_raw": f"LLM, raw ({a.provider or 'gemini'})",
              "llm_grounded": f"LLM + grounding ({a.provider or 'gemini'})"}
    for key, vp in variants.items():
        res = evaluate(scored, vp)
        res["invalid_fhir_bundles"] = invalid
        if key == "llm_grounded":
            res["ungrounded_items_removed"] = sum(1 for v in preds.values() for f in v if not f.get("grounded", True))
        all_results[labels[key]] = res
        (out / f"metrics_{key}.json").write_text(json.dumps(res, indent=1))
        extra = f" | ungrounded removed: {res['ungrounded_items_removed']}" if key == "llm_grounded" else ""
        print(f"{labels[key]}: overall F1 {res['overall']['f1']:.3f} | invalid FHIR bundles: {invalid}{extra}")

md = to_markdown(all_results)
(out / "results.md").write_text(md)
print("\n" + md)
