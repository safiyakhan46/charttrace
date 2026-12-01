"""Run extractors and score them.

  python scripts/run_benchmark.py --methods baseline
  python scripts/run_benchmark.py --methods baseline llm --provider gemini --limit 50
"""
import argparse
import json
import sys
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
a = ap.parse_args()

records = load_jsonl(a.data)[: a.limit]
out = Path(a.out)
out.mkdir(exist_ok=True)
all_results = {}
for method in a.methods:
    preds, invalid = {}, 0
    for i, r in enumerate(records, 1):
        if method == "baseline":
            p = baseline.extract(r["text"])
        else:
            p = llm_extract.extract(r["text"], r["note_id"], a.provider, a.model)
            print(f"\r  llm {i}/{len(records)}", end="", flush=True)
        preds[r["note_id"]] = p
        ok, _ = validate_bundle(facts_to_bundle([f for f in p if f.get("grounded", True)], r["note_id"]))
        invalid += not ok
    print()
    res = evaluate(records, preds)
    res["invalid_fhir_bundles"] = invalid
    name = method if method == "baseline" else f"llm ({a.provider or 'gemini'})"
    all_results[name] = res
    (out / f"predictions_{method}.json").write_text(json.dumps(preds, indent=1))
    (out / f"metrics_{method}.json").write_text(json.dumps(res, indent=1))
    print(f"{name}: overall F1 {res['overall']['f1']:.3f} | invalid FHIR bundles: {invalid}")

md = to_markdown(all_results)
(out / "results.md").write_text(md)
print("\n" + md)
