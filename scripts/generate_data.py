"""Generate the synthetic benchmark: python scripts/generate_data.py --n 200 --seed 7"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from charttrace.synth import generate_corpus, save_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", default="data/notes.jsonl")
a = ap.parse_args()
records = generate_corpus(a.n, a.seed)
save_jsonl(records, a.out)
n_facts = sum(len(r["facts"]) for r in records)
n_traps = sum(len(r["distractors"]) for r in records)
print(f"Wrote {len(records)} notes, {n_facts} gold facts, {n_traps} traps -> {a.out}")
