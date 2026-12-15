"""Generate the synthetic benchmark.

  python scripts/generate_data.py --n 200 --seed 7            # standard set
  python scripts/generate_data.py --hard --n 100 --seed 11    # hard set
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from charttrace.synth import generate_corpus, save_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", default=None)
ap.add_argument("--hard", action="store_true", help="add LLM-level traps (brand names, dose changes, plans...)")
a = ap.parse_args()
out = a.out or ("data/notes_hard.jsonl" if a.hard else "data/notes.jsonl")
records = generate_corpus(a.n, a.seed, hard=a.hard)
save_jsonl(records, out)
n_facts = sum(len(r["facts"]) for r in records)
n_traps = sum(len(r["distractors"]) for r in records)
print(f"Wrote {len(records)} notes, {n_facts} gold facts, {n_traps} traps -> {out}")
