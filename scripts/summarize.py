"""Combine every results/**/metrics_*.json into one table: python scripts/summarize.py"""
import json
from pathlib import Path

rows = []
for f in sorted(Path("results").rglob("metrics_*.json")):
    r = json.loads(f.read_text())
    if "method" not in r:
        continue
    bt, aa, fp = r["by_type"], r["attribute_accuracy"], r["false_positive_causes"]
    rows.append((r["dataset"], r["method"], r["n_notes"], bt["condition"]["f1"], bt["medication"]["f1"],
                 bt["observation"]["f1"], r["overall"]["f1"], aa.get("dose") or 0, aa.get("value") or 0,
                 sum(fp.values()), r.get("ungrounded_items_removed", "")))
rows.sort(key=lambda x: (x[0], x[1]))
lines = ["| Set | Method | Notes | Cond. F1 | Med. F1 | Obs. F1 | Overall F1 | Dose acc. | Value acc. | False pos. | Ungrounded removed |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
lines += [f"| {d} | {m} | {n} | {c:.3f} | {me:.3f} | {o:.3f} | {ov:.3f} | {da:.3f} | {va:.3f} | {fp} | {ug} |"
          for d, m, n, c, me, o, ov, da, va, fp, ug in rows]
md = "\n".join(lines)
Path("results/summary.md").write_text(md + "\n")
print(md)
