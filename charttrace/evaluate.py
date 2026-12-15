"""Field-level evaluation of extracted facts against gold labels.

Reports, per resource type and overall (micro-averaged):
  * precision / recall / F1 on concepts (matched by code system + code)
  * attribute accuracy on true positives (dose, frequency, value)
  * grounding rate: share of predictions whose evidence span really exists in the note
  * false positives broken down by the trap that caused them
"""
from __future__ import annotations

from collections import Counter, defaultdict

TYPES = ["condition", "medication", "observation"]


def _overlaps(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def is_grounded(pred: dict, text: str) -> bool:
    span, ev = pred.get("span"), pred.get("evidence")
    if not span or ev is None:
        return False
    s, e = span
    return 0 <= s < e <= len(text) and text[s:e].lower() == ev.lower()


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def evaluate(records: list[dict], predictions: dict[str, list[dict]]) -> dict:
    counts = {t: Counter() for t in TYPES}
    attr = defaultdict(Counter)  # attr[name]["correct"/"total"]
    grounded = Counter()
    fp_causes = Counter()
    errors = []

    for rec in records:
        text = rec["text"]
        gold = {(f["type"], f["code"]): f for f in rec["facts"]}
        preds = {}
        for p in predictions.get(rec["note_id"], []):
            preds.setdefault((p["type"], p["code"]), p)

        for p in preds.values():
            grounded["total"] += 1
            grounded["grounded"] += is_grounded(p, text)

        for k, p in preds.items():
            t = k[0]
            if k in gold:
                counts[t]["tp"] += 1
                g = gold[k]
                if t == "medication":
                    for a in ("dose", "frequency"):
                        attr[a]["total"] += 1
                        attr[a]["correct"] += (str(p.get(a) or "").lower().strip() == str(g[a]).lower())
                elif t == "observation":
                    attr["value"]["total"] += 1
                    try:
                        tol = 0.11 if g.get("key") == "temperature" else 0.011  # F->C rounding
                        attr["value"]["correct"] += abs(float(p.get("value")) - float(g["value"])) < tol
                    except (TypeError, ValueError):
                        pass
            else:
                counts[t]["fp"] += 1
                cause = "other"
                if p.get("span"):
                    for d in rec["distractors"]:
                        if _overlaps(p["span"], d["span"]):
                            cause = d["kind"]
                            break
                fp_causes[cause] += 1
                errors.append({"note_id": rec["note_id"], "error": "false_positive", "cause": cause,
                               "display": p.get("display"), "evidence": p.get("evidence")})
        for k, g in gold.items():
            if k not in preds:
                counts[k[0]]["fn"] += 1
                errors.append({"note_id": rec["note_id"], "error": "missed", "display": g["display"],
                               "evidence": text[g["spans"][0][0]:g["spans"][0][1]]})

    total = Counter()
    for c in counts.values():
        total.update(c)
    return {
        "n_notes": len(records),
        "by_type": {t: _prf(c["tp"], c["fp"], c["fn"]) for t, c in counts.items()},
        "overall": _prf(total["tp"], total["fp"], total["fn"]),
        "attribute_accuracy": {a: round(c["correct"] / c["total"], 4) if c["total"] else None
                               for a, c in attr.items()},
        "grounding_rate": round(grounded["grounded"] / grounded["total"], 4) if grounded["total"] else None,
        "false_positive_causes": dict(fp_causes),
        "errors": errors,
    }


def to_markdown(results: dict[str, dict]) -> str:
    """results: method name -> evaluate() output."""
    lines = ["| Method | Condition F1 | Medication F1 | Observation F1 | Overall F1 | Dose acc. | Freq. acc. | Grounded |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        bt, aa = r["by_type"], r["attribute_accuracy"]
        lines.append(f"| {name} | {bt['condition']['f1']:.3f} | {bt['medication']['f1']:.3f} | "
                     f"{bt['observation']['f1']:.3f} | {r['overall']['f1']:.3f} | "
                     f"{aa.get('dose') or 0:.3f} | {aa.get('frequency') or 0:.3f} | {r['grounding_rate'] or 0:.1%} |")
    lines.append("")
    lines.append("False positives by cause:")
    for name, r in results.items():
        lines.append(f"- **{name}**: " + (", ".join(f"{k}: {v}" for k, v in sorted(r["false_positive_causes"].items())) or "none"))
    return "\n".join(lines)
