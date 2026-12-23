"""Measure the dashboard pipeline. No training, external requests or production DB writes."""
import json
from collections import Counter
from engine.service import run_scenario, SCENARIOS


def evaluate_all():
    results, counts, methods = {}, {}, Counter()
    for sid in SCENARIOS:
        rows, m = run_scenario(sid, ":memory:")
        for r in rows:
            methods.update([r["image_method"], r["text_method"]])
        results[sid] = {"locations": len(rows), "conflicts":sum(r["conflict"] for r in rows),
                        "evaluation":m}
        if m:
            errors = []
            for row in rows:
                ref = m["matched_labels"].get(row["location"])
                if ref is None or (row["priority_score"] >= m["threshold"]) == ref:
                    continue
                errors.append({"location":row["location"], "outcome":"Miss" if ref else "False alarm",
                               **{k:row[k] for k in ("image_score","text_score","priority_score","confidence")}})
            results[sid]["errors"] = errors
            for method in ("image_only","text_only","fused"):
                counts.setdefault(method,Counter()).update({k:m[method][k] for k in ("tp","tn","fp","fn")})
    for stats in counts.values():
        tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
        stats.update(dict(precision=tp/(tp+fp) if tp+fp else None,
                          recall=tp/(tp+fn) if tp+fn else None,
                          f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None))
    return {"evaluation_kind":"demo", "is_verified_gt":False, "methods":methods, "pooled":counts, "scenarios":results}


if __name__ == "__main__":
    print(json.dumps(evaluate_all(),indent=2,allow_nan=False))
