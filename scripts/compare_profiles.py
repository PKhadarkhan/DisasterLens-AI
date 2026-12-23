"""Offline, same scenarios and decision policy. Run once per profile in a fresh process."""
import json
from collections import Counter
from time import perf_counter
from sklearn.metrics import precision_recall_fscore_support
from engine import service
from engine.encoders import advanced
from engine.export import export_csv, export_json, export_pdf, export_geojson


def benchmark(use_new):
    advanced.set(use_new)
    methods = Counter()
    labelled = {}
    start = perf_counter()
    for sid in service.SCENARIOS:
        t = perf_counter()
        rows, metrics = service.run_scenario(sid, ":memory:")
        print(sid, len(rows), round(perf_counter()-t, 2), "seconds", sum(r["conflict"] for r in rows),
              "conflicts", sum(r["review_required"] for r in rows), "reviews", flush=True)
        for r in rows:
            methods.update((r["image_method"], r["text_method"]))
            if r["priority_score"] is not None:
                assert abs(sum(r[k+"_contribution"] or 0 for k in ("image","text")) - r["priority_score"]) < 1e-6
        if sid in service.DEMO:
            demo = rows
            print("demo", [(r["location"],round(r["priority_score"],2)) for r in rows])
        if metrics and sid not in service.DEMO:
            archive = sid in service.ARCHIVE
            path = service.SAMPLES / ("references.json" if archive else "local_references.json")
            refs = json.loads(path.read_text(encoding="utf8"))[sid]
            for r in rows:
                if r["location"] in refs and r["image_score"] is not None and r["text_score"] is not None:
                    ref = refs[r["location"]]
                    labelled[sid+"|"+r["location"]] = [int(ref >= 60 if archive else ref)] + [
                        int(r[k+"_score"] >= 60) for k in ("image","text","priority")]
    print("total time incl model loading", round(perf_counter()-start,2), "s", methods, flush=True)
    assert export_csv(demo) and export_pdf(demo,"demo").startswith(b"%PDF")
    assert len(json.loads(export_json(demo,"demo"))["locations"]) == len(json.loads(export_geojson(demo))["features"]) == 5
    print("complete", len(labelled))
    labels, *preds = zip(*labelled.values())
    for method, pred in zip(("image","text","fusion"),preds):
        print(method, "P/R/F1", precision_recall_fscore_support(labels,pred,average="binary",zero_division=0)[:3])
    return labelled


def matched_profiles():
    original, candidate = benchmark(False), benchmark(True)
    common = sorted(original.keys() & candidate.keys())
    print("Matched", len(common), "excluded from comparison", sorted(original.keys() ^ candidate.keys()))
    for profile, data in (("original", original), ("advanced", candidate)):
        labels, *preds = zip(*(data[k] for k in common))
        for method, pred in zip(("image", "text", "fusion"), preds):
            print(profile, method, "matched P/R/F1",
                  precision_recall_fscore_support(labels, pred, average="binary", zero_division=0)[:3])


if __name__ == "__main__":
    import sys
    if "--matched" in sys.argv:
        matched_profiles()
    else:
        benchmark("--advanced" in sys.argv)

