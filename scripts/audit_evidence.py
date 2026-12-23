"""Offline only. Evaluate evidence and synthetic fusion without changing live weights."""
import hashlib
import json
from collections import Counter
from functools import lru_cache

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from engine import service
from engine.export import export_csv, export_geojson, export_json, export_pdf


@lru_cache(None)
def fingerprint(path):
    return hashlib.sha256((service.ROOT / path).read_bytes()).digest()


def main():
    labelled = []
    methods = Counter()
    for sid in service.SCENARIOS:
        rows, metrics = service.run_scenario(sid, ":memory:")
        assert len(json.loads(export_json(rows, sid, metrics))["locations"]) == len(rows)
        assert len(json.loads(export_geojson(rows))["features"]) == len(rows)
        assert export_csv(rows).startswith(b"\xef\xbb\xbf")
        pdf = export_pdf(rows, sid, metrics)
        assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
        for r in rows:
            methods.update([r["image_method"], r["text_method"]])
            if r["priority_score"] is not None:
                assert np.isclose(sum(r[k + "_contribution"] or 0 for k in ("image", "text")), r["priority_score"])
        print(sid, "n/paired/conflicts/reviews", len(rows), sum("clip_delta" in r for r in rows),
              sum(r["conflict"] for r in rows), sum(r["review_required"] for r in rows), flush=True)
        if sid in service.DEMO:
            print({k: rows[0].get(k) for k in ("image_score","text_score","priority_score","clip_delta","refit_p10","refit_p90","explanation")})
        if not metrics or sid in service.DEMO:
            continue
        archive = sid in service.ARCHIVE
        refs = json.loads((service.SAMPLES / ("references.json" if archive else "local_references.json")).read_text())[sid]
        for r in rows:
            if r["location"] not in refs or "clip_delta" not in r:
                continue
            target = refs[r["location"]]
            r["label"] = int(target >= 60 if archive else target)
            r["pair"] = (fingerprint(r["before_image_path"]), fingerprint(r["image_path"]))
            labelled.append(r)
    print(methods)
    if not labelled:
        return
    columns = ["image_score", "text_score", "clip_delta"]
    def features(rows):
        return [[r[key] for key in columns] for r in rows]
    pooled = []
    print("scenario train test positives image text policy learned")
    for sid in sorted({r["scenario_id"] for r in labelled}):
        test = [r for r in labelled if r["scenario_id"] == sid]
        pairs = {r["pair"] for r in test}
        texts = {r["report"].casefold().strip() for r in test}
        train = [r for r in labelled if r["scenario_id"] != sid and r["pair"] not in pairs
                 and r["report"].casefold().strip() not in texts]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.5, random_state=17))
        model.fit(features(train), [r["label"] for r in train])
        batch = np.array([[r["label"], r["image_score"] >= 60, r["text_score"] >= 60,
                           r["priority_score"] >= 60, pred] for r, pred in zip(test, model.predict(features(test)))])
        pooled.extend(batch)
        print(sid, len(train), len(test), int(batch[:, 0].sum()), *scores(batch))


    print("pooled", len(pooled), *scores(np.array(pooled)))


def scores(batch):
    return [round(f1_score(batch[:, 0], col, zero_division=0), 4) for col in batch.T[1:]]


if __name__ == "__main__":
    main()


