"""Small offline models for simulated inputs. No reference labels are read here."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from engine.encoders import compare_passage, language, visual

ROOT = Path(__file__).resolve().parents[1]
# Original synthetic training phrases, separate from the assessment reports.
TRAIN = {
    0: [
        "normal traffic intact buildings open street", "dry safe no flooding",
        "no injuries no evacuation needed", "minor litter clear road open",
        "no one trapped all safe", "no damage intact route",
        "no structural damage normal access", "undamaged dry roads traffic normal",
        "water receded crossing clear", "limited pooling vehicles can pass",
        "several branches on shoulder lane open", "loose stones open lanes",
        "minor roof damage partial access", "no collapse no casualties",
        "normal operations resumed fully functional", "all approaches clear safe passage"
    ],
    1: [
        "urgent rescue people trapped under collapsed structure", "exit blocked people trapped",
        "families stranded rooftop evacuation rescue", "main bridge collapsed access blocked",
        "homes flooded water entered buildings", "injured workers trapped urgent medical help",
        "landslide cut off residents", "major flooding submerged road",
        "severe roof collapse debris blocks road", "heavy flooding evacuation needed",
        "surge chest deep water rescue", "urgent medical sos emergency",
        "families cut off by debris", "road flooded buses stranded",
        "rockfall blocked passage", "concrete walls collapsed people trapped inside"
    ]
}


@lru_cache(maxsize=1)
def text_model():
    examples = [(line, target) for target, lines in TRAIN.items() for line in lines]
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words=None),
                         LogisticRegression(C=24, random_state=17)).fit(
                             [x for x, _ in examples], [y for _, y in examples])


def report_evidence(report, details=None):
    return language(report, TRAIN, text_model(), details)


def report_score(report):
    return report_evidence(report)[0]


def pixels(path):
    if hasattr(path, "read"):
        path.seek(0)
        with Image.open(path) as im:
            if im.width * im.height > 4000000:
                raise ValueError("Image too large")
            return np.asarray(im.convert("RGB"), dtype=np.int16)
    file = (ROOT / path).resolve()
    if not file.is_relative_to(ROOT):
        raise ValueError("Image outside project")
    with Image.open(file) as im:
        im.thumbnail((1600,1600))
        return np.asarray(im.convert("RGB"), dtype=np.int16)


def image_score(before, after, aligned):
    score, _, note = image_evidence(before, after, aligned)
    return score, note


def image_evidence(before, after, aligned, details=None):
    if not before or not after:
        return None, 0., "Missing image pair."
    try:
        a, b = pixels(before), pixels(after)
    except (OSError, ValueError):
        return None, 0., "Unreadable image pair."
    return array_evidence(a, b, aligned, details)


def array_evidence(a, b, aligned, details=None):
    a, b = a.astype(np.int16), b.astype(np.int16)
    if a.shape != b.shape or min(a.shape[:2]) < 32:
        return None, 0., "Image dimensions unsuitable."
    if any(np.mean((x.min(2) > 190) & (np.ptp(x, axis=2) < 20)) > .35 for x in (a, b)):
        return None, 0., "Bright haze obscures the scene. Image excluded."
    if aligned:
        change = float((np.abs(a-b).mean(2) > 35).mean())
        return visual(a, b, aligned, min(100., change * 1500), f"{change:.1%} of aligned pixels changed.", details)
    def histogram(arr):
        bins = (arr[:,:,0] // 32)*64 + (arr[:,:,1] // 32)*8 + arr[:,:,2] // 32
        return np.bincount(bins.ravel(), minlength=512) / bins.size
    distance = float(np.abs(histogram(a)-histogram(b)).sum() / 2)
    return visual(a, b, aligned, min(100., distance * 225), f"Unaligned colour distance {distance:.1%}.", details)


def fuse(image, text, iq=1., tq=1.):
    both = image is not None and text is not None
    gap = abs(image-text) if both else None
    conflict = both and gap >= 35
    urgent = text is not None and text >= 80
    # Quality-weighted late fusion. Quality is a policy prior, not fitted accuracy.
    iw = iq / (iq + tq) if both else float(image is not None)
    tw = 1 - iw if both else float(text is not None)
    left, right = (image*iw, text*tw) if both else (image, text)
    total = left + right if both else image if image is not None else text
    category = "Unassessed" if total is None else next(
        label for cutoff, label in [(80,"Critical"),(60,"High"),(35,"Moderate"),(0,"Low")]
        if total >= cutoff)
    confidence = (100-gap) * min(iq, tq) if both else 40 if total is not None else 0
    if total is None:
        reason = "No usable evidence. Conditions unknown."
    elif not both:
        reason = "One usable input supplies all points. Verify the missing source."
    else:
        reason = f"Image and report differ by {gap:.1f} points."
    if conflict:
        reason += " Conflicting evidence requires a manual check."
    if urgent:
        reason += " Confirm the urgent report independently."
    weak = both and min(iq, tq) < .6
    if weak:
        reason += " Weak support. Check source quality."
    reason += (f" Image/text weights {iw:.1%}/{tw:.1%}, points {left or 0:.1f}/{right or 0:.1f}."
               " Confidence is heuristic support, not accuracy. Change does not establish damage.")
    return dict(image_score=image, text_score=text, image_contribution=left,
                text_contribution=right, priority_score=total, priority=category,
                image_weight=iw, text_weight=tw, disagreement=gap,
                image_quality=iq if image is not None else None,
                text_quality=tq if text is not None else None,
                confidence=confidence, conflict=conflict, review_required=not both or urgent or conflict or weak,
                explanation=reason)


def analyze(case, aligned):
    details = {"image_method": "excluded or missing", "text_method": "abstained or missing"}
    image, iq, visual_note = image_evidence(case["before_image_path"], case["image_path"], aligned, details)
    text, tq, report_note = report_evidence(case["report"], details)
    cross_note = compare_passage(details)
    if case.get("shared_region") or case.get("scenario_id") == "pakistan_floods":
        iq = min(.25, iq)
        visual_note += " Shared regional imagery. No location-specific visual attribution."
    result = fuse(image, text, iq, tq)
    result.update(**details, image_evidence=visual_note, text_evidence=report_note,
                  explanation=" ".join((result["explanation"], visual_note, report_note, cross_note)))
    return result
