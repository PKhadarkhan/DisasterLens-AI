"""Optional frozen encoders. Load local snapshots only, never fetch weights."""
import os
from contextvars import ContextVar
from functools import lru_cache

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression

VISION = "openai/clip-vit-base-patch32"
TEXT = "sentence-transformers/all-MiniLM-L6-v2"


DINO = "facebook/dinov2-base"
BGE = "BAAI/bge-base-en-v1.5"
advanced = ContextVar("advanced", default=False)


@lru_cache(maxsize=4)
def encoder(name):
    if os.getenv("DISASTERLENS_BASELINE") == "1":
        return None, "baseline mode"
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor
        model, processor = (CLIPModel, CLIPProcessor) if name == VISION else (AutoModel, AutoTokenizer)
        if name == DINO:
            processor = AutoImageProcessor
        return (torch, model.from_pretrained(name, local_files_only=True).eval(),
                processor.from_pretrained(name, local_files_only=True)), ""
    except Exception as exc:
        return None, type(exc).__name__


def embed(bundle, lines, name=TEXT):
    torch, model, tokenizer = bundle
    with torch.inference_mode():
        tokens = tokenizer(lines, padding=True, truncation=True, max_length=256, return_tensors="pt")
        mask = tokens.attention_mask.unsqueeze(-1)
        hidden = model(**tokens).last_hidden_state
        pooled = hidden[:, 0] if name == BGE else (hidden * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(pooled).numpy()


@lru_cache(maxsize=2)
def classifier(examples, name):
    vectors = embed(encoder(name)[0], [x for x, _ in examples], name)
    # BGE raw cosines have a high background. Use the training centroid only.
    center = vectors.mean(0) if name == BGE else None
    if center is not None:
        vectors = centered(vectors, center)
    head = LogisticRegression(C=32, random_state=17).fit(vectors, [y for _, y in examples])
    return head, vectors, center


def centered(vectors, center):
    diff = vectors - center
    return diff / np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-8)


@lru_cache(maxsize=2)
def resampled_heads(examples, name):
    """Sensitivity to the scripted training set, keeping both classes balanced."""
    _, vectors, _ = classifier(examples, name)
    labels = np.array([y for _, y in examples])
    groups = [np.flatnonzero(labels == c) for c in (0, 1)]
    rng = np.random.default_rng(17)
    heads = []
    for _ in range(32):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        fit = LogisticRegression(C=32, random_state=17).fit(vectors[idx], labels[idx])
        heads.append(np.r_[fit.coef_[0], fit.intercept_])
    return np.stack(heads)


def language(report, train, lexical, details=None):
    if not report or not report.strip():
        return None, 0., "No report."
    import re
    parts = re.split(r"\n+|(?<=[.!?])\s+", report.strip())
    lines = [" ".join(words[i:i+96]) for part in parts if (words := part.split())
             for i in range(0, len(words), 96)]
    truncated = len(lines) > 64
    lines = lines[:64]
    known = lexical[0].transform(lines).getnnz(axis=1) > 0
    base = lexical.predict_proba(lines)[:, 1]
    for name in ((BGE, TEXT) if advanced.get() else (TEXT,)):
        bundle, reason = encoder(name)
        if not bundle:
            continue
        method = "BGE Base" if name == BGE else "MiniLM"
        prefix = "BGE unavailable. " if advanced.get() and name == TEXT else ""
        try:
            examples = tuple((x, y) for y, group in train.items() for x in group)
            head, vectors, center = classifier(examples, name)
            features = embed(bundle, lines, name)
            if center is not None:
                features = centered(features, center)
            similarities = features @ vectors.T
            support = similarities.max(axis=1)
            semantic = head.predict_proba(features)[:, 1]
            scores = np.where(known, .7 * semantic + .3 * base, semantic)
            valid = support >= .28
            if not valid.any():
                return None, 0., f"{prefix}{method} abstained. No close scripted example."
            i = int(np.argmax(np.where(valid, scores, -1)))
            nearest = examples[int(similarities[i].argmax())][0]
            quality = float(np.clip(support[i] * 1.3, .2, 1))
            note = (f"{prefix}{method} {semantic[i]*100:.1f} pts, "
                    + (f"lexical {base[i]*100:.1f} pts (70/30 blend)" if known[i] else "semantic only")
                    + f". Nearest example “{nearest}” ({'centered ' if center is not None else ''}cosine {support[i]:.2f}).")
            logits = resampled_heads(examples, name) @ np.r_[features[i], 1.]
            estimates = 100 / (1 + np.exp(-logits))
            if known[i]:
                estimates = .7 * estimates + 30 * base[i]
            lo, hi = (float(v) for v in np.percentile(estimates, [10, 90]))
            note += f" Selected passage across 32 semantic refits (P10–P90) {lo:.1f}–{hi:.1f} pts."
            if details is not None:
                details.update(text_method=method + (" + lexical" if known[i] else ""),
                               passage=lines[i], refit_p10=lo, refit_p90=hi)
            if lo < 60 <= hi or lo < 80 <= hi:
                note += " Refit scores cross a high or urgent threshold."
                quality = min(quality, .55)
            if scores[valid].min() + .45 < scores[i]:
                quality = min(.45, quality)
                note += " Mixed urgency across passages."
            if not valid.all():
                note += f" {int((~valid).sum())} unsupported passages skipped."
                quality = min(.55, quality)
            return passage(lines[i], scores[i], quality, note, truncated)
        except Exception as exc:
            reason = type(exc).__name__
    note = f"TF-IDF fallback ({reason})."
    if not known.any():
        return None, 0., note + " No known terms."
    i = int(np.argmax(np.where(known, base, -1)))
    if details is not None:
        details.update(text_method="TF-IDF logistic regression", passage=lines[i])
    return passage(lines[i], base[i], .45, note, truncated)


def passage(line, score, quality, note, truncated):
    if truncated:
        note += " Limited to first 64 passages."
        quality = .25
    return float(score * 100), quality, f'{note} Highest scoring passage: “{line[:280]}”'


@lru_cache(maxsize=96)
def visual_features(rgb, name=VISION):
    torch, model, processor = encoder(name)[0]
    with torch.inference_mode():
        image = Image.frombytes("RGB", (224, 224), rgb)
        if name == DINO:
            pixels = processor(images=image, do_resize=False, do_center_crop=False, return_tensors="pt").pixel_values
            hidden = model(pixel_values=pixels).last_hidden_state[0]
            tokens = torch.nn.functional.normalize(hidden, dim=-1).numpy()
            return tokens, tokens[0]
        pixels = processor(images=image, return_tensors="pt").pixel_values
        output = model.vision_model(pixel_values=pixels)
        patches = torch.nn.functional.normalize(output.last_hidden_state[0], dim=-1)
        projected = torch.nn.functional.normalize(model.visual_projection(output.pooler_output), dim=-1)
        return patches.numpy(), projected[0].numpy()


def compare_passage(details):
    """Cosines in CLIP's joint projection space. Never treat similarity as geolocation."""
    pair = details.pop("_pair", None)
    passage_text = details.get("passage")
    if pair is None or not passage_text:
        return "No paired CLIP comparison."
    try:
        torch, model, processor = encoder(VISION)[0]
        with torch.inference_mode():
            ids = processor.tokenizer(passage_text, truncation=True, max_length=77, return_tensors="pt")
            pooled = model.text_model(**ids).pooler_output
            vector = torch.nn.functional.normalize(model.text_projection(pooled), dim=-1)[0].numpy()
            before, after = (float(np.clip(x @ vector, -1, 1)) for x in pair)
        details.update(clip_before=before, clip_after=after, clip_delta=after-before)
        return (f"CLIP passage cosine before {before:.4f}, after {after:.4f}, shift {after-before:+.4f}. "
                "Exploratory only. Cannot confirm timing, location or reported events.")
    except Exception as exc:
        return f"CLIP passage comparison unavailable ({type(exc).__name__})."


def visual(a, b, aligned, baseline, note, details=None):
    for name in ((DINO, VISION) if advanced.get() else (VISION,)):
        bundle, reason = encoder(name)
        if not bundle:
            continue
        try:
            images = [Image.fromarray(arr.astype("uint8")).resize((224, 224)).tobytes() for arr in (a, b)]
            (x, pre), (y, post) = [visual_features(rgb, name) for rgb in images]
            method = "DINOv2" if name == DINO else "CLIP"
            prefix = "DINOv2 unavailable. " if advanced.get() and name == VISION else ""
            if aligned:
                distance = np.clip(1 - (x[1:] * y[1:]).sum(axis=1), 0, 2)
                count = max(1, round(distance.size * .10))
                delta = float(np.sort(distance)[-count:].mean())
                label = f"{method} top {count} of {distance.size} patches"
            else:
                delta = float(np.clip(1 - pre @ post, 0, 2))
                label = f"{method} scene"
            if np.array_equal(a, b):
                delta = 0.
            if details is not None:
                details.update(image_method=label, feature_distance=delta)
                if name == VISION:
                    details["_pair"] = (pre, post)
                elif encoder(VISION)[0]:
                    # DINO and BGE have incompatible spaces. Only CLIP can supply this diagnostic.
                    try:
                        details["_pair"] = tuple(visual_features(rgb, VISION)[1] for rgb in images)
                    except Exception:
                        pass
                if aligned:
                    if delta == 0:
                        distance = np.zeros_like(distance)
                    details["patch_distances"] = distance.reshape(int(np.sqrt(distance.size)), -1).tolist()
            learned = float(np.clip(delta * 500, 0, 100))
            score = .65 * learned + .35 * baseline
            quality = (.85 if aligned else .48) * (1 - .6 * abs(learned - baseline)/100)
            return score, quality, (f"{prefix}{note} Mean cosine distance ({label}) {delta:.3f}. "
                                    f"Feature change {learned:.1f}, colour change {baseline:.1f} (65/35 blend).")
        except Exception as exc:
            reason = type(exc).__name__
    if details is not None:
        details["image_method"] = "colour only"
    return baseline, .42 if aligned else .25, f"{note} Colour-only fallback ({reason})."
