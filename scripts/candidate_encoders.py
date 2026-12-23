"""Opt-in offline evaluation adapters. No live model replacement or network calls."""
from functools import lru_cache


@lru_cache(maxsize=1)
def load_candidate(name):
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
    model_id, reader = {
        "vision": ("facebook/dinov2-base", AutoImageProcessor),
        "text": ("BAAI/bge-base-en-v1.5", AutoTokenizer),
    }[name]
    try:
        model = AutoModel.from_pretrained(model_id, local_files_only=True, use_safetensors=True)
        return torch, model.eval(), reader.from_pretrained(model_id, local_files_only=True)
    except OSError:
        return None


def compare_images(before, after):
    bundle = load_candidate("vision")
    if not bundle:
        return None
    torch, model, processor = bundle
    with torch.inference_mode():
        inputs = processor(images=[im.convert("RGB") for im in (before, after)], return_tensors="pt")
        tokens = model(**inputs).last_hidden_state[:, 1:]
        return (1 - torch.nn.functional.cosine_similarity(tokens[0], tokens[1], dim=-1)).clamp(0, 2).numpy()


def embed_reports(lines):
    bundle = load_candidate("text")
    if not bundle:
        return None
    torch, model, tokenizer = bundle
    with torch.inference_mode():
        inputs = tokenizer(lines, padding=True, truncation=True, max_length=512, return_tensors="pt")
        return torch.nn.functional.normalize(model(**inputs).last_hidden_state[:, 0], dim=-1).numpy()


if __name__ == "__main__":
    for candidate in ("vision", "text"):
        print(candidate, "available" if load_candidate(candidate) else "missing locally, retain current encoder")

