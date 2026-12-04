import os
from pathlib import Path

# Must be set before transformers/huggingface_hub are imported: they read these at import time.
MODEL_ID = "google/siglip-base-patch16-224"
HF_CACHE = Path(__file__).with_name(".hf-cache")
os.environ.setdefault("HF_HOME", str(HF_CACHE))
# Once the model is cached, go fully offline: otherwise every load makes HEAD requests to the Hub.
if any(HF_CACHE.glob(f"hub/models--{MODEL_ID.replace('/', '--')}/snapshots/*/config.json")):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from PIL import Image
from transformers import pipeline

from prefilter import Verdict, prefilter

_cuda = torch.cuda.is_available()
clf = pipeline(
    "zero-shot-image-classification",
    model=MODEL_ID,
    device=0 if _cuda else -1,
    dtype=torch.float16 if _cuda else torch.float32,  # fp16 halves VRAM and speeds up inference
)

BATCH_SIZE = 32  # GPU batch inside the pipeline
MODEL_INPUT_MAX = 448  # SigLIP resizes to 224 anyway; shrinking early saves RAM on huge photos
DETECT_LABELS = ["a screenshot of a phone or computer screen", "a photograph"]
SCREENSHOT_MIN_SCORE = 0.7


def _load(path):
    """Decode a small RGB copy; None if the file can't be read (caller reports it)."""
    try:
        with Image.open(path) as img:
            if img.format == "JPEG":
                img.draft("RGB", (MODEL_INPUT_MAX * 2, MODEL_INPUT_MAX * 2))  # cheap DCT-scaled decode
            img = img.convert("RGB")
            img.thumbnail((MODEL_INPUT_MAX, MODEL_INPUT_MAX))
            return img
    except Exception:  # noqa: BLE001 - Pillow plugins raise many types; one bad file must not stop a batch
        return None


def _run(paths, labels):
    """Batched pipeline call. Passing a list makes transformers batch internally and avoids its
    "use a dataset" GPU warning. Returns one result list per path, None where the file was unreadable."""
    images = [_load(p) for p in paths]
    ok = [i for i, im in enumerate(images) if im is not None]
    out = [None] * len(paths)
    if ok:
        results = clf([images[i] for i in ok], candidate_labels=labels, batch_size=BATCH_SIZE)
        if len(ok) == 1 and isinstance(results[0], dict):  # single-image calls aren't wrapped in a list
            results = [results]
        for i, r in zip(ok, results, strict=True):
            out[i] = r
    return out


def detect_batch(paths):
    """-> list of bool (is a screenshot) or None (unreadable), aligned with paths."""
    return [
        None if r is None else (r[0]["label"] == DETECT_LABELS[0] and r[0]["score"] > SCREENSHOT_MIN_SCORE)
        for r in _run(paths, DETECT_LABELS)
    ]


def categorize_batch(paths):
    """-> list of (category, score) or None (unreadable), aligned with paths."""
    inv = {v: k for k, v in CATS.items()}
    return [None if r is None else (inv[r[0]["label"]], r[0]["score"]) for r in _run(paths, list(CATS.values()))]


def classify(path):
    """-> "icon" | "screenshot" | "not_screenshot". Only icons skip categorize()."""
    path = Path(path)
    res = prefilter(path)  # cheap pass; the model only sees UNKNOWN
    if res.verdict is not Verdict.UNKNOWN:
        return res.verdict.value
    return "screenshot" if detect_batch([path])[0] else "not_screenshot"


def is_screenshot(path):
    return classify(path) == "screenshot"


CATS = {"conversation": "a screenshot of a chat conversation",
        "payment_transaction": "a screenshot of a UPI payment receipt",
        "social_post": "a screenshot of an instagram/facebook/whatsapp post",
        "document": "a screenshot of a document or bill",
        "person_image": "a screenshot of a person's or group of people's image"}  # extend


def categorize(path):
    return categorize_batch([Path(path)])[0]  # (label, score); score < 0.5 -> send to VLM
