"""Hidden-state vectors from a large vision-language model (mlx-vlm), for every input.

Each input goes through the model's own chat template, alone, with no question asked:
  - scan: the image (pooled over the image's tokens)
  - text: the sentence (pooled over the sentence's tokens)
Hidden states are captured at four depths (25/50/75/100% of the layers) and mean-pooled over those content tokens.

With "prompted" as a third argument, every input instead comes with the same instruction after it (INSTRUCTION below),
and the vector is the hidden state at the very last position, where the model is about to start its answer.
That asks the model to put what it took from the input into one place, the same way for image and text.

Needs an Apple Silicon Mac (MLX) with enough free memory for the model: about 24 GB for the 4-bit 27-31B models used here.
The model downloads from Hugging Face on first use. Install into its own environment:
    python3 -m venv .venv-vlm && .venv-vlm/bin/pip install -r scripts/vlm/requirements.txt

Usage, from the repository root:
    .venv-vlm/bin/python scripts/vlm/embed_vlm.py <hf-model-path> <out-key> [prompted] [measured]
Reads scripts/vlm/inputs.json and data/scans/NNN.png (both written by scripts/scene.py) and writes
data/embeddings_large/<out-key>__<perspective>.npz, which scripts/analyze.py picks up.
With "measured", uses the identical-data version instead: scripts/vlm/inputs_measured.json and data/measured/scans/
(written by scripts/scene_measured.py), and writes data/embeddings_measured/.
"""
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image
from mlx_vlm import load
from mlx_vlm.prompt_utils import apply_chat_template

path, key = sys.argv[1], sys.argv[2]
PROMPTED = "prompted" in sys.argv[3:]
MEASURED = "measured" in sys.argv[3:]
INSTRUCTION = "Describe the layout of this room."
ROOT = Path(__file__).resolve().parents[2]
inputs = json.loads((ROOT / "scripts" / "vlm" / ("inputs_measured.json" if MEASURED else "inputs.json")).read_text())
SCANS = ROOT / "data" / ("measured/scans" if MEASURED else "scans")
out_dir = ROOT / "data" / ("embeddings_measured" if MEASURED else "embeddings_large"); out_dir.mkdir(parents=True, exist_ok=True)

model, processor = load(path)
tok = getattr(processor, "tokenizer", processor)
layers = model.language_model.model.layers
depths = sorted({round(len(layers) * f) for f in (0.25, 0.5, 0.75, 1.0)})
CAPTURE = {}


class Tap:
    """Stands in for a decoder layer and records its output hidden state."""
    def __init__(self, inner, depth):
        self.__dict__.update(inner=inner, depth=depth)
    def __call__(self, *a, **k):
        out = self.inner(*a, **k)
        CAPTURE[self.depth] = out[0] if isinstance(out, tuple) else out
        return out
    def __getattr__(self, name):
        return getattr(self.inner, name)


for d in depths:
    layers[d - 1] = Tap(layers[d - 1], d)

image_token = getattr(processor, "image_token", None)
image_token_id = getattr(processor, "image_token_id", None) or tok.convert_tokens_to_ids(image_token)
MARK = "QQSPLITQQ"
text_tpl = apply_chat_template(processor, model.config, MARK, num_images=0)
prefix, suffix = text_tpl.split(MARK)
image_prompt = apply_chat_template(processor, model.config, INSTRUCTION if PROMPTED else "", num_images=1)
print(f"{key}: {len(layers)} layers, capturing {depths}; image token {image_token!r} id {image_token_id}; prompted={PROMPTED}")
print(f"  image prompt: {image_prompt!r}")


def run(input_ids, pool_mask, **kw):
    CAPTURE.clear()
    logits = model(mx.array(input_ids), **kw)
    mx.eval(logits, *CAPTURE.values())
    m = np.asarray(pool_mask, dtype=np.float32)[0][:, None]
    vecs = {f"L{d}": (np.asarray(CAPTURE[d][0].astype(mx.float32)) * m).sum(0) / m.sum() for d in depths}
    mx.clear_cache()
    return vecs


def embed_image(img):
    enc = processor(text=[image_prompt], images=[img], return_tensors="np")
    ids = enc["input_ids"]
    kw = {k: mx.array(v) for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
    if "attention_mask" in enc:
        kw["mask"] = mx.array(enc["attention_mask"])
    if PROMPTED:
        last = np.zeros_like(ids, dtype=bool); last[0, -1] = True
        return run(ids, last, **kw)
    return run(ids, ids == image_token_id, **kw)


def embed_text(s):
    p = tok.encode(prefix, add_special_tokens=False)
    c = tok.encode(s + "\n\n" + INSTRUCTION if PROMPTED else s, add_special_tokens=False)
    q = tok.encode(suffix, add_special_tokens=False)
    ids = np.array([p + c + q])
    mask = np.zeros_like(ids, dtype=bool)
    if PROMPTED:
        mask[0, -1] = True
    else:
        mask[0, len(p):len(p) + len(c)] = True
    return run(ids, mask)


def save(persp, rows):
    np.savez(out_dir / f"{key}__{persp}.npz", **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    print(f"  saved {key}__{persp} ({len(rows)} x {rows[0][next(iter(rows[0]))].shape[0]})", flush=True)


t0 = time.time()
n = len(inputs["english"])
save("scan", [embed_image(Image.open(SCANS / f"{i:03d}.png").convert("RGB")) for i in range(n)])
print(f"  images done in {time.time() - t0:.0f}s", flush=True)
for persp in ("english", "klingon", "klingon_piqad"):
    save(persp, [embed_text(s) for s in inputs[persp]])
print(f"done in {time.time() - t0:.0f}s")
