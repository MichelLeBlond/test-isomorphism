"""Turn the saved vectors into data/results.json for the web page.

Tests, over all scenes (see scene.py):

1. Structural ("station to cathedral"): for each perspective, how far apart does it place every pair of scenes?
   Two perspectives agree structurally if those pairwise distances rise and fall together (Spearman correlation).
   Needs no shared space. Chance level: the same correlation with one side's scenes shuffled (Mantel permutation test).
   Also split by what differs between the two scenes:
     where: same table place and same small object, only the small object's spot (and a chair's facing) differ
     what:  same table place and same spot, only the kind of small object differs

2. Direct: only inside one model, where all vectors share axes. For the scan of scene i, is the description of
   scene i closer than the descriptions of the other scenes?

Baseline: "raw" = no model. Scan = grey-level pixels; text = counts of 3-character sequences.

Usage:  .venv/bin/python scripts/analyze.py
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EMB_LARGE = ROOT / "data" / "embeddings_large"  # from scripts/adlerbot/embed_vlm.py: one .npz per input, one array per depth
OUT = ROOT / "data" / "results.json"
S = scene.SCENES
N = len(S)
IU = np.triu_indices(N, k=1)
PERMS = 1000
RNG = np.random.default_rng(0)

MODELS = {
    "raw": {"name": "No model (raw input)", "hf": None,
            "trained": "Baseline. Scan = the image's pixels. Text = counts of 3-character sequences."},
    "gemma4-31b": {"name": "Gemma 4 31B", "hf": "mlx-community/gemma-4-31b-it-4bit",
                   "trained": "Large language model that also reads images. Layer 30 of 60, averaged over the input's tokens."},
    "gemma4-31b-prompted": {"name": "Gemma 4 31B, asked for the layout", "hf": "mlx-community/gemma-4-31b-it-4bit",
                            "trained": "Same model. Each input is followed by \u201cDescribe the layout of this room.\u201d "
                                       "Layer 30, at the position where its answer would begin."},
    "qwen3.8-27b": {"name": "Qwen3.8 27B", "hf": "mlx-community/Qwen3.8-27B-4bit",
                    "trained": "Large language model that also reads images. Layer 32 of 64, averaged over the input's tokens."},
    "qwen3.8-27b-prompted": {"name": "Qwen3.8 27B, asked for the layout", "hf": "mlx-community/Qwen3.8-27B-4bit",
                             "trained": "Same model. Each input is followed by \u201cDescribe the layout of this room.\u201d "
                                        "Layer 32, at the position where its answer would begin."},
}
PERSPECTIVE_LABEL = {"scan": "Scan", "english": "English", "klingon": "Klingon (romanized)",
                     "klingon_piqad": "Klingon (pIqaD script)"}
KEY_PAIRS = ["scan|english", "scan|klingon", "scan|klingon_piqad", "english|klingon", "english|klingon_piqad"]


# ------------------------------------------------------------ vectors

def raw_vectors():
    """What the inputs alone carry, before any model: pixel values, and character-trigram counts."""
    out = {"scan": np.stack([np.asarray(Image.open(ROOT / "data" / "scans" / f"{i:03d}.png").convert("L")
                                        .resize((112, 112)), dtype=np.float64).ravel() for i in range(N)])}
    for persp, fn in scene.PERSPECTIVES.items():
        texts = [fn(i) for i in range(N)]
        grams = sorted({t[k:k + 3] for t in texts for k in range(len(t) - 2)})
        idx = {g: j for j, g in enumerate(grams)}
        m = np.zeros((N, len(grams)))
        for i, t in enumerate(texts):
            for k in range(len(t) - 2):
                m[i, idx[t[k:k + 3]]] += 1
        out[persp] = m
    return out


def cosine_distance(a, b=None):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = a if b is None else b / np.linalg.norm(b, axis=1, keepdims=True)
    return 1 - a @ b.T


def truth_distance():
    """Reference only: how different two scenes really are. Metres moved by the small object and the table, plus a
    fixed 2 m-equivalent when the kind of small object differs and 0.5 when a chair faces another way. The weights are
    a judgment call; the main scan-vs-description tests do not use this."""
    xy = np.array([[s["x"], s["y"]] for s in S])
    tc = np.array([scene.TABLES[s["table"]][:2] for s in S])
    kind = np.array([s["type"] for s in S])
    face = np.array([s["facing"] or "" for s in S])
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.linalg.norm(tc[:, None] - tc[None], axis=2)
    d += 2.0 * (kind[:, None] != kind[None])
    d += 0.5 * ((face[:, None] != face[None]) & (kind[:, None] == "chair") & (kind[None] == "chair"))
    return d


def pair_subsets():
    a, b = IU
    same_table = np.array([S[i]["table"] == S[j]["table"] for i, j in zip(a, b)])
    same_type = np.array([S[i]["type"] == S[j]["type"] for i, j in zip(a, b)])
    same_spot = np.array([(S[i]["x"], S[i]["y"]) == (S[j]["x"], S[j]["y"]) for i, j in zip(a, b)])
    return {"all": np.ones(len(a), bool), "where": same_table & same_type, "what": same_table & same_spot & ~same_type}


# ------------------------------------------------------------ tests

def rank_matrix(d):
    r = np.zeros_like(d)
    r[IU] = rankdata(d[IU])
    return r + r.T


def structural(da, db, subset=None):
    """Spearman between the two perspectives' pairwise distances, with a Mantel permutation null."""
    if subset is None or subset.all():
        ra, rb = rank_matrix(da), rank_matrix(db)  # shuffling scenes only reorders pairs, so rank once
        x = ra[IU]; x = (x - x.mean()) / x.std()
        def rho(p):
            y = rb[np.ix_(p, p)][IU]
            return float(np.mean(x * (y - y.mean()) / y.std()))
    else:
        ia, ib = IU[0][subset], IU[1][subset]
        x = rankdata(da[ia, ib]); x = (x - x.mean()) / x.std()
        def rho(p):
            y = rankdata(db[p[ia], p[ib]])
            return float(np.mean(x * (y - y.mean()) / y.std())) if y.std() > 0 else 0.0
    obs = rho(np.arange(N))
    null = np.array([rho(RNG.permutation(N)) for _ in range(PERMS)])
    return {"rho": round(obs, 3), "null_lo": round(float(np.percentile(null, 2.5)), 3),
            "null_hi": round(float(np.percentile(null, 97.5)), 3),
            "p": round(float((np.sum(np.abs(null) >= abs(obs)) + 1) / (PERMS + 1)), 4),
            "pairs": int(len(IU[0]) if subset is None else subset.sum())}


def direct(sim):
    """sim[i, j]: similarity of perspective A for scene i to perspective B for scene j."""
    matched = np.diag(sim)
    off = sim[~np.eye(N, dtype=bool)]
    ranks = [int((sim[i] > sim[i, i]).sum()) + 1 for i in range(N)]
    return {"matched_mean": round(float(matched.mean()), 4), "mismatched_mean": round(float(off.mean()), 4),
            "top1": round(float(np.mean(np.array(ranks) == 1)), 3), "mean_rank": round(float(np.mean(ranks)), 1),
            "ranks": ranks}


def pack(d):
    """Upper triangle (row-major, no diagonal) min-max scaled to 0..255, base64."""
    v = d[IU]
    lo, hi = float(v.min()), float(v.max())
    q = np.zeros_like(v) if hi == lo else (v - lo) / (hi - lo)
    return {"min": round(lo, 6), "max": round(hi, 6), "b64": base64.b64encode(np.rint(q * 255).astype(np.uint8).tobytes()).decode()}


def main():
    spaces = {}  # id -> (model, perspective, vectors)
    for persp, v in raw_vectors().items():
        spaces[f"raw/{persp}"] = ("raw", persp, v)
    sweep = {}
    for f in sorted(EMB_LARGE.glob("*.npz")):
        model, persp = f.stem.split("__")
        z = np.load(f)
        depths = sorted(z.files, key=lambda k: int(k[1:]))
        assert len(z[depths[1]]) == N, f"{f.name} has {len(z[depths[1]])} rows, scene.py has {N} scenes"
        spaces[f"{model}/{persp}"] = (model, persp, z[depths[1]].astype(np.float64))  # 50% depth, fixed in advance
        sweep.setdefault(model, {})[persp] = {k: cosine_distance(z[k].astype(np.float64)) for k in depths}
    order, model_order = list(PERSPECTIVE_LABEL), list(MODELS)
    spaces = dict(sorted(spaces.items(), key=lambda kv: (model_order.index(kv[1][0]), order.index(kv[1][1]))))
    dist = {sid: cosine_distance(v) for sid, (_, _, v) in spaces.items()}
    truth = truth_distance()
    subsets = pair_subsets()

    ids = list(spaces) + ["truth"]
    get = lambda k: truth if k == "truth" else dist[k]
    struct = {}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            struct[f"{a}|{b}"] = structural(get(a), get(b))
    print("structural (all pairs) done")

    split = {}
    for model in dict.fromkeys(m for m, *_ in spaces.values()):
        rows = []
        for pair in KEY_PAIRS:
            pa, pb = pair.split("|")
            da, db = dist[f"{model}/{pa}"], dist[f"{model}/{pb}"]
            rows.append({"pair": pair, **{k: structural(da, db, sub) for k, sub in subsets.items()}})
            print(f"{model:12s} {pair:24s} " + "  ".join(
                f"{k} {rows[-1][k]['rho']:+.3f} [{rows[-1][k]['null_lo']:+.2f},{rows[-1][k]['null_hi']:+.2f}]" for k in subsets))
        split[model] = rows

    shared = []
    for model in dict.fromkeys(m for m, *_ in spaces.values()):
        if model == "raw":  # pixels and character counts are different spaces: no direct comparison
            continue
        persps = [p for (m, p, _) in spaces.values() if m == model]
        for i, pa in enumerate(persps):
            for pb in persps[i + 1:]:
                d = direct(1 - cosine_distance(spaces[f"{model}/{pa}"][2], spaces[f"{model}/{pb}"][2]))
                print(f"direct {model:12s} {pa:14s} vs {pb:14s} top1={d['top1']:.3f} "
                      f"mean_rank={d['mean_rank']} (chance {(N + 1) / 2:.0f})")
                shared.append({"model": model, "a": pa, "b": pb, **d})

    sp = lambda a, b: round(float(np.corrcoef(rankdata(a[IU]), rankdata(b[IU]))[0, 1]), 3)
    layer_sweep = {}
    for model, by_p in sweep.items():
        layer_sweep[model] = [{"layer": k, "scan|truth": sp(by_p["scan"][k], truth),
                               **{pair: sp(by_p[pair.split("|")[0]][k], by_p[pair.split("|")[1]][k]) for pair in KEY_PAIRS}}
                              for k in by_p["scan"]]

    used = list(dict.fromkeys(m for m, *_ in spaces.values()))
    result = {
        "room": {"size": scene.ROOM, "bed": scene.BED, "door": scene.DOOR, "window": scene.WINDOW,
                 "tables": {k: scene.table_rect(k) for k in scene.TABLES}, "grid": scene.GRID},
        "scenes": S,
        "default_index": scene.DEFAULT,
        "texts": {p: [fn(i) for i in range(N)] for p, fn in scene.PERSPECTIVES.items()},
        "models": [{"id": k, **v} for k, v in MODELS.items() if k in used],
        "perspective_label": PERSPECTIVE_LABEL,
        "spaces": [{"id": sid, "model": m, "perspective": p, "dim": int(v.shape[1]), "dist": pack(dist[sid])}
                   for sid, (m, p, v) in spaces.items()],
        "truth": pack(truth),
        "structural": struct,
        "split": split,
        "shared": shared,
        "layer_sweep": layer_sweep,
        "permutations": PERMS,
    }
    OUT.write_text(json.dumps(result, separators=(",", ":"), ensure_ascii=False))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
