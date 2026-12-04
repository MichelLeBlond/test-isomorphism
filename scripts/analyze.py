"""Turn the saved vectors into data/results.json for the web page.

Every vector set is centred first: the mean vector of that perspective, over all scenes, is subtracted. Large models'
hidden states share one big common direction, and without centring it swamps the differences between scenes.

Tests, over all scenes (see scene.py):

1. Structural ("station to cathedral"): for each perspective, how far apart does it place every pair of scenes?
   - Spearman rho between two perspectives' pairwise distances (-1 to 1; 0 = unrelated). Weighted towards far-apart pairs.
   - Mutual k-NN (k=10): for each scene, how many of its 10 nearest scenes are the same in both perspectives
     (0 to 1; about 0.05 by chance). Measures local structure.
   Needs no shared space. Chance: the same scores with one side's scenes shuffled (Mantel permutation test).
   Spearman is also split by what differs between the two scenes:
     where: same table place and same small object, only the small object's spot (and a chair's facing) differ
     what:  same table place and same spot, only the kind of small object differs

2. Direct: inside one model, for the scan of scene i, is the description of scene i nearer than all the others?
   - no map: centred vectors compared head-on
   - fitted rotation: leave-one-out orthogonal Procrustes on the top 32 principal components, fitted on the other 206
     scenes, so the held-out scene never informs its own map

3. Probe: is the room information in the vectors at all, however it is arranged? A ridge-regression decoder per
   perspective, trained and scored with 5-fold cross-validation: kind of object, table place, and the object's position.

4. Ceiling: everyday descriptions omit detail, so a perfect reader of them could not reach 1. The "reader" knows exactly
   what each description states and places the object at the centre of every spot that fits. Its scores are the best
   any model could reach on these descriptions.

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
import scene_measured  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EMB_MEASURED = ROOT / "data" / "embeddings_measured"  # the identical-data version, same layout
EMB_LARGE = ROOT / "data" / "embeddings_large"  # from scripts/vlm/embed_vlm.py: one .npz per input, one array per depth
OUT = ROOT / "data" / "results.json"
S = scene.SCENES
N = len(S)
IU = np.triu_indices(N, k=1)
PERMS = 1000
K_NN = 10
PCA_DIMS = 32
FOLDS = 5
RNG = np.random.default_rng(0)

MODELS = {
    "raw": {"name": "No model (raw input)", "hf": None,
            "trained": "Baseline. Scan = the image's pixels. Text = counts of 3-character sequences."},
    "gemma4-31b": {"name": "Gemma 4 31B", "hf": "mlx-community/gemma-4-31b-it-4bit",
                   "trained": "Large language model that also reads images. Layer 30 of 60, averaged over the input's tokens."},
    "gemma4-31b-prompted": {"name": "Gemma 4 31B, asked for the layout", "hf": "mlx-community/gemma-4-31b-it-4bit",
                            "trained": "Same model. Each input is followed by “Describe the layout of this room.” "
                                       "Layer 30, at the position where its answer would begin."},
    "qwen3.8-27b": {"name": "Qwen3.8 27B", "hf": "mlx-community/Qwen3.8-27B-4bit",
                    "trained": "Large language model that also reads images. Layer 32 of 64, averaged over the input's tokens."},
    "qwen3.8-27b-prompted": {"name": "Qwen3.8 27B, asked for the layout", "hf": "mlx-community/Qwen3.8-27B-4bit",
                             "trained": "Same model. Each input is followed by “Describe the layout of this room.” "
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


def center(v):
    return v - v.mean(axis=0, keepdims=True)


def cosine_distance(a, b=None):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = a if b is None else b / np.linalg.norm(b, axis=1, keepdims=True)
    return 1 - a @ b.T


def scene_distance(scenes):
    """How different two scenes really are. Metres moved by the small object and the table, plus a fixed 2 m-equivalent
    when the kind of small object differs and 0.5 when a chair faces another way. The weights are a judgment call."""
    xy = np.array([[s["x"], s["y"]] for s in scenes])
    tc = np.array([scene.TABLES[s["table"]][:2] for s in scenes])
    kind = np.array([s["type"] for s in scenes])
    face = np.array([s["facing"] or "" for s in scenes])
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.linalg.norm(tc[:, None] - tc[None], axis=2)
    d += 2.0 * (kind[:, None] != kind[None])
    d += 0.5 * ((face[:, None] != face[None]) & (kind[:, None] == "chair") & (kind[None] == "chair"))
    return d


def reader_scenes(lang):
    """A perfect reader of each description: same table and kind of object, the object at the centre of every spot the
    description fits, and the chair's facing if stated. Descriptions never contradict their scene; they can omit."""
    def view(f):
        g = dict(f)
        if lang != "english":
            g["viewer"] = ("near" if f["viewer"][0] == "near" else "far", f["viewer"][1])
        return g
    out = []
    for i, s in enumerate(S):
        st = scene.stated(i, lang)
        fits = [t for t in S if t["table"] == s["table"] and t["type"] == s["type"]
                and all(view(scene.facts(t))[k] == v for k, v in st.items())]
        assert s in fits, f"description {i} ({lang}) contradicts its own scene"
        out.append({**s, "x": float(np.mean([t["x"] for t in fits])), "y": float(np.mean([t["y"] for t in fits]))})
    return out


def best_top1(cross):
    """How often a perfect reader would pick out the right description: cross[i, j] is the distance from scene i to
    what description j says. Ties with other descriptions share the credit."""
    hits = []
    for i, row in enumerate(cross):
        best = np.isclose(row, row.min())
        hits.append(1 / best.sum() if best[i] else 0.0)
    return round(float(np.mean(hits)), 3)


def pair_subsets():
    a, b = IU
    same_table = np.array([S[i]["table"] == S[j]["table"] for i, j in zip(a, b)])
    same_type = np.array([S[i]["type"] == S[j]["type"] for i, j in zip(a, b)])
    same_spot = np.array([(S[i]["x"], S[i]["y"]) == (S[j]["x"], S[j]["y"]) for i, j in zip(a, b)])
    return {"all": np.ones(len(a), bool), "where": same_table & same_type, "what": same_table & same_spot & ~same_type}


# ------------------------------------------------------------ structural tests

def rank_matrix(d):
    iu = np.triu_indices(len(d), k=1)
    r = np.zeros_like(d)
    r[iu] = rankdata(d[iu])
    return r + r.T


def knn_mask(d):
    """mask[i, j] = True if j is among the K_NN nearest scenes to i (ties broken by index)."""
    n = len(d)
    dd = d + np.diag(np.full(n, np.inf))
    nn = np.argsort(dd, axis=1, kind="stable")[:, :K_NN]
    m = np.zeros((n, n), bool)
    m[np.arange(n)[:, None], nn] = True
    return m


def summarize(obs, null):
    return {"lo": round(float(np.percentile(null, 2.5)), 3), "hi": round(float(np.percentile(null, 97.5)), 3),
            "p": round(float((np.sum(np.abs(null - np.mean(null)) >= abs(obs - np.mean(null))) + 1) / (PERMS + 1)), 4)}


def structural(da, db, subset=None):
    """Spearman between two perspectives' pairwise distances, and (over all pairs) mutual k-NN, each with a Mantel
    permutation null: one side's scenes shuffled."""
    n = len(da)
    iu = np.triu_indices(n, k=1)
    perms = [RNG.permutation(n) for _ in range(PERMS)]
    if subset is None or subset.all():
        ra, rb = rank_matrix(da), rank_matrix(db)  # shuffling scenes only reorders pairs, so rank once
        x = ra[iu]; x = (x - x.mean()) / x.std()
        def rho(p):
            y = rb[np.ix_(p, p)][iu]
            return float(np.mean(x * (y - y.mean()) / y.std()))
        ma, mb = knn_mask(da), knn_mask(db)
        def mknn(p):
            return float((ma & mb[np.ix_(p, p)]).sum() / (n * K_NN))
        obs_r, obs_k = rho(np.arange(n)), mknn(np.arange(n))
        null_r = np.array([rho(p) for p in perms]); null_k = np.array([mknn(p) for p in perms])
        sr, sk = summarize(obs_r, null_r), summarize(obs_k, null_k)
        return {"rho": round(obs_r, 3), "null_lo": sr["lo"], "null_hi": sr["hi"], "p": sr["p"], "pairs": len(iu[0]),
                "mknn": round(obs_k, 3), "mknn_null_lo": sk["lo"], "mknn_null_hi": sk["hi"], "mknn_p": sk["p"]}
    ia, ib = iu[0][subset], iu[1][subset]
    x = rankdata(da[ia, ib]); x = (x - x.mean()) / x.std()
    def rho(p):
        y = rankdata(db[p[ia], p[ib]])
        return float(np.mean(x * (y - y.mean()) / y.std())) if y.std() > 0 else 0.0
    obs = rho(np.arange(n))
    sr = summarize(obs, np.array([rho(p) for p in perms]))
    return {"rho": round(obs, 3), "null_lo": sr["lo"], "null_hi": sr["hi"], "p": sr["p"], "pairs": int(subset.sum())}


# ------------------------------------------------------------ direct tests

def ranks_from(sim):
    return [int((sim[i] > sim[i, i]).sum()) + 1 for i in range(len(sim))]


def direct(a, b):
    """Head-on, no map: centred vectors, cosine similarity of scan i to every description."""
    sim = 1 - cosine_distance(center(a), center(b))
    ranks = ranks_from(sim)
    off = sim[~np.eye(len(sim), dtype=bool)]
    return {"matched_mean": round(float(np.diag(sim).mean()), 4), "mismatched_mean": round(float(off.mean()), 4),
            "top1": round(float(np.mean(np.array(ranks) == 1)), 3), "mean_rank": round(float(np.mean(ranks)), 1),
            "ranks": ranks}


def pca_basis(x, k):
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return vt[:k].T


def direct_rotation(a, b):
    """Leave-one-out orthogonal Procrustes. For each scene i: centre and reduce both sides to PCA_DIMS dimensions using
    the other scenes only, fit the best rotation from scan space to description space on those scenes, then rotate scan
    i and rank every description by cosine similarity. Scene i's own pair is never used to fit its map."""
    ranks, n = [], len(a)
    for i in range(n):
        tr = np.r_[0:i, i + 1:n]
        ma, mb = a[tr].mean(0), b[tr].mean(0)
        pa, pb = pca_basis(a[tr] - ma, PCA_DIMS), pca_basis(b[tr] - mb, PCA_DIMS)
        za, zb = (a - ma) @ pa, (b - mb) @ pb
        u, _, vt = np.linalg.svd(za[tr].T @ zb[tr])
        q = za[i] @ (u @ vt)
        sims = (zb @ q) / (np.linalg.norm(zb, axis=1) * np.linalg.norm(q))
        ranks.append(int((sims > sims[i]).sum()) + 1)
    return {"top1": round(float(np.mean(np.array(ranks) == 1)), 3), "mean_rank": round(float(np.mean(ranks)), 1),
            "ranks": ranks}


# ------------------------------------------------------------ probe

TARGET_TYPE = np.array([scene.TYPES.index(s["type"]) for s in S])
TARGET_TABLE = np.array([list(scene.TABLES).index(s["table"]) for s in S])
TARGET_XY = np.array([[s["x"], s["y"]] for s in S])
LAMBDAS = 10.0 ** np.arange(-3, 6)


def ridge_fit_predict(xtr, ytr, xte):
    """Linear ridge regression in dual form (features far outnumber scenes) on centred features; lambda picked by
    leave-one-out error on the training scenes only, scaled to the kernel's size."""
    mu = xtr.mean(0)  # centred, not rescaled: rescaling would blow up features that barely vary (e.g. rare pixels)
    xtr, xte = xtr - mu, xte - mu
    ym = ytr.mean(0)
    k = xtr @ xtr.T
    w, v = np.linalg.eigh(k)
    scale = np.trace(k) / len(k)
    best, best_err = None, np.inf
    for lam in LAMBDAS * scale:
        h = (v * (w / (w + lam))) @ v.T
        resid = (ytr - ym - h @ (ytr - ym)) / (1 - np.diag(h))[:, None]
        err = float(np.mean(resid ** 2))
        if err < best_err:
            best, best_err = lam, err
    alpha = (v / (w + best)) @ v.T @ (ytr - ym)
    return xte @ xtr.T @ alpha + ym


def r2(y, pred):
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def probe(x, classes=None, positions=None):
    """5-fold cross-validated decoding of the room from one perspective's vectors.
    classes: {name: integer labels}; positions: an (n, 2) array of coordinates in metres."""
    n = len(x)
    fold = np.random.default_rng(1).permutation(n) % FOLDS
    out = {}
    for name, labels in (classes or {}).items():
        k, pred = labels.max() + 1, np.zeros(n, int)
        for f in range(FOLDS):
            tr, te = fold != f, fold == f
            pred[te] = ridge_fit_predict(x[tr], np.eye(k)[labels[tr]], x[te]).argmax(1)
        out[f"{name}_acc"] = round(float(np.mean(pred == labels)), 3)
    if positions is not None:
        pred = np.zeros_like(positions, dtype=float)
        for f in range(FOLDS):
            tr, te = fold != f, fold == f
            pred[te] = ridge_fit_predict(x[tr], positions[tr], x[te])
        out["position_r2"] = round(r2(positions, pred), 3)
    return out


def pack(d):
    """Upper triangle (row-major, no diagonal) min-max scaled to 0..255, base64."""
    v = d[IU]
    lo, hi = float(v.min()), float(v.max())
    q = np.zeros_like(v) if hi == lo else (v - lo) / (hi - lo)
    return {"min": round(lo, 6), "max": round(hi, 6), "b64": base64.b64encode(np.rint(q * 255).astype(np.uint8).tobytes()).decode()}


def analyze_measured():
    """The identical-data version (scene_measured.py): the same tests on a lamp at 121 measured positions. The
    descriptions state the position exactly (English in metres, Klingon in 'uj rounded to 0.1), so a reader that parses
    the numbers reaches essentially 1: that is this version's ceiling, and what a hand-written converter achieves."""
    files = sorted(EMB_MEASURED.glob("*.npz"))
    if not files:
        return None
    pos = np.array(scene_measured.POSITIONS, dtype=float)  # (metres from north wall, metres from east wall)
    n = len(pos)
    truth = np.linalg.norm(pos[:, None] - pos[None], axis=2)
    spaces = {}
    scans = np.stack([np.asarray(Image.open(ROOT / "data" / "measured" / "scans" / f"{i:03d}.png").convert("L"),
                                 dtype=np.float64).ravel() for i in range(n)])
    spaces["raw/scan"] = center(scans)
    for persp, fn in scene_measured.PERSPECTIVES.items():
        texts = [fn(*p) for p in scene_measured.POSITIONS]
        grams = sorted({t[k:k + 3] for t in texts for k in range(len(t) - 2)})
        idx = {g: j for j, g in enumerate(grams)}
        m = np.zeros((n, len(grams)))
        for i, t in enumerate(texts):
            for k in range(len(t) - 2):
                m[i, idx[t[k:k + 3]]] += 1
        spaces[f"raw/{persp}"] = center(m)
    for f in files:
        model, persp = f.stem.split("__")
        z = np.load(f)
        depths = sorted(z.files, key=lambda k: int(k[1:]))
        assert len(z[depths[1]]) == n, f"{f.name} has {len(z[depths[1]])} rows, expected {n}"
        spaces[f"{model}/{persp}"] = center(z[depths[1]].astype(np.float64))
    dist = {k: cosine_distance(v) for k, v in spaces.items()}
    reader_kl = np.array([[scene_measured.to_uj(a) * scene_measured.UJ_M, scene_measured.to_uj(b) * scene_measured.UJ_M]
                          for a, b in scene_measured.POSITIONS])
    ceiling = {"english": structural(truth, truth) | {"position_r2": 1.0},
               "klingon": structural(truth, np.linalg.norm(reader_kl[:, None] - reader_kl[None], axis=2))
               | {"position_r2": round(r2(pos, reader_kl), 4)}}
    ceiling = {k: {"rho": v["rho"], "mknn": v["mknn"], "position_r2": v["position_r2"]} for k, v in ceiling.items()}
    ceiling["english"]["top1"] = best_top1(np.linalg.norm(pos[:, None] - pos[None], axis=2))
    ceiling["klingon"]["top1"] = best_top1(np.linalg.norm(pos[:, None] - reader_kl[None], axis=2))
    ceiling["english_klingon"] = {"rho": ceiling["klingon"]["rho"], "mknn": ceiling["klingon"]["mknn"]}
    rows = []
    for model in dict.fromkeys(k.split("/")[0] for k in spaces):
        out = {"model": model, "pairs": {}, "vs_truth": {}, "probe": {}, "direct": {}}
        for pair in KEY_PAIRS:
            a, b = (f"{model}/{x}" for x in pair.split("|"))
            out["pairs"][pair] = structural(dist[a], dist[b])
            if model != "raw":
                out["direct"][pair] = {"no_map": {k: v for k, v in direct(spaces[a], spaces[b]).items() if k != "ranks"},
                                       "rotation": {k: v for k, v in direct_rotation(spaces[a], spaces[b]).items() if k != "ranks"}}
        for p in PERSPECTIVE_LABEL:
            out["vs_truth"][p] = structural(dist[f"{model}/{p}"], truth)
            out["probe"][p] = probe(spaces[f"{model}/{p}"], positions=pos)
        r = out["pairs"]["scan|english"]
        print(f"measured {model:21s} scan|english rho {r['rho']:+.3f} p {r['p']:.3f} mknn {r['mknn']:.3f} "
              f"[{r['mknn_null_lo']:.2f},{r['mknn_null_hi']:.2f}]  probe R2 scan {out['probe']['scan']['position_r2']:.2f} "
              f"english {out['probe']['english']['position_r2']:.2f}"
              + (f"  rotation rank {out['direct']['scan|english']['rotation']['mean_rank']}" if out["direct"] else ""))
        rows.append(out)
    print(f"measured ceiling: {ceiling}")
    return {"n": n, "ceiling": ceiling, "rows": rows, "chance_rank": (n + 1) / 2, "chance_top1": round(1 / n, 4)}


def main():
    spaces = {}  # id -> (model, perspective, centred vectors)
    for persp, v in raw_vectors().items():
        spaces[f"raw/{persp}"] = ("raw", persp, center(v))
    sweep = {}
    for f in sorted(EMB_LARGE.glob("*.npz")):
        model, persp = f.stem.split("__")
        z = np.load(f)
        depths = sorted(z.files, key=lambda k: int(k[1:]))
        assert len(z[depths[1]]) == N, f"{f.name} has {len(z[depths[1]])} rows, scene.py has {N} scenes"
        spaces[f"{model}/{persp}"] = (model, persp, center(z[depths[1]].astype(np.float64)))  # 50% depth, fixed in advance
        sweep.setdefault(model, {})[persp] = {k: cosine_distance(center(z[k].astype(np.float64))) for k in depths}
    order, model_order = list(PERSPECTIVE_LABEL), list(MODELS)
    spaces = dict(sorted(spaces.items(), key=lambda kv: (model_order.index(kv[1][0]), order.index(kv[1][1]))))
    dist = {sid: cosine_distance(v) for sid, (_, _, v) in spaces.items()}
    truth = scene_distance(S)
    subsets = pair_subsets()

    ids = list(spaces) + ["truth"]
    get = lambda k: truth if k == "truth" else dist[k]
    struct = {}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            struct[f"{a}|{b}"] = structural(get(a), get(b))
    print("structural (all pairs) done")

    ceiling, readers = {}, {}
    for lang in ("english", "klingon"):
        readers[lang] = reader_scenes(lang)
        s = structural(truth, scene_distance(readers[lang]))
        pos_r2 = r2(TARGET_XY, np.array([[r["x"], r["y"]] for r in readers[lang]]))
        top1 = best_top1(scene_distance(S + readers[lang])[:N, N:])
        ceiling[lang] = {"rho": s["rho"], "mknn": s["mknn"], "position_r2": round(pos_r2, 3), "top1": top1}
        print(f"ceiling {lang}: rho {s['rho']:+.3f}  mknn {s['mknn']:.3f}  position R2 {pos_r2:.3f}  top1 {top1:.3f}")
    s = structural(scene_distance(readers["english"]), scene_distance(readers["klingon"]))
    ceiling["english_klingon"] = {"rho": s["rho"], "mknn": s["mknn"]}
    print(f"ceiling english|klingon: rho {s['rho']:+.3f}  mknn {s['mknn']:.3f}")

    split = {}
    for model in dict.fromkeys(m for m, *_ in spaces.values()):
        rows = []
        for pair in KEY_PAIRS:
            pa, pb = pair.split("|")
            da, db = dist[f"{model}/{pa}"], dist[f"{model}/{pb}"]
            rows.append({"pair": pair, **{k: structural(da, db, sub) for k, sub in subsets.items()}})
            r = rows[-1]
            print(f"{model:21s} {pair:22s} rho {r['all']['rho']:+.3f} p {r['all']['p']:.3f}  "
                  f"mknn {r['all']['mknn']:.3f} [{r['all']['mknn_null_lo']:.2f},{r['all']['mknn_null_hi']:.2f}]  "
                  f"where {r['where']['rho']:+.3f}  what {r['what']['rho']:+.3f}")
        split[model] = rows

    shared = []
    for model in dict.fromkeys(m for m, *_ in spaces.values()):
        if model == "raw":  # pixels and character counts are different spaces: no direct comparison
            continue
        persps = [p for (m, p, _) in spaces.values() if m == model]
        for i, pa in enumerate(persps):
            for pb in persps[i + 1:]:
                va, vb = spaces[f"{model}/{pa}"][2], spaces[f"{model}/{pb}"][2]
                d, rot = direct(va, vb), direct_rotation(va, vb)
                print(f"direct {model:21s} {pa:14s} -> {pb:14s} no map: top1 {d['top1']:.3f} rank {d['mean_rank']:6.1f} | "
                      f"rotation: top1 {rot['top1']:.3f} rank {rot['mean_rank']:6.1f}  (chance {1 / N:.3f}, {(N + 1) / 2:.0f})")
                shared.append({"model": model, "a": pa, "b": pb, **d, "rotation": rot})

    probes = {}
    for sid, (_, _, v) in spaces.items():
        probes[sid] = probe(v, {"type": TARGET_TYPE, "table": TARGET_TABLE}, TARGET_XY)
        print(f"probe {sid:36s} {probes[sid]}")
    chance = {"type_acc": round(float(np.bincount(TARGET_TYPE).max() / N), 3),
              "table_acc": round(float(np.bincount(TARGET_TABLE).max() / N), 3), "position_r2": 0.0}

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
        "probe": probes,
        "probe_chance": chance,
        "ceiling": ceiling,
        "layer_sweep": layer_sweep,
        "measured": analyze_measured(),
        "permutations": PERMS,
        "k_nn": K_NN,
    }
    OUT.write_text(json.dumps(result, separators=(",", ":"), ensure_ascii=False))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
