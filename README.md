# One room, three descriptions: do the vectors agree?

A static simulator for one question. If a room is given three ways (a scan, an English description and a Klingon
description), do the vectors that AI models produce from those inputs agree?

- **Claim A:** a scan and a description of the same room come from the same source, so their vectors should show similarity.
- **Claim B:** the inputs are different data. Without an explicit mapping layer, the vectors will not line up.

The page sets out both claims, shows every number, and states what they add up to.

## Result: Claim B stands, strongly

Two vision-language models (Gemma 4 31B, Qwen3.8 27B), each read two ways (averaged over the input, and at the point where
the model starts answering "Describe the layout of this room."), on 207 arrangements:

- **Head-on, nothing matches.** Given a scan, no readout picks out its own description better than chance (found first
  0–1% of the time vs 0.5% chance; average place 101–104 of 207 vs 104 chance).
- **No shared shape beyond the raw inputs.** Scan vs English structural agreement is −0.04 to 0.09 (chance 0 ± ~0.05);
  raw pixels vs raw characters, no model, give 0.10. English vs Klingon inside one model: −0.02 to 0.02.
- **Why:** scan vectors follow the room (ρ 0.39–0.51 against the true differences), description vectors follow the wording
  (0.48–0.75 against character counts; 0.02–0.05 against the room).
- **Numbers in the text were what made them agree.** An earlier version with metric descriptions ("5.0 meters from the
  north wall") showed scan-English agreement of 0.34–0.53. Natural descriptions removed it.

Limits: two models, one room, template descriptions, rendered scans, unverified Klingon grammar.

## The experiment

One 6 m × 6 m room with a fixed bed, door and window. A table sits in one of four places, and a lamp, plant or chair
sits on one of the free spots of a 5 × 5 grid (a chair also faces a direction). That gives 207 arrangements, each given as:

| Perspective | Input |
|---|---|
| Scan | rendered top-down floor plan with ordinary symbols, no text (`data/scans/NNN.png`) |
| English | a natural description with no measurements, placing things by compass, by other objects, by in-front/behind, or from the doorway, worded differently each time |
| Klingon | the same facts in its own mix of those ways and its own spatial words (two degrees of distance, *naDev*/*pa'*), romanized and in pIqaD script |

Each model turns every input into a vector. The tests:

- **Structural** (works across models). For each perspective, take the distances between all pairs of arrangements and
  check whether two perspectives rank those distances the same way (Spearman ρ). The chance range comes from 1,000 shuffles.
  It is also split into **where only** pairs (only the object's spot differs) and **what only** pairs (only the kind of object differs).
- **Direct** (inside one model only). Is the matching input nearer than all the non-matching ones?

| Model | Sees | Role |
|---|---|---|
| no model | raw pixels / character trigrams | baseline: what the inputs carry by themselves |
| `mlx-community/gemma-4-31b-it-4bit` | images + text | large vision-language model, layer 30 of 60 |
| `mlx-community/Qwen3.8-27B-4bit` | images + text | large vision-language model, layer 32 of 64 |
| same two models, "asked for the layout" | images + text | each input followed by "Describe the layout of this room."; state at the last position |

## Regenerate the data

```bash
python3 -m venv .venv
.venv/bin/pip install -r scripts/requirements.txt
.venv/bin/python scripts/scene.py         # renders data/scans/ and writes scripts/adlerbot/inputs.json
```

The large models run on an Apple Silicon machine with plenty of memory (here 128 GB), using `mlx-vlm` in their own
environment. Copy `scripts/adlerbot/embed_vlm.py`, `scripts/adlerbot/inputs.json` and `data/scans/` to one folder there, run
`python embed_vlm.py <model> <key>` for each model (`gemma4-31b`, `qwen3.8-27b`), and again with a third argument
`prompted` (keys `gemma4-31b-prompted`, `qwen3.8-27b-prompted`), and copy `out/*.npz` back into
`data/embeddings_large/`. Then:

```bash
.venv/bin/python scripts/analyze.py       # writes data/results.json
```

## View locally

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000.

## Files

- `index.html`, `styles.css`, `app.js`: the page (no build step)
- `scripts/scene.py`: the room, the arrangements, the renderer, the English and Klingon descriptions
- `scripts/adlerbot/embed_vlm.py`: large-model hidden states (mlx-vlm)
- `scripts/analyze.py`: no-model baseline, structural and direct tests, writes `data/results.json`
