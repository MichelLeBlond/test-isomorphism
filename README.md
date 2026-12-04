# One room, three descriptions: do the vectors agree?

A static simulator for one question. If a room is given three ways (a scan, an English description and a Klingon
description), do the vectors that AI models produce from those inputs agree?

- **Claim A:** a scan and a description of the same room are isomorphic: they encode the same arrangement. So a model's
  vectors for them should be isomorphic too, preserving the same structure, with no explicit mapping needed.
  If true, this supports a shared underlying representation (a "platonic" space) that different inputs about the same
  thing converge on.
- **Claim B:** isomorphic inputs don't produce isomorphic vectors on their own. The shared structure appears in the vectors
  only where a mapping layer, built or trained, preserves it.
  If true, this supports the idea that either there is no such platonic space, or that it is inaccessible to LLMs.

The page sets out both claims, shows every number, and states what they add up to.

## Result: Claim B stands, strongly

**In this test, isomorphic input data did not produce isomorphic vector spaces.** The scan and the descriptions encode the
same room, but the models' vectors didn't keep that shared structure. With everyday descriptions, scan and description
agreed at −0.04 to 0.09, and English and Klingon at −0.02 to 0.02, where 0 is chance and 1 is full agreement. Even with
identical measurements in both, the structure was only partly kept, and only an explicit converter carried it through.

1. **With everyday descriptions, agreement falls to chance.** This is the main test: the room described the way people
   talk, without quantitative precision:

   <img src="data/examples/everyday-scan.png" width="96" alt="Floor plan with bed, table and a lamp in the south-east corner">

   - English: "The bed is against the north wall, on the west side. In the south-east corner there is a floor lamp. The
     table stands in the middle of the room."
   - Klingon: "tlham tlhoy' retlhDaq QongDaq tu'lu'. lojmIt tlhoy' chan tlhoy' je retlhDaq wovmoHwI' tu'lu'. QongDaq Hop
     wovmoHwI'. pa' botlhDaq raS tu'lu'." (By the north wall, a bed. By the door wall and east wall, a lamp. The lamp is
     far from the bed. In the middle of the room, a table.)

   Agreement drops to −0.04 to 0.09: inside or just outside the chance range, and never above the 0.10 that raw pixels
   and letters share with no AI at all.
2. **Not even the concept showed up as shared.** Put a lamp, a plant or a chair in the same spot, so that only the *kind*
   of object changes, and ask whether the scan and the description agree on which objects are alike. In all four
   readouts, scan vs English, Klingon or pIqaD stays between −0.05 and 0.05, inside chance for every comparison. (Chance
   is wider here, about ±0.14, because only 207 pairs differ in just the object.) Both models were trained on pictures and
   words together, yet their vectors showed no shared "lamp".
3. **Even the most charitable case fails: identical data.** To give Claim A every advantage, an earlier version had the
   scan and the descriptions carry the same data in different notation:

   <img src="data/examples/measured-scan.png" width="96" alt="Floor plan with a lamp near the south-east corner">

   - English: "A lamp 5.0 meters from the north wall and 1.0 meters from the east wall."
   - Klingon: "tlham tlhoy'vo' wa'maH loS DoD loS 'uj Hop wovmoHwI'. chan tlhoy'vo' cha' DoD Hut 'uj Hop."
     (14.4 and 2.9 'uj: the same 5.0 m and 1.0 m in Klingon units)

   That should bias the results toward Claim A. Full agreement is 1.0, and a simple hand-written converter that read the
   numbers from all three reached 1.00. The models reached only 0.34 (Gemma) and 0.53 (Qwen). Each picked up part of the
   lamp's position, the scan from where the pixels sit and the text from its digits, and those parts only partly overlap.
   That isn't enough to support Claim A.

**In every version, including the one with identical data, a model given a scan finds its own description no more often
than by drawing from a hat.**

Why: inside each model, the picture's vector follows the room's layout and the description's vector follows its wording.
The two never meet unless something translates one into the other, which is what Claim B predicts. It holds strongly
because two different models (Gemma 4 31B, Qwen3.8 27B), read two different ways, over 207 arrangements, all give the same
answer.

### How to read the numbers

- **Agreement** (0 to 1) asks whether two perspectives agree on which arrangements are alike and which are different.
  1 means they agree completely. 0 means they agree no more than if the arrangements were shuffled and paired at random.
  That makes 0 the "chance" level, and here anything within about 0.05 of 0 can't be told apart from it (about 0.14 for the lamp-vs-plant test, which has fewer pairs). For scale:
  identical data converted by hand gives 1.00, and the models given identical data reached 0.34 to 0.53.
- **Finding the match**: show a model one scan and all 207 descriptions, and see whether the right description comes out
  closest. Pulling one out of a hat would get it right about 1 time in 207, and on average the right one would rank around
  104th. The models did exactly that well, which is to say no better than the hat.

### What each test was for, and what it showed

| Test | The question it answers | Result | What it means |
|---|---|---|---|
| No model (raw pixels vs raw letters) | How alike are a picture and a description before any AI is involved? | Agreement 0.10 | The bar a model has to beat |
| Same spot, different object (lamp vs plant vs chair) | Is the concept shared: do the scan and the description agree on which objects are alike? | Agreement −0.05 to 0.05 (chance about ±0.14) | No sign of it. Not even the identity of the object lines up between picture and words |
| Models reading normally (Gemma, Qwen) | Do a scan and a description of the same room land in matching places? | Agreement 0.07 to 0.09; matches at the hat's rate | No. Agreement falls to about chance, below the no-AI bar. The scan's vector tracks the room, the description's tracks its wording |
| Models asked to describe the layout (Gemma, Qwen) | Claim A's best chance: does pointing the model at the layout help? | Agreement −0.04 to 0.05; matches at the hat's rate | No change |
| English vs Klingon (inside each model) | Do two languages describing the same room meet inside one model? | Agreement −0.02 to 0.02 | No. Same facts, different words, unrelated vectors |
| Most charitable case: same data, different notation (earlier run: "5.0 meters from the north wall") | When the description carries exactly the same measurements as the scan, do the models relate them? | Agreement 0.34 to 0.53 (identical data converted by hand: 1.00) | Only partly. Even with identical data, the models capture just part of it on each side: not enough for Claim A |

Two models were used so that a result can't be one model's quirk. They agreed in every row.

Limits: two models, one room, template-written descriptions, rendered rather than real scans, and Klingon grammar
unverified. A model trained specifically to match room images to room descriptions would be an explicit mapping layer,
which is what Claim B says is required.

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

Scenes, baseline and analysis run anywhere with Python 3:

```bash
python3 -m venv .venv
.venv/bin/pip install -r scripts/requirements.txt
.venv/bin/python scripts/scene.py         # renders data/scans/ and writes scripts/vlm/inputs.json
```

The large models need an Apple Silicon Mac (they run on MLX) with about 24 GB of free memory, in their own environment.
Each model downloads from Hugging Face on first use (about 16–18 GB):

```bash
python3 -m venv .venv-vlm
.venv-vlm/bin/pip install -r scripts/vlm/requirements.txt
.venv-vlm/bin/python scripts/vlm/embed_vlm.py mlx-community/gemma-4-31b-it-4bit gemma4-31b
.venv-vlm/bin/python scripts/vlm/embed_vlm.py mlx-community/gemma-4-31b-it-4bit gemma4-31b-prompted prompted
.venv-vlm/bin/python scripts/vlm/embed_vlm.py mlx-community/Qwen3.8-27B-4bit qwen3.8-27b
.venv-vlm/bin/python scripts/vlm/embed_vlm.py mlx-community/Qwen3.8-27B-4bit qwen3.8-27b-prompted prompted
```

Each run takes roughly 15–20 minutes and writes `data/embeddings_large/`. To try another vision-language model that
`mlx-vlm` supports, run it with a new key and add that key to `MODELS` in `scripts/analyze.py`. Then:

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
- `scripts/vlm/embed_vlm.py`: large-model hidden states (mlx-vlm, Apple Silicon)
- `scripts/analyze.py`: no-model baseline, structural and direct tests, writes `data/results.json`
