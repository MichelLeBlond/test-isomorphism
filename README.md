# Forked from https://github.com/jehtee/test-isomorphism
# Added jupyter notebooks to run the code on Kaggle and confirm results
The notebooks pull from Johns repo but can be modified to pull from here.
the json results can be run with python on local machines .

# One room, three descriptions: do the vectors agree?

A static simulator for one question. If a room is given three ways (a scan, an English description and a Klingon
description), do the vectors that AI models produce from those inputs agree?

## Result: Claim B stands

Each line asks one question about the same rooms. If **Claim A** is right, the models should score close to the best
possible with these inputs. If **Claim B** is right, they should score no higher than what the raw pixels and letters
already share with no AI, or than chance. Scores run from 0 (nothing shared) to 1 (everything shared). "Found" is the range
over four model readouts (Gemma 4 31B and Qwen3.8 27B, each read two ways); the gaps use the best readout, the one most
favourable to Claim A.

| Question | Claim B predicts | Claim A predicts | Found | Gap to A | Gap to B | Closer to |
|---|---|---|---|---|---|---|
| ***Everyday descriptions (the main test)*** | | | | | | |
| Do the scan and the English description share the same structure? | 0.10 | 0.97 | 0.04 to 0.10 | −0.86 | 0.00 | **Claim B** |
| Do they share the same nearest neighbours? | 0.11 | 0.76 | 0.07 to 0.10 | −0.66 | −0.01 | **Claim B** |
| Do the English and Klingon descriptions share the same structure? | 0.07 | 0.96 | 0.00 to 0.01 | −0.95 | −0.06 | **Claim B** |
| Given a scan, does the model pick out its own description? | 0.5% | 79% | 0.0% to 1.4% | −78 pts | +1 pts | **Claim B** |
| …and after fitting a rotation to line them up? | 0.5% | 79% | 1.0% to 5.3% | −74 pts | +5 pts | **Claim B** |
| ***Most charitable case: identical measurements in scan and text*** | | | | | | |
| Do the scan and the English description share the same structure? | 0.11 | 1.00 | 0.18 to 0.54 | −0.46 | +0.43 | **Between** |
| Given a scan, does the model pick out its own description? | 0.8% | 100% | 0.0% to 0.8% | −99 pts | 0 pts | **Claim B** |
| …and after fitting a rotation to line them up? | 0.8% | 100% | 12% to 22% | −78 pts | +21 pts | **Claim B** |

**With everyday descriptions, every line lands on Claim B's prediction.** Only the most charitable case, with the same
numbers written into both the scan's room and the text, gets partway, and even then a model can't pick out a scan's own
description without a fitted mapping.

## The claims

- **Claim A:** a scan and a description of the same room are isomorphic: they encode the same arrangement. So a model's
  vectors for them should be isomorphic too, preserving the same structure, with no explicit mapping needed.
  If true, this supports a shared underlying representation (a "platonic" space) that different inputs about the same
  thing converge on.
- **Claim B:** isomorphic inputs don't produce isomorphic vectors on their own. The shared structure appears in the vectors
  only where a mapping layer, built or trained, preserves it.
  If true, this supports the idea that either there is no such platonic space, or that it is inaccessible to LLMs.

The page sets out both claims, shows every number, and states what they add up to.

## The results in detail

**In this test, isomorphic input data did not produce isomorphic vector spaces.** The scan and the descriptions encode the
same room, but the models' vectors didn't keep that shared structure. With everyday descriptions, scan and description
agreed at 0.04 to 0.10: no more than raw pixels and raw letters share before any AI (0.10), against 0.97 for a perfect
reader of the same descriptions. English and Klingon agreed at 0.00 to 0.01. Even with identical measurements in both, the
structure was only partly kept, and pairing a scan with its description took a fitted mapping.

1. **With everyday descriptions, agreement falls to the level of the raw inputs.** This is the main test: the room
   described the way people talk, without quantitative precision:

   <img src="data/examples/everyday-scan.png" width="96" alt="Floor plan with bed, table and a lamp in the south-east corner">

   - English: "The bed is against the north wall, on the west side. In the south-east corner there is a floor lamp. The
     table stands in the middle of the room."
   - Klingon: "tlham tlhoy' retlhDaq QongDaq tu'lu'. lojmIt tlhoy' chan tlhoy' je retlhDaq wovmoHwI' tu'lu'. QongDaq Hop
     wovmoHwI'. pa' botlhDaq raS tu'lu'." (By the north wall, a bed. By the door wall and east wall, a lamp. The lamp is
     far from the bed. In the middle of the room, a table.)

   Scan and description agree at 0.04 to 0.10 overall, and 0.07 to 0.10 on each arrangement's 10 nearest neighbours.
   Raw pixels against raw letters, with no AI, score 0.10 and 0.11. A perfect reader of these same descriptions scores
   0.97 and 0.75. The descriptions leave things out but never contradict the room, and what they leave out costs almost
   nothing.
2. **The description vectors lose where things are.** A decoder trained on a model's description vectors recovers which
   object it is (97–100%) and where the table stands (95–99%), but not where the object is: R² −0.19 to 0.16, where the
   descriptions themselves allow 0.94 and even raw letters give 0.53. The scan vectors keep the position (0.88 to 0.99).
   So the gap isn't only in how the vectors are compared: the layout is largely missing from the description vectors.
3. **Each side knows it's a lamp, but the two don't line up.** Put a lamp, a plant or a chair in the same spot, so that
   only the *kind* of object changes. Scan and description vectors each identify the object almost perfectly on their own,
   yet they don't agree on which objects are alike: all 12 scan-to-description comparisons stay inside chance (−0.02 to
   0.10, with chance about ±0.14 here, because only 207 pairs differ in just the object).
4. **Even the most charitable case only partly works: identical data.** To give Claim A every advantage, an earlier
   version had the scan and the descriptions carry the same data in different notation:

   <img src="data/examples/measured-scan.png" width="96" alt="Floor plan with a lamp near the south-east corner">

   - English: "A lamp 5.0 meters from the north wall and 1.0 meters from the east wall."
   - Klingon: "tlham tlhoy'vo' wa'maH loS DoD loS 'uj Hop wovmoHwI'. chan tlhoy'vo' cha' DoD Hut 'uj Hop."
     (14.4 and 2.9 'uj: the same 5.0 m and 1.0 m in Klingon units)

   That should bias the results toward Claim A, and here a reader that parses the numbers matches the scan exactly
   (1.00). The models' structures agree only partly, at 0.18 to 0.54. Head-on, they still can't pair a scan with its
   description. Only once a rotation is fitted on the other positions does the right description come out first, 12–22%
   of the time (by chance: 0.8%). So there is a real link, but partial, and it needs both the same numbers in each input
   and a fitted mapping.

**Head-on, with no mapping, in every version: a model given a scan almost never picks out its own description. It comes
out first 0–1.4% of the time, against 0.5–0.8% by chance.**

Why: inside each model, the picture's vector follows the room's layout and the description's vector follows its wording.
The two meet only partly, and only when the inputs share a notation and something translates one into the other, which is
what Claim B predicts. Two different models (Gemma 4 31B, Qwen3.8 27B), each read two different ways, all give the same
answer.

### How to read the numbers

- **Agreement** (Spearman ρ, from −1 to 1) asks whether two perspectives agree on which arrangements are alike and which
  are different. 1 means they agree completely, 0 that they're unrelated, as if shuffled and paired at random. Most scores
  here are statistically real but small. What matters is where they sit between the **raw-input level** (what pixels and
  letters share with no AI) and the **best possible** (what a perfect reader of the same inputs would reach).
- **10 nearest neighbours** (0 to 1) asks the same question locally: of each arrangement's 10 closest arrangements, how
  many are the same on both sides. Random pairing gives about 0.05.
- **Finding the match**: show a model one scan and every description, and see whether the right description comes out
  closest. A random pick gets it 1 time in 207 (1 in 121 in the identical-data version). **Rotated** means a rotation was
  first fitted to map scan vectors onto description vectors, using every other arrangement.

### What each test was for, and what it showed

| Test | The question it answers | Result | What it means |
|---|---|---|---|
| No model (raw pixels vs raw letters) | How alike are a picture and a description before any AI is involved? | Agreement 0.10; 10-NN 0.11 | The bar a model has to beat |
| Models, compared directly (Gemma, Qwen; reading normally and asked for the layout) | Do a scan and a description of the same room land in matching places, with no mapping? | Agreement 0.04 to 0.10; 10-NN 0.07 to 0.10; best possible 0.97 and 0.75 | No. At the no-AI bar, and a small fraction of what the descriptions allow |
| Models, with a fitted rotation | If a rotation may line the two up, does a scan find its own description? | First 1–5% of the time (chance 0.5%); same text in two scripts: 33–91% | Barely. The same method finds matches easily when the vectors do line up, so this isn't a weak method |
| Is the room in the vectors? (a decoder per input type) | Can the object's position be read back out of the description vectors at all? | R² −0.19 to 0.16 (scan vectors 0.88 to 0.99; achievable 0.94) | Mostly not. The description vectors keep what's named but lose where things are |
| Same spot, different object (lamp vs plant vs chair) | Is the concept shared: do the scan and the description agree on which objects are alike? | Agreement −0.02 to 0.10 (chance about ±0.14) | No sign of it, though each side identifies the object on its own |
| English vs Klingon (inside each model) | Do two languages describing the same room meet inside one model? | Agreement 0.00 to 0.01 | No. Same facts, different words, unrelated vectors |
| Most charitable case: identical data ("5.0 meters from the north wall") | When the description carries exactly the same measurements as the scan, do the models relate them? | Agreement 0.18 to 0.54 (best possible 1.00); rotated: first 12–22% (chance 0.8%) | Partly, and only with a fitted mapping. Head-on, still no match |

Two models were used so that a result can't be one model's quirk. They agreed in every row.

Limits: two models, both 4-bit and read at a middle layer; one room; template-written descriptions; rendered rather than
real scans; Klingon rare in the models' training and its grammar unverified. A model trained specifically to match room
images to room descriptions would be an explicit mapping layer, which is what Claim B says is required.

## The experiment

One 6 m × 6 m room with a fixed bed, door and window. A table sits in one of four places, and a lamp, plant or chair
sits on one of the free spots of a 5 × 5 grid (a chair also faces a direction). That gives 207 arrangements, each given as:

| Perspective | Input |
|---|---|
| Scan | rendered top-down floor plan with ordinary symbols, no text (`data/scans/NNN.png`) |
| English | a natural description with no measurements, placing things by compass, by other objects, by in-front/behind, or from the doorway, worded differently each time |
| Klingon | the same facts in its own mix of those ways and its own spatial words (two degrees of distance, *naDev*/*pa'*), romanized and in pIqaD script |

A second, separate set gives the most charitable case: one lamp at 121 positions in an empty room, with the scan and both
descriptions carrying the same measurements (`scripts/scene_measured.py`).

Each model turns every input into a vector, and each input type's vectors are centred before any comparison. The tests:

- **Structural** (works across models). For each perspective, take the distances between all pairs of arrangements and
  check whether two perspectives rank those distances the same way (Spearman ρ), and whether they share each
  arrangement's 10 nearest neighbours (mutual 10-NN). The chance range comes from 1,000 shuffles. Spearman is also split
  into **where only** pairs (only the object's spot differs) and **what only** pairs (only the kind of object differs).
- **Direct** (inside one model only). Is the matching input nearer than all the non-matching ones? Run head-on and with a
  rotation fitted on the other arrangements (leave-one-out orthogonal Procrustes on 32 principal components).
- **Decoder** (one input type at a time). Can a cross-validated linear decoder read the object, the table's place and the
  object's position back out of the vectors?
- **Best possible.** A perfect reader of each description, which places the object at the centre of every spot the
  description fits. A check confirms that no description contradicts its own room.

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
.venv/bin/python scripts/scene.py           # renders data/scans/ and writes scripts/vlm/inputs.json
.venv/bin/python scripts/scene_measured.py  # the identical-data set: data/measured/scans/ and scripts/vlm/inputs_measured.json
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

Each run takes roughly 15–20 minutes and writes `data/embeddings_large/`. Add `measured` as a last argument to run the
identical-data set instead (about 6 minutes each), which writes `data/embeddings_measured/`. To try another vision-language model that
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
- `scripts/scene_measured.py`: the identical-data set (one lamp, measured descriptions)
- `scripts/vlm/embed_vlm.py`: large-model hidden states (mlx-vlm, Apple Silicon)
- `scripts/analyze.py`: centring, no-model baseline, structural, direct, decoder and best-possible tests for both sets,
  writes `data/results.json`
