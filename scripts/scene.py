"""The scenes: one furnished 6 m x 6 m room, many arrangements.

Fixed:   a bed against the north wall (west side), a door in the south wall, a window in the east wall.
Big:     a table, in one of four places.
Small:   a lamp, a plant or a chair, on a 5 x 5 grid of spots not covered by the bed or the table, nor in the doorway.
         A chair also faces one of four directions.

For each scene this module produces three perspectives:
  - scan:    a rendered top-down floor plan (no text in the image)
  - english: a natural description, with no quantities, worded in one of several ways
  - klingon: the same facts in Klingon (romanized), and the same sentence in pIqaD script

Coordinates: x = metres from the west wall (east is +x), y = metres from the north wall (south is +y).
They are the tester's ground truth: no model ever sees them.
"""
import math
import random

from PIL import Image, ImageDraw

ROOM = 6.0
BED = (0.15, 0.1, 2.15, 2.3)          # x0, y0, x1, y1; head against the north wall
DOOR = (2.4, 3.4)                      # x-span of the opening in the south wall
WINDOW = (2.0, 4.0)                    # y-span of the window in the east wall
TABLES = {                             # name: (cx, cy, width, depth)
    "middle": (3.0, 3.0, 1.6, 1.0),
    "window": (4.9, 3.0, 1.0, 1.6),
    "southwest": (1.3, 4.7, 1.6, 1.0),
    "northeast": (4.3, 1.0, 1.6, 1.0),
}
GRID = [0.6, 1.8, 3.0, 4.2, 5.4]
TYPES = ["lamp", "plant", "chair"]
FACING = {"north": (0, -1), "east": (1, 0), "south": (0, 1), "west": (-1, 0)}
CLEAR = 0.35  # small objects keep this far from the bed and the table


def table_rect(name):
    cx, cy, w, d = TABLES[name]
    return (cx - w / 2, cy - d / 2, cx + w / 2, cy + d / 2)


def inside(x, y, r, pad=0.0):
    return r[0] - pad <= x <= r[2] + pad and r[1] - pad <= y <= r[3] + pad


def build_scenes():
    scenes = []
    for t in TABLES:
        for kind in TYPES:
            for y in GRID:
                for x in GRID:
                    in_doorway = DOOR[0] <= x <= DOOR[1] and y > ROOM - 1.0
                    if inside(x, y, BED, CLEAR) or inside(x, y, table_rect(t), CLEAR) or in_doorway:
                        continue
                    s = {"table": t, "type": kind, "x": x, "y": y, "facing": None}
                    if kind == "chair":
                        s["facing"] = random.Random(f"{t}{x}{y}").choice(list(FACING))
                    scenes.append(s)
    return scenes


SCENES = build_scenes()
DEFAULT = SCENES.index(next(s for s in SCENES if s["table"] == "middle" and s["type"] == "lamp"
                            and s["x"] == 4.2 and s["y"] == 5.4))

# ---------------------------------------------------------------- scan

IMG, MARGIN = 448, 24
SCALE = (IMG - 2 * MARGIN) / ROOM


def px(x, y):
    return MARGIN + x * SCALE, MARGIN + y * SCALE


def render_scan(s):
    im = Image.new("RGB", (IMG, IMG), (255, 255, 255))
    d = ImageDraw.Draw(im)
    wall, w = (45, 45, 45), 8
    d.rectangle([*px(0, 0), *px(ROOM, ROOM)], fill=(238, 232, 220))
    # walls, with a door gap (and its swing) in the south wall and a window in the east wall
    d.line([*px(0, 0), *px(ROOM, 0)], fill=wall, width=w)
    d.line([*px(0, 0), *px(0, ROOM)], fill=wall, width=w)
    d.line([*px(0, ROOM), *px(DOOR[0], ROOM)], fill=wall, width=w)
    d.line([*px(DOOR[1], ROOM), *px(ROOM, ROOM)], fill=wall, width=w)
    door_r = (DOOR[1] - DOOR[0]) * SCALE
    hx, hy = px(DOOR[0], ROOM)
    d.arc([hx - door_r, hy - door_r, hx + door_r, hy + door_r], 270, 360, fill=(120, 120, 120), width=2)
    d.line([hx, hy, hx, hy - door_r], fill=(120, 120, 120), width=3)
    d.line([*px(ROOM, 0), *px(ROOM, WINDOW[0])], fill=wall, width=w)
    d.line([*px(ROOM, WINDOW[1]), *px(ROOM, ROOM)], fill=wall, width=w)
    wx, wy0 = px(ROOM, WINDOW[0]); _, wy1 = px(ROOM, WINDOW[1])
    d.rectangle([wx - 4, wy0, wx + 4, wy1], fill=(200, 228, 245), outline=wall, width=2)
    d.line([wx, wy0, wx, wy1], fill=wall, width=1)
    # bed: frame, blanket, two pillows at the head
    d.rounded_rectangle([*px(BED[0], BED[1]), *px(BED[2], BED[3])], radius=6, fill=(170, 190, 215), outline=(70, 80, 100), width=2)
    d.rectangle([*px(BED[0] + 0.05, BED[1] + 0.6), *px(BED[2] - 0.05, BED[3] - 0.05)], fill=(120, 145, 185))
    for x0 in (BED[0] + 0.15, BED[0] + 1.05):
        d.rounded_rectangle([*px(x0, BED[1] + 0.12), *px(x0 + 0.8, BED[1] + 0.48)], radius=5, fill=(250, 250, 250), outline=(150, 150, 150))
    # table
    tr = table_rect(s["table"])
    d.rounded_rectangle([*px(tr[0], tr[1]), *px(tr[2], tr[3])], radius=4, fill=(176, 128, 82), outline=(100, 66, 36), width=3)
    # the small object
    cx, cy = px(s["x"], s["y"])
    if s["type"] == "lamp":
        r = 0.28 * SCALE
        d.ellipse([cx - r * 1.6, cy - r * 1.6, cx + r * 1.6, cy + r * 1.6], fill=(255, 240, 185))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(245, 196, 70), outline=(120, 80, 10), width=3)
        d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(120, 80, 10))
    elif s["type"] == "plant":
        for k in range(7):
            a = k * 2 * math.pi / 7
            lx, ly = cx + math.cos(a) * 0.25 * SCALE, cy + math.sin(a) * 0.25 * SCALE
            d.ellipse([lx - 11, ly - 11, lx + 11, ly + 11], fill=(70, 140, 60), outline=(40, 90, 35))
        r = 0.14 * SCALE
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(150, 90, 55), outline=(90, 50, 30), width=2)
    else:  # chair: seat plus a backrest on the side opposite to where it faces
        h = 0.25 * SCALE
        d.rounded_rectangle([cx - h, cy - h, cx + h, cy + h], radius=4, fill=(110, 140, 120), outline=(50, 70, 60), width=3)
        fx, fy = FACING[s["facing"]]
        bx, by = cx - fx * h, cy - fy * h
        if fx:
            d.rectangle([bx - 5, cy - h, bx + 5, cy + h], fill=(50, 70, 60))
        else:
            d.rectangle([cx - h, by - 5, cx + h, by + 5], fill=(50, 70, 60))
    return im


# ---------------------------------------------------------------- facts (shared by both languages)

def rect_dist(x, y, r):
    dx = max(r[0] - x, 0, x - r[2]); dy = max(r[1] - y, 0, y - r[3])
    return math.hypot(dx, dy)


def landmarks(s):
    """Where each reference object is, as a rectangle (points are zero-size rectangles)."""
    tr = table_rect(s["table"])
    return {"bed": BED, "table": tr, "door": (DOOR[0], ROOM, DOOR[1], ROOM), "window": (ROOM, WINDOW[0], ROOM, WINDOW[1])}


VIEWER = (2.9, ROOM)  # someone standing in the doorway, looking north into the room


def facts(s):
    """Every way the small object's place can be stated. Each language picks its own mix per scene.

    room:   compass/room frame - corner, wall, side, middle
    object: relative to another object - between two things, beside one, across the room from one
    depth:  in front of / behind the table or bed, as seen from the door
    viewer: from the doorway - near, partway in or far, and left, right or straight ahead
    faces:  for a chair, what it faces (an object, or a direction)
    """
    x, y = s["x"], s["y"]
    ns = "north" if y < 2 else "south" if y > 4 else None
    ew = "west" if x < 2 else "east" if x > 4 else None
    if ns and ew:
        room = ("corner", f"{ns}{ew}")
    elif not ns and not ew:
        room = ("middle", None)
    else:
        side = ns or ew
        room = ("wall" if min(x, ROOM - x, y, ROOM - y) < 1.0 else "side", side)
    lm = landmarks(s)
    dist = {k: rect_dist(x, y, r) for k, r in lm.items()}
    obj = None
    close = [k for k in sorted(dist, key=dist.get) if dist[k] < 1.9]
    for i, a in enumerate(close):
        for b in close[i + 1:]:
            va, vb = centre(lm[a]), centre(lm[b])
            if obj is None and angle((va[0] - x, va[1] - y), (vb[0] - x, vb[1] - y)) > 120:
                obj = ("between", a, b)
    nearest = min(dist, key=dist.get)
    if obj is None and dist[nearest] < 1.0:
        obj = ("near", nearest)
    if obj is None and max(dist.values()) > 3.5:
        obj = ("far", max(dist, key=dist.get))
    depth = None
    for k in ("table", "bed"):
        r = lm[k]
        if depth is None and r[0] - 0.3 <= x <= r[2] + 0.3 and dist[k] < 2.0:
            depth = ("behind" if y < r[1] else "front", k)
    from_door = math.hypot(x - VIEWER[0], y - VIEWER[1])
    viewer = ("near" if from_door < 2.6 else "mid" if from_door < 4.2 else "far",
              "left" if x < 2.2 else "right" if x > 3.6 else "ahead")
    faces = None
    if s["facing"]:
        fx, fy = FACING[s["facing"]]
        cands = [(dist[k], k) for k, r in lm.items() if angle((fx, fy), (centre(r)[0] - x, centre(r)[1] - y)) < 40]
        faces = ("object", min(cands)[1]) if cands else ("direction", s["facing"])
    return {"room": room, "object": obj, "depth": depth, "viewer": viewer, "faces": faces}


def choose_frames(f, rng):
    """One or two ways of placing the small object."""
    available = [k for k in ("room", "object", "depth", "viewer") if f[k]]
    return rng.sample(available, 2 if len(available) > 1 and rng.random() < 0.6 else 1)


def centre(r):
    return ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)


def angle(u, v):
    nu, nv = math.hypot(*u), math.hypot(*v)
    if nu == 0 or nv == 0:
        return 0.0
    c = max(-1, min(1, (u[0] * v[0] + u[1] * v[1]) / (nu * nv)))
    return math.degrees(math.acos(c))


# ---------------------------------------------------------------- English

EN_OBJ = {"lamp": ["a floor lamp", "a lamp", "a standing lamp"],
          "plant": ["a potted plant", "a plant", "a leafy houseplant"],
          "chair": ["a chair", "a wooden chair", "a single chair"]}
EN_THE = {"bed": "the bed", "table": "the table", "door": "the door", "window": "the window"}
EN_TABLE = {"middle": ["stands in the middle of the room", "is straight ahead as you walk in"],
            "window": ["stands under the window", "is pushed against the east wall, by the window",
                       "is on your right, by the window"],
            "southwest": ["fills the south-west corner", "is on your left, just inside the door"],
            "northeast": ["stands in the north-east corner", "is over on the right, at the far end"]}
EN_CONTEXT = ["The bed is against the north wall, on the west side.",
              "A bed stands with its head to the north wall. The door is in the south wall and the window faces east.",
              "Coming in through the door, the bed is at the far end on your left and the window is on your right.",
              "", ""]


def en_place(frame, f, r):
    if frame == "room":
        kind, where = f["room"]
        if kind == "corner":
            return f"in the {where[:5]}-{where[5:]} corner"
        if kind == "middle":
            return r.choice(["in the middle of the room", "out in the open, in the centre of the room"])
        return f"against the {where} wall" if kind == "wall" else f"on the {where} side of the room"
    if frame == "object":
        kind, *what = f["object"]
        if kind == "between":
            return f"between {EN_THE[what[0]]} and {EN_THE[what[1]]}"
        if kind == "near":
            n = EN_THE[what[0]]
            return r.choice([f"next to {n}", f"close to {n}", f"right beside {n}"])
        return f"across the room from {EN_THE[what[0]]}"
    if frame == "depth":
        kind, what = f["depth"]
        if kind == "behind":
            return f"on the far side of {EN_THE[what]}"
        return r.choice([f"in front of {EN_THE[what]}", f"on the near side of {EN_THE[what]}"])
    prox, side = f["viewer"]
    side_s = {"left": "on your left as you walk in", "right": "on your right as you walk in",
              "ahead": "straight ahead from the door"}[side]
    return f"{side_s}, {dict(near='close to the door', mid='partway into the room', far='at the far end')[prox]}"


def en_facing(f, r):
    kind, what = f["faces"]
    if kind == "object":
        return r.choice([f"facing {EN_THE[what]}", f"turned toward {EN_THE[what]}"])
    viewer = {"south": "facing the doorway", "north": "facing away from the door",
              "east": "turned to the right as seen from the door", "west": "turned to the left as seen from the door"}
    return r.choice([f"facing {what}", viewer[what]])


def stated(i, lang):
    """Which facts description i states about the small object, in the given language ("english" or "klingon").

    Replays the same random choices english()/klingon() make. Returns the chosen ways of placing the object, each with
    its value, plus the facing for a chair. The kind of object and the table's place are always stated. Klingon has two
    degrees of distance from the doorway, so its "mid" and "far" read the same.
    """
    s, f = SCENES[i], facts(SCENES[i])
    r = random.Random(f"{'en' if lang == 'english' else 'kl'}{i}")
    if lang == "english":
        r.choice(EN_OBJ[s["type"]])
    out = {fr: f[fr] for fr in choose_frames(f, r)}
    if lang != "english" and "viewer" in out:
        out["viewer"] = ("near" if out["viewer"][0] == "near" else "far", out["viewer"][1])
    if f["faces"]:
        out["faces"] = f["faces"]
    return out


def english(i):
    s = SCENES[i]
    r = random.Random(f"en{i}")
    f = facts(s)
    obj = r.choice(EN_OBJ[s["type"]])
    place = " and ".join(en_place(fr, f, r) for fr in choose_frames(f, r))
    face = f", {en_facing(f, r)}" if f["faces"] else ""
    form = r.randrange(3)
    if form == 0:
        obj_s = f"{obj.capitalize()} is {place}{face}."
    elif form == 1:
        obj_s = f"{place[0].upper() + place[1:]} there is {obj}{face}."
    else:
        obj_s = f"You'll find {obj} {place}{face}."
    table = f"The table {r.choice(EN_TABLE[s['table']])}."
    parts = [table, obj_s] if r.random() < 0.5 else [obj_s, table]
    ctx = r.choice(EN_CONTEXT)
    return " ".join([ctx] + parts if ctx else parts)


# ---------------------------------------------------------------- Klingon
# Best-effort Klingon, unverified by a speaker. Pattern "<place>Daq <thing> tu'lu'" = "at <place> there is <thing>".
# The same mix of ways of placing things as English, in Klingon's own words, chosen independently of the English:
#   compass:  tlham north, chan east, 'ev west; the south wall is "lojmIt tlhoy'" (the door wall), as no common word for
#             south is used
#   objects:  retlh area beside, joj area between, Sum be near, Hop be far, tlhop area in front, 'em area behind
#   doorway:  "lojmItDaq jIQam" I stand in the doorway; naDev hereabouts / pa' thereabouts (Klingon's two degrees of
#             distance), poS left, nIH right, tlhopwIj my front
# Other words: wovmoHwI' lamp, poch plant, quS chair, raS table, QongDaq bed, lojmIt door, Qorwagh window, tlhoy' wall,
# pa' room, botlh middle, Dop side, bej watch (used for "faces"), mu- "(it) ... me".

KL_OBJ = {"lamp": "wovmoHwI'", "plant": "poch", "chair": "quS"}
KL_THE = {"bed": "QongDaq", "table": "raS", "door": "lojmIt", "window": "Qorwagh"}
KL_DIR = {"north": "tlham", "east": "chan", "west": "'ev", "south": "lojmIt"}
KL_WALL = {k: f"{v} tlhoy'" for k, v in KL_DIR.items()}
KL_STAND = "lojmItDaq jIQam."
KL_NEAR_FAR = {"near": "naDev", "mid": "pa'", "far": "pa'"}  # Klingon has two degrees here, English three
KL_SIDE = {"left": "poSDaq", "right": "nIHDaq", "ahead": "tlhopwIjDaq"}
KL_DEPTH = {"behind": "'emDaq", "front": "tlhopDaq"}
KL_FACE_DIR = {"south": "mubej quS.", "north": "pa' bej quS.", "east": "nIH bej quS.", "west": "poS bej quS."}
KL_TABLE = {"middle": [("pa' botlhDaq", False), ("pa' tlhopwIjDaq", True)],
            "window": [("Qorwagh retlhDaq", False), ("chan tlhoy' retlhDaq", False), ("nIHDaq Qorwagh retlhDaq", True)],
            "southwest": [("lojmIt tlhoy' 'ev tlhoy' je retlhDaq", False), ("naDev poSDaq", True)],
            "northeast": [("tlham tlhoy' chan tlhoy' je retlhDaq", False), ("pa' nIHDaq", True)]}
KL_CONTEXT = [("tlham tlhoy' retlhDaq QongDaq tu'lu'.", False),
              ("tlham tlhoy' retlhDaq QongDaq tu'lu'. chan tlhoy'Daq Qorwagh tu'lu'.", False),
              ("pa' poSDaq QongDaq tu'lu'. nIHDaq Qorwagh tu'lu'.", True), ("", False), ("", False)]
# second element: the phrase speaks from the doorway, so the text needs "lojmItDaq jIQam." first


def kl_place(frame, f, obj):
    if frame == "room":
        kind, where = f["room"]
        if kind == "corner":
            place = f"{KL_WALL[where[:5]]} {KL_WALL[where[5:]]} je retlhDaq"
        elif kind == "middle":
            place = "pa' botlhDaq"
        elif kind == "side":
            place = f"pa' {KL_DIR[where]} DopDaq"
        else:
            place = f"{KL_WALL[where]} retlhDaq"
        return f"{place} {obj} tu'lu'."
    if frame == "object":
        kind, *what = f["object"]
        if kind == "between":
            return f"{KL_THE[what[0]]} {KL_THE[what[1]]} je jojDaq {obj} tu'lu'."
        return f"{KL_THE[what[0]]} {'Sum' if kind == 'near' else 'Hop'} {obj}."
    if frame == "depth":
        kind, what = f["depth"]
        return f"{KL_THE[what]} {KL_DEPTH[kind]} {obj} tu'lu'."
    prox, side = f["viewer"]
    return f"{KL_NEAR_FAR[prox]} {KL_SIDE[side]} {obj} tu'lu'."


def klingon(i):
    s = SCENES[i]
    r = random.Random(f"kl{i}")
    f = facts(s)
    obj = KL_OBJ[s["type"]]
    frames = choose_frames(f, r)
    viewer = "viewer" in frames
    obj_s = [kl_place(fr, f, obj) for fr in frames]
    if f["faces"]:
        kind, what = f["faces"]
        if kind == "object":
            obj_s.append(f"{KL_THE[what]} bej {obj}.")
        elif r.random() < 0.5:
            obj_s.append(f"{KL_WALL[what]} bej {obj}.")
        else:
            viewer = True
            obj_s.append(KL_FACE_DIR[what])
    place, table_view = r.choice(KL_TABLE[s["table"]])
    table = f"{place} raS tu'lu'."
    ctx, ctx_view = r.choice(KL_CONTEXT)
    viewer = viewer or table_view or ctx_view
    parts = [table] + obj_s if r.random() < 0.5 else obj_s + [table]
    return " ".join(([KL_STAND] if viewer else []) + ([ctx] if ctx else []) + parts)


# pIqaD, as encoded in the ConScript Unicode Registry (private-use area U+F8D0..U+F8FF).
PIQAD_LETTERS = ["a", "b", "ch", "D", "e", "gh", "H", "I", "j", "l", "m", "n", "ng", "o", "p",
                 "q", "Q", "r", "S", "t", "tlh", "u", "v", "w", "y", "'"]
PIQAD = {k: chr(0xF8D0 + i) for i, k in enumerate(PIQAD_LETTERS)}
PIQAD_PUNCT = {".": chr(0xF8FE), ",": chr(0xF8FD), " ": " "}


def to_piqad(text):
    out, i = [], 0
    while i < len(text):
        if text[i] in PIQAD_PUNCT:
            out.append(PIQAD_PUNCT[text[i]]); i += 1
            continue
        for size in (3, 2, 1):  # longest match first: tlh, then ch/gh/ng, then single letters
            chunk = text[i:i + size]
            if chunk in PIQAD:
                out.append(PIQAD[chunk]); i += size
                break
        else:
            raise ValueError(f"no pIqaD letter for {text[i:]!r}")
    return "".join(out)


def klingon_piqad(i):
    return to_piqad(klingon(i))


PERSPECTIVES = {"english": english, "klingon": klingon, "klingon_piqad": klingon_piqad}


if __name__ == "__main__":
    # Write the inputs every model reads: data/scans/NNN.png and scripts/vlm/inputs.json (rows in SCENES order).
    import json
    import shutil
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    scans = root / "data" / "scans"
    shutil.rmtree(scans, ignore_errors=True)
    scans.mkdir(parents=True)
    for i, s in enumerate(SCENES):
        render_scan(s).save(scans / f"{i:03d}.png", optimize=True)
    texts = {k: [fn(i) for i in range(len(SCENES))] for k, fn in PERSPECTIVES.items()}
    (root / "scripts" / "vlm" / "inputs.json").write_text(json.dumps(texts, ensure_ascii=False))
    print(f"wrote {len(SCENES)} scans and inputs.json")
