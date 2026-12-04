"""The identical-data version: the most charitable case for Claim A.

One empty 6 m x 6 m room and one lamp at 121 positions (0.5 m grid). The scan and both descriptions carry the same
measurements in different notation:
  - scan:    a rendered top-down image (224 x 224)
  - english: "A lamp 5.0 meters from the north wall and 1.0 meters from the east wall."
  - klingon: the same distances in 'uj (0.348 m), with Klingon number words; and in pIqaD script with pIqaD digits

This is the same drawing and wording as the first run of this experiment, rebuilt so it can be re-tested with the
current methods. Running this file writes data/measured/scans/NNN.png and scripts/vlm/inputs_measured.json.
"""
from PIL import Image, ImageDraw

ROOM_M = 6.0
STEPS = [0.5 * i for i in range(1, 12)]  # 0.5 .. 5.5 m
POSITIONS = [(dn, de) for dn in STEPS for de in STEPS]  # (metres from north wall, metres from east wall)
UJ_M = 0.348  # one Klingon 'uj, in metres

IMG, MARGIN = 224, 16


def to_px(d_north, d_east):
    span = IMG - 2 * MARGIN
    return MARGIN + (ROOM_M - d_east) / ROOM_M * span, MARGIN + d_north / ROOM_M * span


def render_scan(d_north, d_east):
    """Top-down floor plan: grey floor, dark walls with a door gap on the south wall, a lamp."""
    im = Image.new("RGB", (IMG, IMG), (255, 255, 255))
    d = ImageDraw.Draw(im)
    lo, hi = MARGIN, IMG - MARGIN
    d.rectangle([lo, lo, hi, hi], fill=(236, 233, 226))
    w, c = 5, (40, 40, 40)
    d.line([lo, lo, hi, lo], fill=c, width=w)
    d.line([hi, lo, hi, hi], fill=c, width=w)
    d.line([lo, lo, lo, hi], fill=c, width=w)
    door_a, door_b = lo + 0.35 * (hi - lo), lo + 0.55 * (hi - lo)
    d.line([lo, hi, door_a, hi], fill=c, width=w)
    d.line([door_b, hi, hi, hi], fill=c, width=w)
    x, y = to_px(d_north, d_east)
    r = 11
    d.ellipse([x - r - 6, y - r - 6, x + r + 6, y + r + 6], fill=(255, 236, 170))
    d.ellipse([x - r, y - r, x + r, y + r], fill=(250, 200, 60), outline=(120, 80, 10), width=2)
    d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(120, 80, 10))
    return im


def english(d_north, d_east):
    return f"A lamp {d_north:.1f} meters from the north wall and {d_east:.1f} meters from the east wall."


DIGIT_WORDS = ["pagh", "wa'", "cha'", "wej", "loS", "vagh", "jav", "Soch", "chorgh", "Hut"]


def to_uj(metres):
    return round(metres / UJ_M, 1)


def klingon_number_words(value):
    whole, tenth = divmod(round(value * 10), 10)
    tens, ones = divmod(whole, 10)
    parts = []
    if tens:
        parts.append(DIGIT_WORDS[tens] + "maH")
    if ones or not tens:
        parts.append(DIGIT_WORDS[ones])
    return " ".join(parts) + " DoD " + DIGIT_WORDS[tenth]


def klingon(d_north, d_east):
    n, e = to_uj(d_north), to_uj(d_east)
    return (f"tlham tlhoy'vo' {klingon_number_words(n)} 'uj Hop wovmoHwI'. "
            f"chan tlhoy'vo' {klingon_number_words(e)} 'uj Hop.")


PIQAD_LETTERS = ["a", "b", "ch", "D", "e", "gh", "H", "I", "j", "l", "m", "n", "ng", "o", "p",
                 "q", "Q", "r", "S", "t", "tlh", "u", "v", "w", "y", "'"]
PIQAD = {k: chr(0xF8D0 + i) for i, k in enumerate(PIQAD_LETTERS)}
PIQAD_DIGITS = [chr(0xF8F0 + i) for i in range(10)]
PIQAD_STOP = chr(0xF8FE)


def to_piqad_word(word):
    out, i = [], 0
    while i < len(word):
        for size in (3, 2, 1):
            chunk = word[i:i + size]
            if chunk in PIQAD:
                out.append(PIQAD[chunk])
                i += size
                break
        else:
            raise ValueError(f"no pIqaD letter for {word[i:]!r}")
    return "".join(out)


def piqad_number(value):
    return "".join(PIQAD_DIGITS[int(c)] if c.isdigit() else c for c in f"{value:.1f}")


def klingon_piqad(d_north, d_east):
    n, e = to_uj(d_north), to_uj(d_east)
    words = lambda text: " ".join(to_piqad_word(t) for t in text.split())
    return (words("tlham tlhoy'vo'") + " " + piqad_number(n) + " " + words("'uj Hop wovmoHwI'") + PIQAD_STOP + " "
            + words("chan tlhoy'vo'") + " " + piqad_number(e) + " " + words("'uj Hop") + PIQAD_STOP)


PERSPECTIVES = {"english": english, "klingon": klingon, "klingon_piqad": klingon_piqad}


if __name__ == "__main__":
    import json
    import shutil
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    scans = root / "data" / "measured" / "scans"
    shutil.rmtree(scans, ignore_errors=True)
    scans.mkdir(parents=True)
    for i, p in enumerate(POSITIONS):
        render_scan(*p).save(scans / f"{i:03d}.png", optimize=True)
    texts = {k: [fn(*p) for p in POSITIONS] for k, fn in PERSPECTIVES.items()}
    (root / "scripts" / "vlm" / "inputs_measured.json").write_text(json.dumps(texts, ensure_ascii=False))
    print(f"wrote {len(POSITIONS)} scans and inputs_measured.json")
