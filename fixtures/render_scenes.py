"""Draw original, schematic hazard diagrams used solely by the frontend preview."""
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw

OUTPUT = Path(__file__).resolve().parents[1] / "assets" / "scenes"


def render(scene):
    rng = Random(34)
    picture = Image.new("RGB", (900, 520), "#465c48")
    canvas = ImageDraw.Draw(picture, "RGBA")
    for _ in range(3200):
        x, y = rng.randrange(900), rng.randrange(520)
        canvas.ellipse((x, y, x + 15, y + 10), rng.choice(["#9eaa6020", "#14342c30"]))
    for y in [0, 316]:
        for x in [0, 155, 310, 580, 740]:
            canvas.rectangle((x, y, x + 146, y + 200), "#7a825b", "#9c9b71", 4)
    for line in [[(-10, 257), (930, 257)], [(520, -10), (520, 530)]]:
        for width, color in ((116, "#acaa96"), (92, "#434f58"), (80, "#bfc4b2"), (76, "#4f5a62")):
            canvas.line(line, color, width)
    for i in range(0, 900, 45):
        if not 430 < i < 580:
            canvas.line((i, 257, i + 24, 257), "#e3dfc9", 3)
        if not 180 < i < 310:
            canvas.line((520, i, 520, i + 24), "#e3dfc9", 3)
    roofs = [(40, 68), (179, 63), (329, 82), (601, 60), (761, 89),
             (15, 355), (185, 390), (327, 375), (595, 368), (766, 369)]
    for i, (x, y) in enumerate(roofs):
        light, dark = rng.choice([("#bccbd3", "#95a4ae"), ("#bc8065", "#925d49"), ("#7895a9", "#587588")])
        canvas.rectangle((x + 8, y + 10, x + 126, y + 94), "#11222399")
        canvas.rectangle((x, y, x + 117, y + 84), light, "#e7e6d9", 2)
        canvas.rectangle((x + 1, y + 42, x + 116, y + 83), dark)
        for offset in range(4, 116, 7):
            canvas.line((x + offset, y, x + offset, y + 83), "#22222223", 2)
        if (scene == "wind" and i in (1, 2, 5, 6, 8)) or (scene == "debris" and i == 2):
            canvas.polygon([(x, y), (x + 94, y), (x + 60, y + 20), (x + 85, y + 48),
                            (x + 26, y + 41), (x, y + 64)], "#55382e")
            for offset in range(10, 74, 15):
                canvas.line((x + offset, y, x + offset, y + 36), "#ba9166", 5)
    rng.seed(17)
    for _ in range(340):
        x, y = rng.randrange(950), rng.randrange(535)
        if abs(x - 520) < 64 or abs(y - 257) < 66:
            continue
        if any(a - 14 < x < a + 130 and b - 16 < y < b + 90 for a, b in roofs):
            continue
        r = rng.randrange(8, 25)
        canvas.ellipse((x - r + 6, y - r + 8, x + r + 6, y + r + 8), "#152b2875")
        canvas.ellipse((x - r, y - r, x + r, y + r), rng.choice(["#2c543b", "#355e3a", "#436f45"]))
        canvas.ellipse((x - r, y - r, x + r // 2, y + r // 2), "#a9cd7138")
    if scene in ("pool", "water"):
        for _ in range(220):
            x = rng.randrange(900) if scene == "water" else rng.randrange(240, 640)
            y = rng.randrange(160, 310) if scene == "water" else rng.randrange(282, 309)
            r = rng.randrange(30, 110) if scene == "water" else rng.randrange(8, 22)
            canvas.ellipse((x - r, y - r * .6, x + r, y + r * .6), "#4386a694")
            canvas.line((x, y, x + 16, y), "#bde7ee60", 2)
    if scene == "slide":
        canvas.polygon([(208, 0), (706, 0), (601, 135), (565, 276), (483, 348),
                        (344, 280), (391, 196)], "#916a47")
        for _ in range(360):
            x, y = rng.gauss(465, 64), rng.randrange(313)
            r = rng.randrange(2, 13)
            canvas.ellipse((x - r, y - r, x + r, y + r), rng.choice(["#b58658", "#755138", "#926943"]))
    if scene in ("wind", "debris", "clear"):
        for _ in range({"wind": 96, "debris": 46, "clear": 5}[scene]):
            x, y = rng.gauss(320, 101), rng.gauss(206, 42)
            canvas.line((x, y, x + rng.randrange(-28, 30), y + rng.randrange(2, 24)),
                        rng.choice(["#50392b", "#375338", "#cbbea2"]), rng.randrange(3, 14))
    picture.save(OUTPUT / f"{scene}.png", optimize=True)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in ("before", "wind", "water", "pool", "clear", "debris", "slide"):
        render(name)
