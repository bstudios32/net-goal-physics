"""YouTube thumbnail for the net film: one frame drawn by render.py, composed at 1280x720.

    python thumbnail.py [--out DIR]

The picture is shot 1 (26 m/s into the top corner) from its slow-motion replay camera, a beat after
the hit while the net is at its deepest (105 cm): replay twine turns gold where the ball pushes it out.
Type is the film's own: Roboto, ink slabs, paper and gold, the PEIL 28 wordmark.

Writes thumbnail.jpg / thumbnail.png (the pick) and alternates/ (two other line treatments).
"""
import os, sys
import numpy as np, cv2
from PIL import Image
import render as R

OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(R.HERE, "upload")
W, H = 1280, 720
SHOT, AFTER, CAM_K = 0, 0.26, 0.0            # scenarios[0]; seconds after the hit; replay-camera drift


def frame():
    """The clean picture (no lower third, no counters), 1280x720 BGR."""
    R.paint()
    film = R.Film()
    tr, net = film.tracks[SHOT], film.nets[SHOT]
    cam = R.view(R.REPLAY[SHOT], CAM_K)
    img = R.scene(cam, tr, net, tr.goal + AFTER, 0.004, True)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def headline(img, lines, size=66, bottom=40, pad_l=40, pad_r=58, h=86, gap=8):
    """Ink slabs at the left edge, one per line, paper over gold (the channel's thumbnail treatment)."""
    items = [(R.text(s, size, col), col) for s, col in lines]
    y = H - bottom - h
    for item, col in reversed(items):
        a, _ = item; w = a.shape[1]
        R.slab(img, 0, y, max(w, 320) + pad_l + pad_r, h, R.INK, 0.93)
        R.slab(img, 0, y, 8, h, R.GOLD)
        R.put(img, item, pad_l, y + (h - a.shape[0]) // 2)
        y -= h + gap


def brand(img, tag="SLOW MOTION"):
    """PEIL 28 wordmark top-left (gold rule, slanted paper type) and a small gold tag top-right."""
    m = R.text("PEIL 28", 46, R.PAPER, slant=0.2)
    h = m[0].shape[0]
    R.slab(img, 40, 34, 7, h, R.GOLD)
    R.put(img, m, 60, 34)
    t = R.text(tag, 28, R.GOLD)
    tw, th = t[0].shape[1] + 44, 48
    R.slab(img, W - 40 - tw, 34, tw, th, R.INK, 0.93)
    R.slab(img, W - 40 - 7, 34, 7, th, R.GOLD)
    R.put(img, t, W - 40 - tw + 26, 34 + (th - t[0].shape[0]) // 2)


def save(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im = Image.fromarray(img[..., ::-1])
    im.save(path.replace(".jpg", ".png"))
    im.save(path, quality=92, optimize=True, progressive=True)
    print("wrote", path, os.path.getsize(path) // 1024, "kB")


def build():
    base = frame()
    picks = [
        ("thumbnail.jpg", [("26 m/s, TOP CORNER", R.PAPER), ("NET BENDS 105 cm", R.GOLD)], "SLOW MOTION"),
        ("alternates/alt_question.jpg", [("HOW FAR CAN A GOAL NET STRETCH?", R.PAPER), ("105 cm", R.GOLD)], "SLOW MOTION"),
        ("alternates/alt_short.jpg", [("A 26 m/s SHOT", R.PAPER), ("AND A 105 cm BOW", R.GOLD)], "0.18x"),
    ]
    for name, lines, tag in picks:
        img = base.copy()
        brand(img, tag)
        headline(img, lines, size=66 if len(lines[0][0]) < 26 else 54)
        save(img, os.path.join(OUT, name))


if __name__ == "__main__":
    build()
