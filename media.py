"""Stills and GIFs for the README, cut from the film.

    python media.py            writes docs/stills/shot1..5.jpg and docs/net-*.gif
    python media.py --only gif  (or --only stills)

Needs the film (`goal-net-peil28.mp4`) next to this file, and ffmpeg (the same one render.py uses).
The stills are the slow-motion moment of each shot, where the film's own readout shows how far the net went.
"""
import os, subprocess, sys
from render import ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))
FILM = os.path.join(HERE, "goal-net-peil28.mp4")
DOCS = os.path.join(HERE, "docs")
STILLS = os.path.join(DOCS, "stills")

# (shot number, seconds into the film) - the replay of each shot, at its deepest push
FRAMES = [(1, 5.40), (2, 12.20), (3, 19.80), (4, 26.70), (5, 33.40)]
# (name, start seconds, length seconds, width, fps, colours): one slow-motion replay per shot.
# Each replay is cut into the film with a 0.7 s "PEIL 28" wipe that ends 0.35 s after the cut, so start after it:
# the nets are hit at 4.45, 11.15, 18.54 and 25.34 s; shot 5 hits the bar at 31.85 s and the net at 32.50 s.
GIFS = [("net-top-corner", 4.02, 3.2, 480, 15, 128), ("net-low-drive", 10.72, 3.2, 440, 14, 128),
        ("net-soft-finish", 18.10, 3.2, 440, 14, 128), ("net-side-netting", 24.90, 3.2, 440, 14, 128),
        ("net-crossbar", 31.42, 3.6, 440, 14, 128)]
DITHER = "none"     # the twine is thin, so the pixels and the colours matter more than dithering; about 2 to 3 MB a GIF


def stills():
    os.makedirs(STILLS, exist_ok=True)
    for n, t in FRAMES:
        out = os.path.join(STILLS, f"shot{n}.jpg")
        subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t}", "-i", FILM,
                        "-frames:v", "1", "-vf", f"scale=960:-2:flags=lanczos", "-q:v", "3", out], check=True)
        print(f"shot{n}.jpg  t={t:.2f}s  {os.path.getsize(out) // 1024} kB")


def gifs():
    os.makedirs(DOCS, exist_ok=True)
    for name, start, length, width, fps, colours in GIFS:
        out = os.path.join(DOCS, f"{name}.gif")
        palette = ("split[a][b];[a]palettegen=max_colors=%d:stats_mode=diff[p];"
                   "[b][p]paletteuse=dither=%s:diff_mode=rectangle" % (colours, DITHER))
        vf = f"fps={fps},scale={width}:-2:flags=lanczos,{palette}"
        subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start}", "-t", f"{length}",
                        "-i", FILM, "-vf", vf, "-loop", "0", out], check=True)
        print(f"{name}.gif  {start:.2f}s +{length}s  {os.path.getsize(out) // 1024} kB")


if __name__ == "__main__":
    what = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else "all"
    if what in ("all", "stills"): stills()
    if what in ("all", "gif"): gifs()
