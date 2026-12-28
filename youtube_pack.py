"""YouTube upload pack for the net film: title, description with chapters, tags, pinned comment, checklist, README.

    python youtube_pack.py [--out DIR]        default: net-opensource/upload (thumbnail.py writes the pictures there)

Chapters are computed from track.py's own timeline (TITLE, then live + replay per shot, then END), so re-run this
after any edit to the film. YouTube needs three chapters or more and every chapter at least 10 s long; the film is
38 s, so the five shots are grouped until each chapter clears 10 s. This script refuses to write if they do not.
"""
import os, sys
import sim as S
from track import Track, timeline, FPS, TITLE as TITLE_CARD, END

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(HERE, "upload")
FILM = os.path.join(HERE, "goal-net-peil28.mp4")


def mmss(t):
    t = int(round(t)); return f"{t // 60}:{t % 60:02d}"


def chapters_from_timeline():
    """Three chapters, each >= 10 s: title + shot 1 | shot 2 replay + shot 3 | shots 4 and 5 + end card."""
    tracks = [Track(s) for s in S.SCENARIOS]
    cuts, total = timeline(tracks)
    start = {(i, kind): f0 / FPS for f0, kind, i, _ in cuts}
    marks = [
        (0.0, "Title, and 26 m/s into the top corner: live, then slow motion"),
        (start[(1, "replay")], "Low drive at 20 m/s, and a soft finish under the bar"),
        (start[(3, "live")], "Side netting at 22 m/s, and in off the crossbar"),
    ]
    ends = [marks[1][0], marks[2][0], total / FPS]
    for (t, name), e in zip(marks, ends):
        if e - t < 10.0:
            raise SystemExit(f"chapter too short for YouTube ({e - t:.1f} s): {name}; regroup the shots")
    return marks, total / FPS, cuts


TITLE = "A Goal Net Is One Piece of Cloth — Five Shots in Slow Motion"

ALT_TITLES = [
    "Watch a Goal Net Absorb 94 km/h in Slow Motion",
    "Why a Top-Corner Shot Moves the Whole Net (Slow-Motion Physics)",
    "One Piece of Cloth: the Physics of a Goal Net in Slow Motion",
    "I Rebuilt My Game's Goal Net Physics in Python — Five Shots at 0.18×",
    "Goal Net Physics, No Game Engine: Five Shots in Slow Motion",
    "What 0.18× Speed Shows You About a Goal Net",
]

TAGS = ("goal net physics, goal net, cloth simulation, verlet integration, verlet cloth, soft body physics, "
        "python physics, python simulation, numpy, opencv, slow motion, slow motion football, football physics, "
        "soccer goal net, gaa, gaelic football, game physics, physics programming, constraint solver, "
        "game dev port, unity to python, procedural render, 60 fps, python graphics, simulation devlog")

PINNED = """Which shot should we run next: a chip off the underside of the bar, a ball rolling into the mouth of the net, or one that clips the post first?

Every number on screen (105 cm, 84 cm, 28 cm, 30 cm, 52 cm) is read straight out of the simulation log. If one of them does not match what you see in the film, reply here and we will check it."""

DESCRIPTION = """Five shots at a goal net, each at full speed and then in slow motion from its own camera: 26 m/s into the top corner, a low drive, a soft finish, side netting, and one in off the crossbar.

Nothing here is filmed or keyframed. The net is one piece of cloth solved with Verlet integration at 120 steps a second, the ball pushes it and is caught by it, and every frame is drawn in Python with numpy and OpenCV. No game engine.

WHAT THE FIVE SHOTS DO
- 26 m/s (94 km/h), 2 m up inside the far post: the back net takes 105 cm, the deepest of the five
- 20 m/s (72 km/h), low and central: 84 cm, and the ball drops straight down off the pocket
- 9 m/s (32 km/h), dropping under the bar: only 28 cm, and the ball drops dead and settles at the back of the net
- 22 m/s (79 km/h), wide from the right: the side netting gives 30 cm sideways
- 24 m/s (86 km/h), rising: the crossbar turns it down, it still reaches the net at 21.5 m/s half a metre off the ground, and the net takes 52 cm

HOW IT WORKS
- The net: back, roof and both sides are one Verlet cloth (29 x 18 points on the back; the roof and each side are 8 steps deep). Twine is a distance constraint, and each pass takes back 8% of the over-length, two passes a step, so a 26 m/s shot cannot blow it up. The panels share their edge points, so a ripple crosses from the back net into the roof and the sides.
- The ball: the fabric is elastic, damped gently going in and hard on the way out; an impact kick and a ring around the ball push the twine out, the twine is drawn in under the ball and sprung back when the ball leaves the pocket. Shots over 18 m/s also throw a wave into the roof and sides.
- The woodwork: the posts and crossbar are tubes and 62% of the speed into one comes back, which is what puts the last ball in off the bar.
- The film: 60 fps at 1920x1080. Each replay eases from half speed to 0.18x through the hit and back out. Twine is shaded by how far it has bent, and in the replays it turns gold where the ball is pushing it out.
- The sound: real recordings only, no synthetic layers. Every hit is cut to the simulation's own event list, so the moment, the speed and the side come from the simulation.

HONEST NOTES
- The goal frame is soccer style: two uprights that stop at the crossbar. The game this comes from has full-height posts.
- The woodwork bounce is a simple version written for this film, not the game's code.
- Not included: players pushing the net, wind sway, and the woodwork shaking.
- Known limit, also in the game: a ball resting at ground level in a rear corner can show through the twine.

THE CODE
The net physics is a small Python package, no engine needed:
- netcloth.py  the net
- sim.py       the ball, and how it pushes the net and is caught by it
- track.py     keeps every step of a shot, and holds the edit
- render.py    the pictures
- sound.py     the sound

    pip install numpy opencv-python pillow imageio-ffmpeg
    python render.py out.mp4        # JOBS=4 uses more processes
    python sim.py                   # the numbers, no pictures

It is a numpy port of the goal-net code in the Peil 28 GAA game (Unity C#: NetCloth.cs, GoalNet.cs, NetSide.cs, NetBox.cs). MIT licensed.
Code: https://github.com/bstudios32/net-goal-physics

CREDITS
Sounds: Mixkit (mixkit.co), used in the film and not redistributed; CC0 stand-ins by Kenney (kenney.nl) and adbertiser-sfx.
Fonts: Roboto, by Google (Apache 2.0).
Made by B_______ Studios.

CHAPTERS
{chapters}

#GoalNet #PhysicsSimulation #Python"""


def main():
    os.makedirs(OUT, exist_ok=True)
    marks, total, cuts = chapters_from_timeline()
    rows = [(mmss(t), name) for t, name in marks]
    chapters = "\n".join(f"{t} {n}" for t, n in rows)
    shots = "\n".join(f"{mmss(f0 / FPS):>5}  shot {i + 1}: {S.SCENARIOS[i]['name'].lower()} ({kind})"
                      for f0, kind, i, _ in cuts)

    open(f"{OUT}/description.txt", "w").write(DESCRIPTION.replace("{chapters}", chapters) + "\n")
    open(f"{OUT}/chapters.txt", "w").write(chapters + "\n")
    alts = "\n".join(f"{i}. {t}  ({len(t)})" for i, t in enumerate(ALT_TITLES, 1))
    open(f"{OUT}/title.txt", "w").write(f"""RECOMMENDED ({len(TITLE)} characters):
{TITLE}

ALTERNATIVES, in order ({len(ALT_TITLES)})
{alts}

Notes
- Keep it under 100 characters, and put the hook inside the first 30 to 35: a phone cuts the rest.
- The thumbnail already says "26 m/s, TOP CORNER / NET BENDS 105 cm", so the title owns the surprise (the whole
  net is one piece of cloth) and the format, not the numbers. Alternative 1 is the exception: 94 km/h is the same
  shot in the unit a football viewer thinks in, so it reads as new information.
- "My game" in alternative 4 is honest: the physics is a port of the Peil 28 goal net.
- Change one thing at a time (title or thumbnail, never both) and compare click-through in Studio after a week.
""")
    open(f"{OUT}/tags.txt", "w").write(TAGS + "\n")
    open(f"{OUT}/pinned_comment.txt", "w").write(PINNED + "\n")
    open(f"{OUT}/shot_times.txt", "w").write(
        f"Film: {total:.2f} s, {FPS} fps, 1920x1080. Title card {TITLE_CARD:.1f} s, end card {END:.1f} s.\n"
        "Every shot plays live at full speed, then again in slow motion (half speed in, 0.18x through the hit).\n"
        "These are NOT chapters: each is under 10 s, so do NOT paste them into the description or YouTube will\n"
        "drop the chapters. They are here for cards, end screens and posts you write by hand.\n\n"
        f"{shots}\n")

    thumb = f"{OUT}/thumbnail.jpg"
    thumb_kb = f"{os.path.getsize(thumb) // 1024} kB" if os.path.exists(thumb) else "run thumbnail.py first"
    open(f"{OUT}/CHECKLIST.md", "w").write(f"""# YouTube upload checklist: goal net film

STATE (2026-12-28): final render, {total:.2f} s, 1920x1080, 60 fps, stereo AAC, `{os.path.basename(FILM)}`.
Five shots at 26 / 20 / 9 / 22 / 24 m/s, each live then in slow motion.

Before you upload
- [ ] Video: `{os.path.basename(FILM)}`. If you re-render the film, run `python youtube_pack.py` again (chapters come from the edit).
- [ ] Thumbnail: `thumbnail.jpg` (1280x720, {thumb_kb}; the limit is 2 MB). Two other headline treatments are in `alternates/`.
- [ ] Title: first line of `title.txt`. Description: `description.txt` (chapters are in it). Tags: `tags.txt`.
- [ ] Repo link in the description: https://github.com/bstudios32/net-goal-physics . Open it in a private window before publishing to check it is public.
- [ ] There is no narration, so there is nothing to caption: leave captions off (auto-captions will be empty).
- [ ] Mixkit clips are licensed for use in a video and must not be passed on: never upload `sounds/mixkit`.
- [ ] Altered or synthetic content question: a simulation, not real footage, and no real people or voices. Answer no.

Studio settings
- Category: Science & Technology. Audience: not made for kids. Language: English (UK).
- Chapters: the three in the description (0:00, 0:10, 0:22). YouTube needs at least three chapters with 10 s each, which is why the shots are grouped in pairs. Do NOT add the per-shot times from `shot_times.txt` to the description: they are shorter than 10 s and YouTube would throw the chapters away.
- End screen over the end card: subscribe, and a related film if one is published. No cards on a 38 s film.
- Pin `pinned_comment.txt` after publishing.
- Check the thumbnail in Studio's preview at phone size (it still reads at 320 x 180).

Honesty
The description says out loud what the film does not have: a soccer-style frame (the game has full-height posts), a simple woodwork bounce written for this film, no player bodies, wind sway or woodwork shake, and the corner-of-the-net limit the game shares. Keep those lines if you edit the description.
""")
    open(f"{OUT}/README.md", "w").write("""# upload: net film YouTube pack

| file | what it is |
| --- | --- |
| `thumbnail.jpg` `thumbnail.png` | 1280x720 thumbnail (the pick) |
| `alternates/` | two other headline treatments of the same frame |
| `title.txt` | recommended title (with its character count) and three alternatives |
| `description.txt` | full description: the shots, how it works, honest notes, the code, credits, chapters |
| `chapters.txt` | just the three chapter lines |
| `shot_times.txt` | the per-shot edit times (reference only: too short to be chapters) |
| `tags.txt` | comma-separated tags |
| `pinned_comment.txt` | the comment to pin after publishing |
| `CHECKLIST.md` | what to do before and in YouTube Studio |

Build it again after any change to the film:

    python thumbnail.py            # redraws the pictures from the simulation (about a minute)
    python youtube_pack.py         # rewrites the text files from track.py's timeline

The film itself stays where it was rendered, `../goal-net-peil28.mp4` in the project (not copied here).
""")
    print("written", OUT, "chapters:", ", ".join(t for t, _ in rows))


if __name__ == "__main__":
    main()
