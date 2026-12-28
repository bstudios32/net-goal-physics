# Peil 28 goal net

The goal-net physics from Peil 28 as a small Python package. No game engine needed.
`render.py` turns it into a film: five shots, each live and then in slow motion, with sound.

![Shot 1, 26 m/s into the top corner, in slow motion](docs/net-top-corner.gif)

*Shot 1, 26 m/s into the top corner. In the slow-motion replays the twine turns gold where the ball is pushing it
out, and the counter is how far the net has gone from its hanging shape: 105 cm.*

## The five shots

| | Shot | Speed | Net pushed |
| --- | --- | --- | --- |
| <img src="docs/net-top-corner.gif" width="300" alt="Shot 1 in slow motion"> | Driven into the top corner | 26 m/s (94 km/h) | 105 cm |
| <img src="docs/net-low-drive.gif" width="300" alt="Shot 2 in slow motion"> | Low drive, centre | 20 m/s (72 km/h) | 84 cm |
| <img src="docs/net-soft-finish.gif" width="300" alt="Shot 3 in slow motion"> | Soft finish under the bar | 9 m/s (32 km/h) | 28 cm |
| <img src="docs/net-side-netting.gif" width="300" alt="Shot 4 in slow motion"> | Side netting, wide angle | 22 m/s (79 km/h) | 30 cm sideways |
| <img src="docs/net-crossbar.gif" width="300" alt="Shot 5 in slow motion"> | In off the crossbar | 24 m/s (86 km/h) | 52 cm |

Each shot plays live at full speed, then again in slow motion (half speed in, 0.18x through the hit, half speed
out). The loops above are the replays; the counter on screen is the simulation's own depth. Full-size stills are in
[`docs/stills`](docs/stills).

## Run it

    pip install numpy opencv-python pillow imageio-ffmpeg
    python sound.py --fetch                  # optional: the Mixkit sounds
    python render.py goal-net-peil28.mp4     # JOBS=4 uses more processes

`python render.py --stills out/` draws one frame per shot, for quick changes.
`python sim.py` prints the numbers with no pictures.
`python media.py` rebuilds the stills and GIFs in `docs/` from the finished film.

For the YouTube upload: `python thumbnail.py` redraws `upload/thumbnail.jpg` (plus two alternates) from the
simulation, and `python youtube_pack.py` rewrites the title, description with chapters, tags, pinned comment and
checklist in `upload/` from the edit. Re-run the pack after any change to the film; see `upload/CHECKLIST.md`.

## Files

- `netcloth.py`: the net. Back, roof and both sides are one Verlet cloth. Twine is a distance constraint
  corrected a fraction of its error at a time, so a hard shot can't blow it up. Panels share their edge
  points, so a ripple crosses from the back into the roof and sides.
- `sim.py`: the ball, how it pushes the net and is caught by it, and the bounce off the crossbar and posts.
  It logs every hit (`Shot.events`).
- `track.py`: keeps every step of a shot so it can be played at any speed, and holds the edit.
- `render.py`: the pictures. Twine is shaded by how far it has bent. In replays it turns gold where it is pushed out.
- `sound.py`: the sound. Each hit plays at the moment, speed and side the simulation gives it.
- `thumbnail.py`, `youtube_pack.py`: the upload pack in `upload/` (thumbnail, title, description, chapters, tags).
- `media.py`: the stills and GIFs in `docs/`, cut from the film for this page.

To add a shot, add an entry to `SCENARIOS` in `sim.py` and a camera to `REPLAY` and `LIVES` in `render.py`.

## Differences from the game

- The goal frame is soccer style. The game has full-height posts.
- The woodwork bounce is a simple version written for this film, not the game's code.
- Players pushing the net, wind sway and woodwork shake are not included.
- Known limit, also in the game: a ball resting in a rear corner can show through the twine.

Space is in metres: x across the goal (6.5), y up (crossbar 2.5), z from the back of the net (0) to the goal line (1.5).

## Credits

- `sounds/cc0`: Kenney (kenney.nl) and adbertiser-sfx, both CC0.
- `sounds/mixkit`: downloaded, not included. Mixkit's licence allows use in a video but not passing on the files.
- `fonts`: Roboto, by Google (Apache 2.0, see `fonts/LICENSE.txt`).

## Licence

MIT for the code: see `LICENSE`. The two Roboto fonts are Apache 2.0 (`fonts/LICENSE.txt`), the `sounds/cc0`
clips are CC0, and `sounds/mixkit` is downloaded for the film only and never included.
