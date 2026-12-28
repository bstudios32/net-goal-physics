# Peil 28 goal net

The goal-net physics from Peil 28 as a small Python package. No game engine needed.
`render.py` turns it into a film: five shots, each live and then in slow motion, with sound.

## Run it

    pip install numpy opencv-python pillow imageio-ffmpeg
    python sound.py --fetch                  # optional: the Mixkit sounds
    python render.py goal-net-peil28.mp4     # JOBS=4 uses more processes

`python render.py --stills out/` draws one frame per shot, for quick changes.
`python sim.py` prints the numbers with no pictures.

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
