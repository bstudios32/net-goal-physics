# YouTube upload checklist: goal net film

STATE (2026-12-28): final render, 38.08 s, 1920x1080, 60 fps, stereo AAC, `../goal-net-peil28.mp4`.
Five shots at 26 / 20 / 9 / 22 / 24 m/s, each live then in slow motion.

Before you upload
- [ ] Video: `../goal-net-peil28.mp4`. If you re-render the film, run `python youtube_pack.py` again (chapters come from the edit).
- [ ] Thumbnail: `thumbnail.jpg` (1280x720, 229 kB; the limit is 2 MB). Two other headline treatments are in `alternates/`.
- [ ] Title: first line of `title.txt`. Description: `description.txt` (chapters are in it). Tags: `tags.txt`.
- [ ] `description.txt` has one placeholder line (`[repo link: paste the GitHub URL here...]`): paste the repo URL once it is pushed, or delete the line.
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
