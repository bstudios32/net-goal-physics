# upload: net film YouTube pack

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
