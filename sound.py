"""Sound for the film: every hit is cut to an event in the simulation, at its speed and side.

    python sound.py --fetch     download the Mixkit clips into sounds/mixkit (see README for the licence)

Without them the CC0 clips in sounds/cc0 stand in, and there is no crowd.
Real recordings only, one clip per event: no synthetic layers on the net.
"""
import os, subprocess, sys, urllib.request
import numpy as np
import sim as S
from track import Track, timeline, FPS, TITLE, END, WIPE

HERE = os.path.dirname(os.path.abspath(__file__)); SR = 48000
CLIPS = {   # role: (Mixkit id, CC0 stand-in)
    "kick":  ("2112", "impact_punch_heavy_000.ogg"),
    "soft":  ("2108", "impact_soft_heavy_000.ogg"),
    "net":   ("2084", "impact_soft_medium_000.ogg"),
    "ground": ("2079", "impact_soft_heavy_000.ogg"),
    "bar":   (None, "impact_metal_heavy_002.ogg"),
    "wipe":  (None, "whoosh_soft_1.wav"),
    "title": (None, "whoosh_low_1.wav"),
    "crowd": ("2111", None),
    "cheer": ("462", None),
}


def fetch():
    for mk, _ in CLIPS.values():
        path = f"{HERE}/sounds/mixkit/{mk}.mp3"
        if mk and not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            q = urllib.request.Request(f"https://assets.mixkit.co/active_storage/sfx/{mk}/{mk}-preview.mp3", headers={"User-Agent": "Mozilla/5.0"})
            open(path, "wb").write(urllib.request.urlopen(q, timeout=40).read()); print("fetched", mk)


def load(role):
    from render import ffmpeg
    mk, cc0 = CLIPS[role]; path = f"{HERE}/sounds/mixkit/{mk}.mp3"
    if not (mk and os.path.exists(path)):
        if cc0 is None: return None
        path = f"{HERE}/sounds/cc0/{cc0}"
    raw = subprocess.run([ffmpeg(), "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.float32).copy()
    if role in ("crowd", "cheer"): return a / (np.sqrt((a ** 2).mean()) + 1e-9)
    if role not in ("wipe", "title"):       # start on the hit, not on the silence before it
        a = a[max(int(np.argmax(np.abs(a) > 0.12 * np.abs(a).max())) - 60, 0):][:int(1.1 * SR)]
        if role in ("net", "ground"): a = a[:int(0.62 * SR)]
        n = min(len(a), int(0.12 * SR)); a[-n:] *= np.linspace(1, 0, n) ** 2
    return a / np.abs(a).max()


def lowpass(a, hz):
    F = np.fft.rfft(a, len(a) + SR // 10); f = np.fft.rfftfreq(len(a) + SR // 10, 1 / SR)
    return np.fft.irfft(F / np.sqrt(1 + (f / hz) ** 4))[:len(a)].astype(np.float32)


def stretch(a, rate):     # tape speed: slower is also lower
    return np.interp(np.arange(0, len(a) - 1, rate), np.arange(len(a)), a).astype(np.float32)


def cues(tracks):
    """[(video seconds, role, gain, x across the goal, slow motion?)]"""
    cuts, total = timeline(tracks); out = [(0.10, "title", 0.35, 0, False)]
    whoosh = lambda f: out.append((f / FPS - 0.36, "wipe", 0.30, 0, False))
    whoosh(TITLE * FPS); whoosh(total - END * FPS)
    for f0, kind, i, times in cuts:
        times = np.array(times); slow = kind == "replay"
        if slow: whoosh(f0)
        last_ground = -9
        for t, k, speed, x in tracks[i].events:
            if not times[0] <= t <= times[-1]: continue
            at = (f0 + float(np.interp(t, times, np.arange(len(times))))) / FPS; g = speed / 26
            if k == "kick": role, g = ("kick", 0.85) if speed > 15 else ("soft", 0.55)
            elif k in ("net", "side"):
                if speed < 2: continue
                role, g = "net", 0.25 + 0.65 * min(g, 1)
            elif k == "ground":
                if speed < 0.9 or t - last_ground < 0.09: continue
                role, g, last_ground = "ground", min(0.06 * speed, 0.45), t
            else: role, g = "bar", 0.30 + 0.35 * min(g * 1.5, 1)
            out.append((at, role, g * (0.7 if slow else 1), x, slow))
    return cuts, total, out


def build(path):
    tracks = [Track(s) for s in S.SCENARIOS]; cuts, total, cue = cues(tracks)
    n = int(total / FPS * SR); mix = np.zeros((n, 2), np.float32); clip = {k: load(k) for k in CLIPS}

    def add(a, at, gain, x=0.0):
        i = int(at * SR)
        if i < 0: a, i = a[-i:], 0
        a = a[:n - i]; pan = np.clip(x / 3.25, -1, 1) * 0.35
        mix[i:i + len(a), 0] += a * gain * np.sqrt(1 - pan) ; mix[i:i + len(a), 1] += a * gain * np.sqrt(1 + pan)

    for at, role, gain, x, slow in cue:
        a = clip[role]
        if role == "bar": a = lowpass(stretch(a, 0.62), 5200)          # a wide aluminium tube, not a tin
        if slow and role != "wipe": a = lowpass(stretch(a, 0.55), 2600)  # slowed with the picture, but not all the way to mud
        add(a, at, gain, x)

    if clip["crowd"] is not None:
        # one bed under everything: full when live, lower and duller in the replays
        a = clip["crowd"]; f = SR // 2; loop = a[:-f].copy(); loop[:f] = loop[:f] * np.linspace(0, 1, f) + a[-f:] * np.linspace(1, 0, f)
        bed = np.tile(loop, n // len(loop) + 1)[:n]; dull = lowpass(bed, 500)
        live = np.zeros(n, np.float32)
        for f0, kind, _, times in cuts:
            if kind == "live": live[int(f0 / FPS * SR):int((f0 + len(times)) / FPS * SR)] = 1
        w = int(0.3 * SR); live = np.convolve(np.pad(live, w)[::64], np.ones(w // 64) / (w // 64), "same"); live = np.interp(np.arange(n), np.arange(len(live)) * 64 - w, live)
        t = np.arange(n) / SR; fade = np.clip(t / 0.8, 0, 1) * np.clip((n / SR - t) / 1.2, 0, 1)
        mix += ((bed * live * 0.030 + dull * (1 - live) * 0.026) * fade)[:, None].astype(np.float32)
    if clip["cheer"] is not None:
        for f0, kind, i, times in cuts:
            if kind != "live": continue
            tr = tracks[i]; at = f0 / FPS + (tr.goal - times[0]) + 0.22; dur = 2.6
            a = clip["cheer"][int(0.2 * SR):int((0.2 + dur) * SR)].copy(); m = len(a); u = np.arange(m) / SR
            a *= np.clip(u / 0.45, 0, 1) ** 1.5 * np.clip((dur - u) / 1.7, 0, 1) ** 1.5
            add(lowpass(a, 3500), at, 0.055)

    mix *= 1.0; loud = np.abs(mix) > 0.5                                # soft ceiling, no pumping
    mix[loud] = np.sign(mix[loud]) * (0.5 + 0.3 * np.tanh((np.abs(mix[loud]) - 0.5) / 0.3))
    from render import ffmpeg
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-c:a", "pcm_s16le", path], input=mix.tobytes(), check=True)
    return path


if __name__ == "__main__":
    if "--fetch" in sys.argv: fetch()
    else: print(build(sys.argv[1] if len(sys.argv) > 1 else "sound.wav"))
