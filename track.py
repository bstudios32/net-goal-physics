"""Run one shot of sim.py and keep every step, so it can be played at any speed and the sound can be cut to it."""
import numpy as np
import sim as S


class Track:
    """`ball(t)`, `net(t)` and `spin(t)` at any time. t = 0 is the kick; `events` are (t, kind, speed, x)."""

    def __init__(self, spec, seconds=2.6):
        sh = S.make_shot(spec)
        self.spec, self.cloth = spec, sh.cloth
        p0, v0 = sh.p.copy(), sh.v.copy()
        # Run the flight backwards to the boot: up the same parabola until the ball is on the grass.
        lead = (-v0[1] + np.sqrt(v0[1] ** 2 + 2 * 9.81 * (p0[1] - S.BALL_R))) / 9.81
        self.lead, self.p0, self.v0 = lead, p0, v0
        balls, nets, deep = [p0], [sh.cloth.P.astype(np.float32)], [0.0]
        for _ in range(int(seconds / S.SIM_STEP)):
            sh.step()
            balls.append(sh.p.copy()); nets.append(sh.cloth.P.astype(np.float32)); deep.append(sh.max_depth)
        self.balls, self.nets = np.array(balls), nets
        self.side = next((k for _, k, _, _ in sh.events if k in ("net", "side")), "net") == "side"
        if self.side: deep = np.maximum.accumulate(np.clip(np.abs(self.balls[:, 0]) + S.BALL_R - S.W / 2, 0, None) * (self.balls[:, 2] < S.DEPTH))
        self.deep = deep           # furthest the ball has pushed the net it hit, so far (m)
        # spin is for looks only: end over end in flight, rolling on the ground
        v = np.gradient(self.balls, S.SIM_STEP, axis=0)
        axis = np.stack([v[:, 2], 0 * v[:, 0], -v[:, 0]], axis=1)
        rate = np.minimum(np.linalg.norm(axis, axis=1), 9.0)
        R = np.eye(3); self.spins = [R]
        for a, w in zip(axis[1:], rate[1:]):
            n = np.linalg.norm(a)
            if n > 1e-4: R = rodrigues(a / n, w / S.BALL_R * 0.35 * S.SIM_STEP) @ R
            self.spins.append(R)
        self.events = [(0.0, "kick", spec["speed"], 0.0)] + [(t + lead, k, s, x) for t, k, s, x in sh.events]
        self.contact = next(t for t, k, _, _ in self.events if k in ("net", "side", "bar", "post"))
        self.goal = next(t for t, k, _, _ in self.events if k in ("net", "side"))
        self.end = lead + seconds - 0.02

    def _at(self, t):
        f = max(0.0, (t - self.lead) / S.SIM_STEP)
        i = min(int(f), len(self.balls) - 2)
        return i, min(f - i, 1.0)

    def ball(self, t):
        if t < self.lead:
            s = max(t, 0.0) - self.lead
            return self.p0 + self.v0 * s + np.array([0, -0.5 * 9.81 * s * s, 0])
        i, f = self._at(t); return self.balls[i] * (1 - f) + self.balls[i + 1] * f

    def net(self, t):
        i, f = self._at(t); return self.nets[i] * (1 - f) + self.nets[i + 1] * f

    def pushed(self, t):
        return self.deep[self._at(t)[0]]

    def spin(self, t):
        if t < self.lead:
            a = np.array([self.v0[2], 0, -self.v0[0]]); a /= np.linalg.norm(a)
            return rodrigues(a, 9.0 / S.BALL_R * 0.35 * (max(t, 0.0) - self.lead))
        return self.spins[self._at(t)[0]]


def rodrigues(a, th):
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


# ---- the cut: which moment of which shot is on screen at every video frame ------------------------------
FPS = 60
TITLE, END, WIPE = 1.7, 1.9, 0.7      # seconds
LIVE_HOLD, LIVE_AFTER = 0.45, 1.15    # still before the kick; after the ball reaches the net


def live_times(tr):
    n = int((LIVE_HOLD + tr.goal + LIVE_AFTER) * FPS)
    return [i / FPS - LIVE_HOLD for i in range(n)]


def replay_times(tr):
    """Half speed in, 0.18x through the hit, half speed out."""
    out, t = [], max(tr.contact - 0.3, 0.0)
    a, b, stop = tr.contact - 0.03, tr.goal + 0.34, min(tr.goal + 1.15, tr.end)
    while t < stop:
        out.append(t)
        k = min(np.clip((t - (a - 0.08)) / 0.08, 0, 1), np.clip(((b + 0.12) - t) / 0.12, 0, 1))
        k = k * k * (3 - 2 * k)
        t += (0.5 + (0.18 - 0.5) * k) / FPS
    return out


def timeline(tracks):
    """[(first frame, 'live' or 'replay', shot, times)], total frames. Title and end card sit outside the list."""
    f, out = int(TITLE * FPS), []
    for i, tr in enumerate(tracks):
        for kind, times in (("live", live_times(tr)), ("replay", replay_times(tr))):
            out.append((f, kind, i, times)); f += len(times)
    return out, f + int(END * FPS)
