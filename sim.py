"""Ball and net coupling, ported from Ball/GoalNet.cs (CoupleBall, Contacts, ApplyImpact, Lurch).

Local space as in netcloth.py: x across the goal, y up, z from the back plane (0) to the goal line (depth).
A ball coming from the pitch travels in -z. Simplifications against the game: no NetBox containment
(the scenarios keep the ball inside the cage) and no player bodies, wind or woodwork shake.
"""
import numpy as np
from netcloth import NetCloth, Contact, BACK, ROOF, LEFT, RIGHT

W, H, DEPTH, ROOFD = 6.5, 2.5, 1.5, 0.5
BACK_SAG = 0.12
BALL_R = 0.111
TWINE_GAP = 0.047
CATCH_DEPTH = 1.3
STIFFNESS, DAMP_IN, DAMP_OUT, GRIP = 320.0, 5.0, 140.0, 6.0
IMPACT_REACH, IMPACT_KICK, IMPACT_RING, IMPACT_DRAW, RELEASE = 3.0, 8.0, 5.4, 4.9, 4.1
LURCH_SPEED = 18.0
SIM_STEP = 1 / 120
SIDE_MAX_STRETCH = 0.3
POST_R, POST_BOUNCE = 0.05, 0.62   # woodwork: tube radius (m) and how much of the speed into it comes back


def slope_z(y): return min(max(y / H, 0.0), 1.0) * (DEPTH - ROOFD)


def rest_z(x, y):
    u = min(max((x + W / 2) / W, 0.0), 1.0); v = min(max(y / H, 0.0), 1.0)
    return slope_z(y) - BACK_SAG * np.sin(u * np.pi) * np.sin(v * np.pi)


class Shot:
    """One ball from `start` (local) with velocity `vel` (m/s), against a fresh net."""

    def __init__(self, start, vel, name=""):
        self.name = name
        self.cloth = NetCloth(W, H, DEPTH, ROOFD)
        self.p = np.array(start, float); self.v = np.array(vel, float)
        self.t = 0.0
        self.inside = False
        self.cooldown = 0.0
        self.pocket_depth = 0.0; self.pocket_at = np.zeros(3)
        self.simulating = False
        self.hit_speed = 0.0
        self.max_depth = 0.0       # deepest the ball pushed the back net past its hanging shape (m)
        self.touched = False
        self.events = []           # (t, kind, speed m/s, x): net, side, bar, post, ground. Sound is cut to these
        self.log = []              # (t, ball depth past rest plane)

    # -- impact: a kick along the ball's travel plus rings round it, and the twine drawn in ----
    def apply_impact(self, at, vel):
        c = self.cloth
        strength = min(1.0, np.linalg.norm(vel) / 22.0)
        kick = vel / np.linalg.norm(vel) * (strength * IMPACT_KICK)
        dist = np.linalg.norm(c.P - at, axis=1)
        fall = np.clip(1.0 - dist / IMPACT_REACH, 0, 1)
        idx = np.nonzero(fall > 0)[0]
        v = kick[None, :] * (fall[idx] ** 2)[:, None]
        ring = strength * IMPACT_RING * np.cos(dist[idx] * 2.2) * fall[idx]
        v[:, 2] -= ring
        c.add_velocity(idx, v, SIM_STEP)
        c.draw_in(at, IMPACT_DRAW * strength, IMPACT_REACH, SIM_STEP)
        self.simulating = True

    def lurch(self, at, strength):
        """A really hard shot jolts the whole cage: a wave runs out from the hit into the roof and sides."""
        c = self.cloth
        d = np.linalg.norm(c.P - at, axis=1)
        a = 7.5 * strength * np.clip(1 - d / 7.0, 0, 1) * np.cos(d * 2.1)
        side = np.where(c.panels & (LEFT | RIGHT), np.sign(c.P[:, 0]), 0.0)
        top = (c.panels & ROOF != 0).astype(float)
        vel = np.stack([side * a * 0.7, top * a * 0.45, -a], axis=1)
        c.add_velocity(np.arange(c.n), vel, SIM_STEP)
        self.simulating = True

    def hold(self, dt):
        """NetBox.Hold (inside case): the last word on the cage. The ball cannot leave through the sides, roof or back."""
        p, v = self.p, self.v
        hw = W / 2
        lo, hi = -hw - 0.19, hw + 0.19
        n = p[0] + v[0] * dt
        if n > hi:
            if p[0] > hi: p[0] = hi
            v[0] = min(v[0], (hi - p[0]) / dt)
        elif n < lo:
            if p[0] < lo: p[0] = lo
            v[0] = max(v[0], (lo - p[0]) / dt)
        top = H - 0.12
        if p[2] < DEPTH and p[1] + v[1] * dt > top:
            if p[1] > top: p[1] = top
            v[1] = min(v[1], (top - p[1]) / dt)
        floor = slope_z(p[1] + v[1] * dt) - 1.2
        if p[2] + v[2] * dt < floor:
            if p[2] < slope_z(p[1]) - 1.2: p[2] = slope_z(p[1]) - 1.2
            v[2] = max(v[2], (floor - p[2]) / dt)

    def woodwork(self, before):
        """Bounce off the crossbar and posts. The move is checked in quarters: at 26 m/s one step is longer than the bar is thick."""
        p, v = self.p, self.v
        reach = BALL_R + POST_R
        for k in (0.25, 0.5, 0.75, 1.0):
            q = before + (p - before) * k
            if abs(q[2] - DEPTH) > reach: continue
            if abs(q[0]) < W / 2 and abs(q[1] - H) < reach:
                n = np.array([0.0, q[1] - H, q[2] - DEPTH]); kind = "bar"
            elif abs(abs(q[0]) - W / 2) < reach:
                n = np.array([q[0] - np.sign(q[0]) * W / 2, 0.0, q[2] - DEPTH]); kind = "post"
            else: continue
            d = np.linalg.norm(n)
            if d >= reach or d < 1e-6: continue
            n /= d; into = v @ n
            if into >= 0: continue
            v -= (1 + POST_BOUNCE) * into * n
            p[:] = q + n * (reach - d)
            self.events.append((self.t, kind, float(-into), float(p[0])))
            return

    def contacts(self, p):
        r = BALL_R + TWINE_GAP
        hw = W / 2
        ax, sx = abs(p[0]), (-1.0 if p[0] < 0 else 1.0)
        back = rest_z(p[0], p[1])
        out = []
        if not p[2] < DEPTH: return out
        depth = back + r - p[2]
        if self.inside and 0 < depth < CATCH_DEPTH + 0.6:
            out.append(Contact(*p, r, (0, 0, -1), 0.45 + 0.45 * depth, BACK))
        past = ax + r - hw
        if self.inside and 0 < past < 1 and -0.2 < p[1] < H + r and p[2] > slope_z(min(max(p[1], 0), H)) - 0.25:
            out.append(Contact(*p, r, (sx, 0, 0), 0.3 + 0.3 * min(past, SIDE_MAX_STRETCH), LEFT if p[0] < 0 else RIGHT))
        roof_rear = DEPTH - ROOFD
        if ax < hw and p[2] > roof_rear - r and self.inside:
            above = p[1] - H
            if above + r > 0 and above < 0.5:
                out.append(Contact(*p, r, (0, 1, 0), 0.3, ROOF))
        return out

    # -- one 120 Hz step -----------------------------------------------------------------------
    def step(self):
        dt = SIM_STEP
        p, v = self.p, self.v
        self.cooldown -= dt
        if not self.inside and p[2] < DEPTH and abs(p[0]) < W / 2 and p[1] < H:
            self.inside = True
        # gravity and the ground
        acc = np.array([0.0, -9.81, 0.0])
        depth = rest_z(p[0], p[1]) + BALL_R - p[2]
        released = False
        if self.inside:
            # the loose twine and floor of the net drag a ball moving back out, so it settles in the goal
            if 0 < p[2] < DEPTH - BALL_R:
                outward = max(0.0, v[2]); low = p[1] < 0.6
                acc += np.array([-v[0] * 2.5 if low else 0.0, 0.0, -outward * (6.0 if low else 2.5)])
            if depth > 0:
                self.touched = True
                speed = max(-v[2], np.linalg.norm(v))
                if self.cooldown <= 0 and speed > 0.8:
                    self.apply_impact(p.copy(), v.copy())
                    self.hit_speed = max(self.hit_speed, speed)
                    self.events.append((self.t, "net", float(speed), float(p[0])))
                    if speed > LURCH_SPEED: self.lurch(p.copy(), min(1.0, speed / 26.0))
                    self.cooldown = 0.28
                # elastic fabric, damped both ways: it soaks up the shot going in and on the return
                pd = depth * (1 + 0.35 * max(0.0, depth))
                push = STIFFNESS * pd - (DAMP_IN if v[2] < 0 else DAMP_OUT) * v[2]
                acc += np.array([-v[0] * GRIP, -v[1] * GRIP * 0.6, max(0.0, push)])
                self.simulating = True
        if self.inside:
            hw, r = W / 2, BALL_R
            ax = abs(p[0]); sgn = -1.0 if p[0] < 0 else 1.0
            band = (p[2] < DEPTH and p[2] > slope_z(min(max(p[1], 0), H)) - 0.25 and p[1] < H + r and p[1] > -0.5
                    and hw - r - 0.6 < ax < hw + r + 0.6)
            stretch = ax + r - hw
            if band and stretch > 0:
                v_into = v[0] * sgn
                sv = stretch * (1 + 2 * stretch)
                pushs = max(0.0, 300.0 * sv + (6.0 if v_into > 0 else 60.0) * v_into)
                acc += np.array([-sgn * pushs, -v[1] * 3.0 * 0.5, -v[2] * 3.0])
                if stretch > SIDE_MAX_STRETCH:
                    p[0] = sgn * (hw - r + SIDE_MAX_STRETCH)
                    if v_into > 0: v[0] -= sgn * v_into
                if v_into > 1.2 and self.cooldown <= 0:
                    self.apply_impact(p.copy(), v.copy()); self.cooldown = 0.3
                    self.events.append((self.t, "side", float(np.linalg.norm(v)), float(p[0])))
        v += acc * dt
        if self.inside: self.hold(dt)
        before = p.copy()
        p += v * dt
        self.woodwork(before)
        # hard limit: never past the fabric's full stretch
        depth = rest_z(p[0], p[1]) + BALL_R - p[2]
        if self.inside and depth > CATCH_DEPTH:
            p[2] = rest_z(p[0], p[1]) + BALL_R - CATCH_DEPTH
            if v[2] < 0: v[2] = 0.0
        if p[1] < BALL_R:
            p[1] = BALL_R
            if v[1] < -0.6: self.events.append((self.t, "ground", float(-v[1]), float(p[0])))
            if v[1] < 0: v[1] = -v[1] * 0.45
            v[0] *= 0.97; v[2] *= 0.97
            if abs(v[1]) < 0.3: v[1] = 0.0
        # the pocket: remember how deep it got, and spring the twine back out when the ball leaves it
        deep = rest_z(p[0], p[1]) + BALL_R - p[2] if self.inside else 0.0
        if deep > 0:
            self.pocket_at = p.copy(); self.pocket_depth = max(self.pocket_depth, deep)
            self.max_depth = max(self.max_depth, deep)
        elif self.pocket_depth > 0:
            if self.pocket_depth > 0.3:
                self.cloth.draw_in(self.pocket_at, -RELEASE * min(1.0, self.pocket_depth), IMPACT_REACH, SIM_STEP)
                self.simulating = True
            self.pocket_depth = 0.0
        cs = self.contacts(p) if self.inside else []
        if cs: self.simulating = True
        if self.simulating:
            self.simulating = self.cloth.step(dt, cs)
        self.t += dt
        self.log.append((self.t, deep))


SCENARIOS = [
    dict(name="Driven into the top corner", sub="26 m/s, 2 m up, inside the far post",
         start=(-0.4, 1.2, DEPTH + 3.0), aim=(1.35, 2.0, 0.4), speed=26.0),
    dict(name="Low drive, centre", sub="20 m/s, 0.5 m up",
         start=(0.2, 0.6, DEPTH + 3.0), aim=(0.0, 0.45, 0.4), speed=20.0),
    dict(name="Soft finish under the bar", sub="9 m/s, dropping in",
         start=(-1.6, 2.3, DEPTH + 1.8), aim=(-1.2, 1.5, 0.5), speed=9.0),
    dict(name="Side netting, wide angle", sub="22 m/s, from the right",
         start=(3.0, 1.0, DEPTH + 4.5), aim=(-3.3, 1.2, 1.1), speed=22.0),
    dict(name="In off the crossbar", sub="24 m/s, rising",
         start=(1.6, 1.0, DEPTH + 5.0), aim=(0.1, 2.62, DEPTH + 0.05), speed=24.0),
]


def make_shot(s):
    start = np.array(s["start"], float); aim = np.array(s["aim"], float)
    d = aim - start
    d[1] += 0.5 * 9.81 * (np.linalg.norm(d) / s["speed"]) ** 2 / max(np.linalg.norm(d), 1e-6) * 0  # keep it flat: struck hard
    vel = d / np.linalg.norm(d) * s["speed"]
    return Shot(start, vel, s["name"])


if __name__ == "__main__":
    import time
    for s in SCENARIOS:
        sh = make_shot(s); t0 = time.time(); n = 0
        while sh.t < 3.0: sh.step(); n += 1
        print(f"{s['name']:32s} depth {sh.max_depth:.2f} m  hit {sh.hit_speed:.1f}  ball z={sh.p[2]:.2f} y={sh.p[1]:.2f}"
              f"  stretch {sh.cloth.max_stretch_ratio():.2f}  {time.time()-t0:.1f}s")
