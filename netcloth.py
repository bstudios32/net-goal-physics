"""Goal-net cloth: a numpy port of Core/NetCloth.cs from the GAA game (pure maths, no engine).

The whole net (back, roof, both sides) is one Verlet cloth. Points keep their previous
position instead of a velocity, and twine is a distance constraint between two points,
corrected a few times per step. Every correction is only a fraction of the error, so a
hard shot cannot blow the net up. Panels share their edge points, so a ripple runs from
the back net into the roof and the sides.

Local space: x across the goal, y up, z from the back plane (0) towards the pitch
(z = depth is the goal line, where the posts and crossbar are).

Looks only: the ball's own forces live in sim.py (they are GoalNet in the game).
"""
import numpy as np

BACK, ROOF, LEFT, RIGHT = 1, 2, 4, 8  # panel bits

MEMORY = 10.0     # pull back to the hanging shape (1/s^2)
WAVE = 1000.0     # how strongly a point follows its neighbours' movement (1/s^2): carries the ripple
DAMPING = 1.8     # 1/s
STRETCH = 0.08    # fraction of a twine's over-length taken back per iteration
SLACK = 0.05      # the same when it is short: twine folds, it doesn't push
ITERATIONS = 2
MAX_SPEED = 20.0  # m/s, a cap on what one correction can throw a point at
PIN_REACH = 3.5   # a point moves at most this many times its distance from a tied point under the ball


class Contact:
    """A ball pressing into one or more panels. (dx, dy, dz) is the unit direction it pushes the twine."""

    def __init__(self, x, y, z, radius, d, pocket, panels):
        self.p = np.array([x, y, z], float)
        self.radius = radius
        self.d = np.array(d, float)
        self.pocket = pocket
        self.panels = panels


class NetCloth:
    def __init__(self, width=6.5, height=2.5, depth=1.5, roof=0.5, cols=28, rows=17, along=8,
                 back_sag=0.12, roof_sag=0.07):
        hw, top_back = width * 0.5, depth - roof
        pts, panels, leash = [], [], []

        def add(x, y, z):
            pts.append((x, y, z)); panels.append(0); leash.append(np.inf)
            return len(pts) - 1

        def slope_z(y):
            return min(max(y / height, 0.0), 1.0) * (depth - roof)

        self.back = np.zeros((rows + 1, cols + 1), int)
        for r in range(rows + 1):
            for c in range(cols + 1):
                u, v = c / cols, r / rows
                y = height * v
                edge = c in (0, cols) or r in (0, rows)
                sag = 0.0 if edge else back_sag * np.sin(u * np.pi) * np.sin(v * np.pi)
                self.back[r, c] = add(-hw + width * u, y, slope_z(y) - sag)

        self.roof = np.zeros((along + 1, cols + 1), int)
        self.roof[0, :] = self.back[rows, :]
        for j in range(1, along + 1):
            for c in range(cols + 1):
                u, w = c / cols, j / along
                edge = c in (0, cols) or j == along
                sag = 0.0 if edge else roof_sag * np.sin(u * np.pi) * np.sin(w * np.pi)
                self.roof[j, c] = add(-hw + width * u, height - sag, top_back + roof * w)

        def side(back_col, roof_col, x):
            g = np.zeros((rows + 1, along + 1), int)
            for r in range(rows + 1):
                y = height * r / rows
                z_back = slope_z(y)
                g[r, 0] = self.back[r, back_col]
                for k in range(1, along + 1):
                    g[r, k] = self.roof[k, roof_col] if r == rows else add(x, y, z_back + (depth - z_back) * k / along)
            return g

        self.left = side(0, 0, -hw)
        self.right = side(cols, cols, hw)

        n = len(pts)
        self.n = n
        self.rest = np.array(pts, float)
        self.P = self.rest.copy()
        self.prev = self.rest.copy()
        self.panels = np.array(panels, int)
        self.leash = np.array(leash, float)

        sticks, seen = [], set()

        def stick(a, b):
            key = (min(a, b), max(a, b))
            if a != b and key not in seen:
                seen.add(key); sticks.append((a, b))

        def panel(g, bit):
            nr, nc = g.shape
            for r in range(nr):
                for c in range(nc):
                    self.panels[g[r, c]] |= bit
                    if c + 1 < nc: stick(g[r, c], g[r, c + 1])
                    if r + 1 < nr: stick(g[r, c], g[r + 1, c])
                    if c + 1 < nc and r + 1 < nr:
                        stick(g[r, c], g[r + 1, c + 1]); stick(g[r, c + 1], g[r + 1, c])

        panel(self.back, BACK); panel(self.roof, ROOF); panel(self.left, LEFT); panel(self.right, RIGHT)

        # The frame. Twine is tied hard at the posts, the crossbar and the two rear corners; along the ground
        # it lies pegged but lifts back with a ball; along the other bars it is laced loosely enough to move a
        # little, which is what lets a ripple cross from one panel to the next.
        def lace(i, slack): self.leash[i] = min(self.leash[i], slack)
        for r in range(rows + 1): lace(self.back[r, 0], 0.15); lace(self.back[r, cols], 0.15)   # angled rear supports
        for c in range(cols + 1): lace(self.back[rows, c], 0.45)                               # rear top bar
        for j in range(along + 1): lace(self.roof[j, 0], 0.1); lace(self.roof[j, cols], 0.1)    # roof arms
        for c in range(cols + 1): lace(self.back[0, c], 0.02); lace(self.roof[along, c], 0.0)    # ground, crossbar
        for k in range(along + 1): lace(self.left[0, k], 0.02); lace(self.right[0, k], 0.02)     # ground side bars
        for r in range(rows + 1): lace(self.left[r, along], 0.0); lace(self.right[r, along], 0.0)  # posts
        lace(self.back[rows, 0], 0.0); lace(self.back[rows, cols], 0.0)

        self.pinned = self.leash <= 0.0
        pins = self.rest[self.pinned]
        d = np.linalg.norm(self.rest[:, None, :] - pins[None, :, :], axis=2)
        self.pin_dist = d.min(axis=1)

        self.sa = np.array([s[0] for s in sticks]); self.sb = np.array([s[1] for s in sticks])
        self.slen = np.linalg.norm(self.rest[self.sb] - self.rest[self.sa], axis=1)
        self.wa = (~self.pinned[self.sa]).astype(float); self.wb = (~self.pinned[self.sb]).astype(float)

        # neighbours (padded) for the wave term
        nbs = [[] for _ in range(n)]
        for a, b in sticks: nbs[a].append(b); nbs[b].append(a)
        deg = max(len(x) for x in nbs)
        self.nb = np.zeros((n, deg), int); self.nbm = np.zeros((n, deg), bool)
        for i, lst in enumerate(nbs):
            self.nb[i, :len(lst)] = lst; self.nbm[i, :len(lst)] = True
        self.nb_n = self.nbm.sum(axis=1)

        # Gauss-Seidel in colour batches: no two sticks in a batch share a point, so batches run vectorised
        used = [set() for _ in range(n)]; colour = np.zeros(len(sticks), int)
        for s, (a, b) in enumerate(sticks):
            c = 0
            while c in used[a] or c in used[b]: c += 1
            colour[s] = c; used[a].add(c); used[b].add(c)
        self.batches = [np.nonzero(colour == c)[0] for c in range(colour.max() + 1)]

    # ------------------------------------------------------------------
    def offset(self):
        return np.linalg.norm(self.P - self.rest, axis=1)

    def add_velocity(self, idx, vel, dt):
        """Change the velocity (m/s) of points `idx` by `vel` (k x 3). Tied points ignore it."""
        idx = np.asarray(idx); vel = np.asarray(vel, float)
        free = ~self.pinned[idx]
        self.prev[idx[free]] -= vel[free] * dt

    def draw_in(self, at, speed, reach, dt):
        """Kick the twine within `reach` m in towards (x, y) across the net, at up to `speed` m/s (negative: back out)."""
        d = at[None, :] - self.rest
        dist = np.linalg.norm(d, axis=1); across = np.hypot(d[:, 0], d[:, 1])
        m = (dist < reach) & (across >= 0.02)
        idx = np.nonzero(m)[0]
        v = speed * np.sin(np.pi * dist[idx] / reach) / across[idx]
        vel = np.stack([d[idx, 0] * v, d[idx, 1] * v, np.zeros(len(idx))], axis=1)
        self.add_velocity(idx, vel, dt)

    def step(self, dt, contacts):
        """One step. Returns False once every point is back where it hangs and still."""
        P, rest, prev = self.P, self.rest, self.prev
        O = P - rest
        A = (O[self.nb] * self.nbm[..., None]).sum(axis=1) / self.nb_n[:, None]

        keep = max(0.0, 1.0 - DAMPING * dt); dt2 = dt * dt; max_move = MAX_SPEED * dt
        V = (P - prev) * keep
        m2 = (V * V).sum(axis=1)
        big = m2 > max_move ** 2
        V[big] *= (max_move / np.sqrt(m2[big]))[:, None]
        new = P + V + (WAVE * (A - O) - MEMORY * O) * dt2
        free = ~self.pinned
        prev[free] = P[free]
        P[free] = new[free]

        for _ in range(ITERATIONS):
            for b in self.batches:
                a_, b_ = self.sa[b], self.sb[b]
                wa, wb = self.wa[b], self.wb[b]
                dv = P[b_] - P[a_]
                d = np.linalg.norm(dv, axis=1)
                ok = ((wa + wb) > 0) & (d > 1e-6)
                L = self.slen[b]
                k = np.where(d > L, STRETCH, SLACK)
                f = np.where(ok, (d - L) / np.where(d > 1e-6, d, 1) * k / np.where(wa + wb > 0, wa + wb, 1), 0.0)
                P[a_] += dv * (f * wa)[:, None]
                P[b_] -= dv * (f * wb)[:, None]
            lim = (self.leash > 0) & np.isfinite(self.leash)
            o = self.offset()
            over = lim & (o > self.leash)
            if over.any():
                s = self.leash[over] / o[over]
                P[over] = rest[over] + (P[over] - rest[over]) * s[:, None]
            # Last, so the ball wins over twine and lacing: it is never drawn through the net.
            for c in contacts: self._press(c)

        moving = len(contacts) > 0
        if not moving:
            still = 0.03 * dt
            v = np.linalg.norm(P - prev, axis=1)
            moving = bool((v > still).any() or (self.offset() > 0.01).any())
        if not moving: self.reset()
        return moving

    def _press(self, c):
        P, rest = self.P, self.rest
        r2 = c.radius ** 2; pocket = max(c.pocket, c.radius + 0.01)
        along = float(c.p @ c.d)
        e = rest - c.p
        ep = e @ c.d
        lat2 = np.maximum(0.0, (e * e).sum(axis=1) - ep * ep)
        m = ((self.panels & c.panels) != 0) & (~self.pinned) & (lat2 < pocket ** 2)
        idx = np.nonzero(m)[0]
        if len(idx) == 0: return
        l2 = lat2[idx]
        wraps = l2 < r2
        target = np.empty(len(idx))
        target[wraps] = along + np.sqrt(r2 - l2[wraps])
        sm = ~wraps
        rest_d = rest[idx[sm]] @ c.d
        f = (pocket - np.sqrt(l2[sm])) / (pocket - c.radius)
        f = f * f * (3 - 2 * f)
        target[sm] = rest_d + (along - rest_d) * f
        push = target - P[idx] @ c.d
        off = np.linalg.norm(P[idx] - rest[idx], axis=1)
        push = np.minimum(push, PIN_REACH * self.pin_dist[idx] - off)
        ok = push > 0
        P[idx[ok]] += c.d[None, :] * push[ok][:, None]

    def reset(self):
        self.P[:] = self.rest; self.prev[:] = self.rest

    def max_stretch_ratio(self):
        return float((np.linalg.norm(self.P[self.sb] - self.P[self.sa], axis=1) / self.slen).max())
