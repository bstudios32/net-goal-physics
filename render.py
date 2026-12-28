"""Peil 28 goal-net film.  python render.py out.mp4  |  python render.py --stills DIR

Five shots, each live at full speed and then as a slow-motion replay from its own camera. numpy + OpenCV, no engine.
Twine is shaded by how far it has bent (NetCloth.Shade in the game). In replays, twine that is pushed out turns gold.
"""
import os, subprocess, sys
from multiprocessing import Pool
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import sim as S
from netcloth import NetCloth
from track import Track, timeline, FPS, TITLE, END, WIPE

HERE = os.path.dirname(os.path.abspath(__file__))
WX, HY = 1920, 1080
cv2.setNumThreads(2)


def ffmpeg():
    if os.environ.get("FFMPEG"): return os.environ["FFMPEG"]
    try:
        import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError: return "ffmpeg"


# ---- Peil colours (RGB, from the game's replay wipe and menus), used as BGR ------------------------------
INK, GOLD, PURPLE = (13, 18, 28), (242, 199, 38), (117, 51, 178)
STUDIO = "B_______ STUDIOS"      # name held back for now
PAPER, DIM = (247, 247, 245), (150, 160, 176)
bgr = lambda c: tuple(int(x) for x in c[::-1])
SUN = np.array([0.3, 0.8, 0.5]); SUN /= np.linalg.norm(SUN)
VOID = np.array((20, 14, 10), float)      # the night past the lights, BGR


# ---- camera ----------------------------------------------------------------------------------------------
class Camera:
    def __init__(self, pos, target, fov):
        self.pos = np.array(pos, float)
        f = np.array(target, float) - self.pos; f /= np.linalg.norm(f)
        r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r)
        self.R = np.stack([r, np.cross(r, f), f])
        self.focal = (WX / 2) / np.tan(np.radians(fov) / 2)
        K = np.array([[self.focal, 0, WX / 2], [0, -self.focal, HY / 2], [0, 0, 1.0]])
        self.M = K @ self.R                                   # world offset -> homogeneous pixel
        self.front = self.pos[2] > S.DEPTH
        self.horizon = HY / 2 + self.focal * f[1] / np.hypot(f[0], f[2])

    def project(self, P):
        q = (np.asarray(P, float) - self.pos) @ self.M.T
        z = np.maximum(q[..., 2], 1e-3)
        return q[..., :2] / z[..., None], q[..., 2]

    def plane(self, origin, u, v):
        """Homography from (a, b, 1) on the plane origin + a u + b v to pixels."""
        o = np.array(origin, float) - self.pos
        return self.M @ np.stack([np.array(u, float), np.array(v, float), o], axis=1)


# ---- things that are painted once ------------------------------------------------------------------------
def font(size, bold=True):
    return ImageFont.truetype(os.path.join(HERE, "fonts", "Roboto-Bold.ttf" if bold else "Roboto-Medium.ttf"), size)


_text = {}
def text(s, size, col, bold=True, slant=0.0):
    """A line of type as (BGR image, alpha)."""
    key = (s, size, col, bold, slant)
    if key not in _text:
        f = font(size, bold); x0, y0, x1, y1 = f.getbbox(s); asc, desc = f.getmetrics()
        lean = int(slant * (asc + desc)) + 2
        im = Image.new("L", (x1 + lean + 6, asc + desc), 0)
        ImageDraw.Draw(im).text((2, 0), s, font=f, fill=255)
        if slant: im = im.transform(im.size, Image.AFFINE, (1, slant, -slant * asc, 0, 1, 0), Image.BICUBIC)
        a = np.array(im, np.float32)[..., None] / 255
        _text[key] = a
    return _text[key], np.array(bgr(col), np.float32)


def put(img, item, x, y, alpha=1.0, right=False):
    a, col = item; h, w = a.shape[:2]
    if right: x -= w
    x, y = int(x), int(y); x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, WX), min(y + h, HY)
    if x1 <= x0 or y1 <= y0 or alpha <= 0: return
    a = a[y0 - y:y1 - y, x0 - x:x1 - x] * alpha
    r = img[y0:y1, x0:x1]; r[:] = (r * (1 - a) + col * a).astype(np.uint8)


def make_turf(px=56, x=(-22, 22), z=(-7, 27)):
    rng = np.random.default_rng(28)
    w, h = (x[1] - x[0]) * px, (z[1] - z[0]) * px
    X = np.linspace(x[0], x[1], w, dtype=np.float32)[None]; Z = np.linspace(z[0], z[1], h, dtype=np.float32)[:, None]
    fine = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 1.1) * 3
    broad = cv2.resize(rng.standard_normal((h // 90, w // 90)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    band = np.where(np.floor((Z - S.DEPTH) / 4.0) % 2 == 0, 1.0, 0.80)
    lum = band * (1 + 0.11 * fine + 0.045 * broad)
    light = np.exp(-((X / 12.5) ** 2 + ((Z - 4.0) / 10.5) ** 2))      # one pool of floodlight over the goalmouth
    edge = np.clip((22 - np.abs(X)) / 5, 0, 1) * np.clip((Z - z[0]) / 2, 0, 1) * np.clip((z[1] - Z) / 6, 0, 1)
    lit = (0.05 + 0.95 * light)[..., None] * edge[..., None]
    turf = np.array((46, 98, 58), np.float32) * lum[..., None]
    tex = VOID * (1 - lit) + turf * lit
    T = np.array([[1 / px, 0, x[0]], [0, 1 / px, z[0]], [0, 0, 1.0]])
    return np.clip(tex, 0, 255).astype(np.uint8), T


def make_board(length=30.0, height=0.95, px=90):
    w, h = int(length * px), int(height * px)
    im = Image.new("RGB", (w, h), (16, 22, 36)); d = ImageDraw.Draw(im)
    d.rectangle((0, 0, w, 2), fill=tuple(int(c * 0.40) for c in GOLD))
    f = font(50); step = int(6.0 * px)
    for i, x in enumerate(range(60, w, step)):
        d.text((x, 17), "PEIL 28" if i % 2 == 0 else STUDIO, font=f, fill=(122, 130, 146) if i % 2 == 0 else (60, 68, 86))
    a = np.array(im)[..., ::-1].astype(np.float32)
    fall = np.exp(-(np.linspace(-1, 1, w) / 0.62) ** 2)[None, :, None]
    a = VOID * (1 - fall) + a * fall
    T = np.array([[length / w, 0, -length / 2], [0, -height / h, height], [0, 0, 1.0]])
    return a.astype(np.uint8), T, w, h


def make_ball_faces(n=256):
    """Six cube faces of three strips each: 18 panels. Two carry the wordmark."""
    faces = []
    for k in range(6):
        im = Image.new("L", (n, n), 236); d = ImageDraw.Draw(im)
        if k in (0, 3, 4):
            try: f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Brush Script.ttf", 84)
            except OSError: f = font(60)
            d.text((n / 2, n / 2), "Peil 28", font=f, fill=26, anchor="mm")
        for y in (0, n // 3, 2 * n // 3, n): d.line((0, y, n, y), fill=52, width=7)
        for x in (0, n): d.line((x, 0, x, n), fill=52, width=7)
        faces.append(cv2.GaussianBlur(np.array(im), (0, 0), 1.0))
    return np.stack(faces).astype(np.float32)


TURF = BOARD = FACES = VIGNETTE = None
def paint():
    global TURF, BOARD, FACES, VIGNETTE
    TURF, BOARD, FACES = make_turf(), make_board(), make_ball_faces()
    y, x = np.mgrid[0:HY, 0:WX].astype(np.float32)
    v = 1 - 0.30 * np.clip(((x / WX - 0.5) ** 2 + (y / HY - 0.5) ** 2) * 2, 0, 1) ** 1.4
    VIGNETTE = cv2.merge([(v * 255).astype(np.uint8)] * 3)


# ---- the net ---------------------------------------------------------------------------------------------
def spline(n, k):
    """Catmull-Rom weights: n grid points -> (n-1)*k+1 points on a smooth curve through them."""
    M = np.zeros(((n - 1) * k + 1, n))
    for i in range(len(M)):
        a = min(i // k, n - 2); t = (i - a * k) / k
        w = 0.5 * np.array([-t + 2 * t * t - t ** 3, 2 - 5 * t * t + 3 * t ** 3, t + 4 * t * t - 3 * t ** 3, -t * t + t ** 3])
        for j, wj in zip(range(a - 1, a + 3), w):
            if j < 0: M[i, 0] += 2 * wj; M[i, 1] -= wj
            elif j >= n: M[i, n - 1] += 2 * wj; M[i, n - 2] -= wj
            else: M[i, j] += wj
    return M


def normals(Q):
    n = np.cross(np.gradient(Q, axis=1), np.gradient(Q, axis=0))
    return n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-9)


class Net:
    def __init__(self, cloth, k=2):
        self.grids = [cloth.back, cloth.roof, cloth.left, cloth.right]
        self.w = [(spline(g.shape[0], k), spline(g.shape[1], k)) for g in self.grids]
        self.rest = [self.fine(i, cloth.rest) for i in range(4)]
        self.rest_n = [normals(q) for q in self.rest]

    def fine(self, i, P):
        a, b = self.w[i]; return np.einsum("ij,jkl,mk->iml", a, P[self.grids[i]], b, optimize=True)

    def segments(self, P):
        """Ends, brightness and how far each piece of twine is pushed out (m)."""
        A, B, br, off = [], [], [], []
        for i in range(4):
            Q = self.fine(i, P); n = normals(Q); n0 = self.rest_n[i]
            flip = np.sign((n * n0).sum(axis=2, keepdims=True)); flip[flip == 0] = 1
            d = n * flip - n0
            b = np.clip(1 + 1.4 * (d @ SUN) - 1.0 * np.linalg.norm(d, axis=2), 0.30, 1.25)
            o = np.linalg.norm(Q - self.rest[i], axis=2)
            for p, q in ((np.s_[:-1], np.s_[1:]), (np.s_[:, :-1], np.s_[:, 1:])):
                A.append(Q[p].reshape(-1, 3)); B.append(Q[q].reshape(-1, 3))
                br.append((b[p] + b[q]).ravel() / 2); off.append((o[p] + o[q]).ravel() / 2)
        return tuple(np.concatenate(x) for x in (A, B, br, off))


def fixed(p): return np.round(np.clip(p, -4000, 6000) * 16).astype(np.int32)


def draw_net(img, cam, seg, split, behind, tint):
    a, b, br, off = seg
    pa, za = cam.project(a); pb, zb = cam.project(b); z = (za + zb) / 2
    keep = (z > split) if behind else (z <= split)
    keep &= (za > 0.15) & (zb > 0.15)
    lines = fixed(np.stack([pa, pb], axis=1))
    lit = np.clip(br * np.clip(1.12 - (z - 5) / 26, 0.62, 1.0), 0, 1.15) / 1.15
    gold = np.clip((off - 0.10) / 0.75, 0, 1) * tint
    thick = np.where(cam.focal * 0.0042 / np.maximum(z, 0.1) > 1.7, 2, 1)
    L, G = (lit * 11).astype(int), (gold * 5).astype(int)
    key = np.where(keep, thick * 1000 + L * 10 + G, -1)
    order = np.argsort(key, kind="stable"); ks, first = np.unique(key[order], return_index=True)
    for k, grp in zip(ks, np.split(order, first[1:])):
        if k < 0: continue
        t, l, g = k // 1000, (k % 1000) // 10 / 11, k % 10 / 5
        col = np.array((226, 232, 234)) * (1 - g) + np.array(bgr(GOLD)) * g
        # quiet: twine never reaches full white, so ball, posts and type stay the brightest things
        col = np.array((38, 40, 32)) * (1 - 0.86 * l) + col * 0.86 * l
        cv2.polylines(img, list(lines[grp]), False, tuple(float(c) for c in col), int(t), cv2.LINE_AA, 4)


# ---- the rest of the scene -------------------------------------------------------------------------------
def on_ground(p):
    p = np.asarray(p, float); return p - SUN * (p[..., 1:2] / SUN[1])


def clip_line(cam, p, q, near=0.25):
    p, q = np.array(p, float), np.array(q, float)
    dp, dq = ((x - cam.pos) @ cam.R[2] for x in (p, q))
    if dp < near and dq < near: return None
    if dp < near: p = p + (q - p) * (near - dp) / (dq - dp)
    if dq < near: q = q + (p - q) * (near - dq) / (dp - dq)
    return p, q


def strip(img, cam, p, q, side, col):
    """A flat strip `side` (vector) wide from p to q."""
    c = clip_line(cam, p, q)
    if c is None: return
    s = np.array(side) / 2
    pts, _ = cam.project(np.array([c[0] - s, c[1] - s, c[1] + s, c[0] + s]))
    cv2.fillConvexPoly(img, fixed(pts), col, cv2.LINE_AA, 4)


def warp(img, tex, H, y0, y1):
    """Lay a texture into rows y0..y1 of the picture."""
    y0, y1 = max(int(y0), 0), min(int(y1), HY)
    if y1 - y0 < 2: return
    shift = np.array([[1, 0, 0], [0, 1, -y0], [0, 0, 1.0]])
    img[y0:y1] = cv2.warpPerspective(tex, shift @ H, (WX, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(VOID))


def ground(cam):
    img = np.empty((HY, WX, 3), np.uint8); img[:] = VOID.astype(np.uint8)
    tex, T = TURF
    warp(img, tex, cam.plane((0, 0, 0), (1, 0, 0), (0, 0, 1)) @ T, cam.horizon + 2, HY)
    line = (150, 172, 158); d, w = S.DEPTH, 0.07
    strip(img, cam, (-17, 0, d), (17, 0, d), (0, 0, w), line)
    box, out = S.W / 2 + 5.5, d + 5.5                          # six-yard box
    for x in (-box, box): strip(img, cam, (x, 0, d), (x, 0, out), (w, 0, 0), line)
    strip(img, cam, (-box, 0, out), (box, 0, out), (0, 0, w), line)
    if cam.front:
        a, T, w, h = BOARD
        H = cam.plane((0, 0, -4.2), (1, 0, 0), (0, 1, 0)) @ T
        layer = cv2.warpPerspective(a, H, (WX, HY), flags=cv2.INTER_AREA)
        quad = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1.0]]) @ H.T
        if (quad[:, 2] > 0.2).all():
            m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (WX, HY), flags=cv2.INTER_NEAREST)
            cv2.copyTo(layer, m, img)
    return img


def shadows(img, cam, net, P, ball):
    m = np.zeros((HY // 2, WX // 2), np.uint8)
    for g in net.grids:
        Q = on_ground(P[g]); p, z = cam.project(Q); p = p / 2
        ok = z > 0.3
        rows = [p[i] for i in range(len(p)) if ok[i].all()] + [p[:, j] for j in range(p.shape[1]) if ok[:, j].all()]
        cv2.polylines(m, [fixed(r) for r in rows], False, 70, 1, cv2.LINE_AA, 4)
    for x in (-S.W / 2, S.W / 2):
        p, z = cam.project(on_ground(np.array([(x, 0, S.DEPTH), (x, S.H, S.DEPTH)])))
        if (z > 0.3).all(): cv2.line(m, *[tuple(int(v) for v in q) for q in p / 2], 120, 2, cv2.LINE_AA)
    c = on_ground(ball); t = np.linspace(0, 2 * np.pi, 24)
    ring = np.stack([c[0] + np.cos(t) * S.BALL_R * 1.05, 0 * t, c[2] + np.sin(t) * S.BALL_R * 1.25], axis=1)
    p, z = cam.project(ring)
    if (z > 0.3).all(): cv2.fillPoly(m, [fixed(p / 2)], int(210 / (1 + 0.5 * ball[1])), cv2.LINE_AA, 4)
    m = cv2.resize(cv2.GaussianBlur(m, (0, 0), 1.0), (WX, HY))
    y0 = max(int(cam.horizon) + 2, 0)
    if y0 >= HY - 2: return
    k = 255 - (m[y0:].astype(np.uint16) * 165 // 255).astype(np.uint8)
    img[y0:] = cv2.multiply(img[y0:], cv2.merge([k, k, k]), scale=1 / 255)


def posts(img, cam):
    """A soccer-style frame: two uprights that stop at the crossbar."""
    r, d, hw = S.POST_R, S.DEPTH, S.W / 2
    right = cam.R[0]
    def tube(p, q, across):
        across = across / np.linalg.norm(across)
        strip(img, cam, p, q, across * 2 * r, (150, 154, 152))
        strip(img, cam, np.array(p) + across * r * 0.30, np.array(q) + across * r * 0.30, across * r * 1.4, (232, 236, 236))
    side = np.array([right[0], 0, right[2]])
    for x in sorted((-hw, hw), key=lambda x: -np.hypot(x - cam.pos[0], d - cam.pos[2])): tube((x, 0, d), (x, S.H + r, d), side)
    tube((-hw - r, S.H, d), (hw + r, S.H, d), np.array([0, 1.0, 0]))


def ball_sprite(cam, p, R, rad):
    n = int(np.ceil(rad)) + 2
    y, x = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32); rr = np.hypot(x, y)
    s = np.clip(1 - (rr / rad) ** 2, 0, 1)
    v = np.stack([x / rad, -y / rad, -np.sqrt(s)], axis=-1) @ cam.R      # surface normal in the world
    q = v @ R; a = np.abs(q); k = a.argmax(axis=-1)
    m = np.take_along_axis(a, k[..., None], -1)[..., 0] + 1e-6
    neg = np.take_along_axis(q, k[..., None], -1)[..., 0] < 0
    u = np.choose(k, [q[..., 1], q[..., 2], q[..., 0]]) / m; w = np.choose(k, [q[..., 2], q[..., 0], q[..., 1]]) / m
    f = FACES.shape[1] - 1
    lum = FACES[k + 3 * neg, ((w + 1) / 2 * f).astype(int).clip(0, f), ((u + 1) / 2 * f).astype(int).clip(0, f)]
    lum = lum * (0.42 + 0.62 * np.clip(v @ SUN, 0, 1))
    alpha = np.clip(rad - rr + 0.5, 0, 1)
    return np.stack([lum * 0.97, lum, lum], -1), alpha[..., None], n


def draw_ball(img, cam, tr, t, dt):
    """The ball, smeared over half the frame's time so that a fast shot reads as movement rather than as dots."""
    p, z = cam.project(tr.ball(t))
    if z < 0.4: return
    rad = float(cam.focal * S.BALL_R / z)
    q, _ = cam.project(tr.ball(t - dt * 0.5)); far = float(np.linalg.norm(p - q))
    n = int(np.clip(far / max(rad * 0.22, 1), 1, 24))
    col, al, h = ball_sprite(cam, tr.ball(t), tr.spin(t), rad)
    pts = [cam.project(tr.ball(t - dt * 0.5 * i / max(n - 1, 1)))[0] for i in range(n)]
    lo = np.floor(np.min(pts, axis=0)).astype(int) - h - 1; hi = np.ceil(np.max(pts, axis=0)).astype(int) + h + 2
    lo0, hi0 = np.maximum(lo, 0), np.minimum(hi, (WX, HY))
    if (hi0 <= lo0).any() or (hi - lo > 4000).any(): return
    C = np.zeros((hi[1] - lo[1], hi[0] - lo[0], 3), np.float32); A = np.zeros(C.shape[:2] + (1,), np.float32)
    for c in pts:
        x, y = c - lo - h; M = np.float32([[1, 0, x], [0, 1, y]]); size = (C.shape[1], C.shape[0])
        al2 = cv2.warpAffine(al.astype(np.float32), M, size)[..., None]
        A += al2 / n; C += cv2.warpAffine((col * al).astype(np.float32), M, size) / n
    cut = np.s_[lo0[1] - lo[1]:hi0[1] - lo[1], lo0[0] - lo[0]:hi0[0] - lo[0]]
    r = img[lo0[1]:hi0[1], lo0[0]:hi0[0]]
    r[:] = np.clip(r * (1 - A[cut]) + C[cut], 0, 255).astype(np.uint8)


def draw_trail(img, cam, tr, t, span):
    """One flat gold ribbon, tapering to nothing."""
    ts = np.linspace(max(t - span, 0), t, 26)
    if ts[-1] - ts[0] < 0.01: return
    p, z = cam.project(np.array([tr.ball(s) for s in ts]))
    p, z = p[z > 0.4], z[z > 0.4]
    if len(p) < 3: return
    d = np.gradient(p, axis=0); ln = np.linalg.norm(d, axis=1, keepdims=True)
    if ln.sum() < 12: return
    nrm = np.stack([-d[:, 1], d[:, 0]], 1) / (ln + 1e-6)
    w = (cam.focal * S.BALL_R / z * 0.42 * np.linspace(0, 1, len(p)) ** 1.3)[:, None]
    layer = img.copy()
    for i in range(len(p) - 1):
        cv2.fillConvexPoly(layer, fixed(np.array([p[i] - nrm[i] * w[i], p[i + 1] - nrm[i + 1] * w[i + 1],
                                                  p[i + 1] + nrm[i + 1] * w[i + 1], p[i] + nrm[i] * w[i]])), bgr(GOLD), cv2.LINE_8, 4)
    cv2.addWeighted(layer, 0.55, img, 0.45, 0, img)


def scene(cam, tr, net, t, dt, replay):
    P = tr.net(t); ball = tr.ball(t); inside = ball[2] < S.DEPTH
    img = ground(cam)
    shadows(img, cam, net, P, ball)
    _, bz = cam.project(ball); seg = net.segments(P); tint = 0.9 if replay else 0.0
    def the_ball():
        if t > 0: draw_trail(img, cam, tr, t, 0.09)
        draw_ball(img, cam, tr, t, dt)
    if not cam.front:
        if not inside: the_ball()
        posts(img, cam)
    draw_net(img, cam, seg, bz, True, tint)
    if inside: the_ball()
    draw_net(img, cam, seg, bz, False, tint)
    if cam.front:
        posts(img, cam)
        if not inside: the_ball()
    return cv2.multiply(img, VIGNETTE, scale=1 / 255)


# ---- cameras: one broadcast view for live, one per replay (from, to over the replay) ---------------------
LIVE = dict(pos=((-7.4, 2.5, 13.2), (-7.0, 2.4, 12.6)), at=((0.3, 0.85, 1.0), (0.3, 0.85, 1.0)), fov=(37, 35))
LIVE_WIDE = dict(pos=((7.6, 2.7, 13.0), (7.2, 2.6, 12.5)), at=((-0.4, 0.85, 1.0), (-0.4, 0.85, 1.0)), fov=(38, 36))
REPLAY = [
    dict(pos=((3.6, 1.5, -5.6), (2.7, 1.55, -5.2)), at=((0.9, 1.55, 1.0), (1.0, 1.45, 1.0)), fov=(46, 44)),    # behind the net
    dict(pos=((-2.6, 0.55, 8.0), (-2.0, 0.6, 7.2)), at=((0.1, 0.95, 0.5), (0.0, 0.95, 0.5)), fov=(44, 42)),    # low, out in front
    dict(pos=((-6.2, 1.7, 7.2), (-5.7, 1.6, 6.6)), at=((-1.5, 0.95, 0.4), (-1.4, 0.85, 0.4)), fov=(42, 40)),   # from the wing
    dict(pos=((-8.2, 1.3, 4.6), (-7.9, 1.25, 3.9)), at=((-3.1, 0.75, 0.6), (-3.1, 0.7, 0.6)), fov=(46, 44)),   # outside the side netting
    dict(pos=((2.6, 0.5, 7.0), (2.1, 0.5, 6.4)), at=((-0.2, 1.65, 1.0), (-0.3, 1.45, 0.9)), fov=(46, 45)),     # up at the bar
]
LIVES = [LIVE, LIVE, LIVE_WIDE, LIVE_WIDE, LIVE]


def view(c, k):
    k = k * k * (3 - 2 * k); m = lambda a: np.array(a[0]) * (1 - k) + np.array(a[1]) * k
    return Camera(m(c["pos"]), m(c["at"]), float(m(c["fov"])))


# ---- graphics: flat, square, one accent ------------------------------------------------------------------
def slab(img, x, y, w, h, col, a=1.0):
    x, y, w, h = (int(v) for v in (x, y, w, h))
    if w <= 0 or h <= 0: return
    r = img[y:y + h, x:x + w]; r[:] = (r * (1 - a) + np.array(bgr(col)) * a).astype(np.uint8)


ease = lambda k: 1 - (1 - min(max(k, 0.0), 1.0)) ** 3


def lower_third(img, spec, age, replay):
    k = ease(age / 0.35)
    name = text(spec["name"], 46, PAPER); sub = text(f'{spec["speed"] * 3.6:.0f} km/h', 32, DIM, False)
    w = max(name[0].shape[1], 300) + 62; x, y, h = 90, 878, 116
    slab(img, x, y, w * k, h, INK, 0.92); slab(img, x, y, 7, h, GOLD)
    a = ease((age - 0.12) / 0.3)
    put(img, name, x + 32, y + 10, a); put(img, sub, x + 32, y + 66, a)
    if replay:
        tag = text("SLOW MOTION", 28, GOLD); slab(img, x, y - 48, (tag[0].shape[1] + 44) * k, 48, INK, 0.92); slab(img, x, y - 48, 7, 48, GOLD)
        put(img, tag, x + 32, y - 40, a)


def pushed(img, tr, t, age):
    """How far the net has gone, with its profile beside it: hanging (dim) and now."""
    a = ease((age - 0.2) / 0.3); side = tr.side; w = 0 if side else 190; x0, y0, h = WX - 90 - w, 846, 148
    slab(img, x0 - 260, y0, w + 260, h, INK, 0.92 * a)
    cm = tr.pushed(t) * 100
    put(img, text("Net pushed", 28, DIM, False), x0 - 232, y0 + 18, a)
    put(img, text(f"{cm:.0f} cm", 60, GOLD if cm >= 1 else PAPER), x0 - 234, y0 + 56, a)
    if side: return        # the profile is a slice through the back net, which this shot never reaches
    c = tr.cloth; P = tr.net(t); ball = tr.ball(t)
    col = int(np.clip(round((ball[0] / S.W + 0.5) * (c.back.shape[1] - 1)), 1, c.back.shape[1] - 2))
    sc = (h - 34) / 2.75
    def pt(q): return np.stack([x0 + 92 - (q[..., 2] - 0.2) * sc, y0 + h - 16 - q[..., 1] * sc], -1)
    for Q, shade_, th in ((c.rest, 0.35, 1), (P, 1.0, 2)):
        ids = np.concatenate([c.back[:, col], c.roof[1:, col]])
        cv2.polylines(img, [fixed(pt(Q[ids]))], False, tuple(int(v * shade_ * a + 28 * (1 - a)) for v in bgr(PAPER)), th, cv2.LINE_AA, 4)
    p = pt(ball); post = pt(np.array([[0, 0, S.DEPTH], [0, 2.75, S.DEPTH]]))
    cv2.polylines(img, [fixed(post)], False, bgr(DIM), 3, cv2.LINE_AA, 4)
    if x0 + 6 < p[0] < x0 + w - 6 and y0 + 6 < p[1] < y0 + h - 4:
        cv2.circle(img, tuple(int(v) for v in fixed(p)), int(S.BALL_R * sc * 1.25 * 16), bgr(GOLD), -1, cv2.LINE_AA, 4)


def wipe(img, k):
    """The game's replay wipe: a leaning ink panel with gold and purple edges. k 0..1; at 0.5 it covers the picture."""
    s = (k - 0.5) * 2; s = np.sign(s) * abs(s) ** 1.7           # quick in, a beat closed, quick out
    cx = WX / 2 + s * WX * 1.55; hw = WX * 0.80; lean = 0.2126 * HY / 2; e = WX * 0.012
    for grow, col in ((e * 3.2, PURPLE), (e, GOLD), (0, INK)):
        q = np.array([[cx - hw - grow + lean, 0], [cx + hw + grow + lean, 0], [cx + hw + grow - lean, HY], [cx - hw - grow - lean, HY]])
        cv2.fillConvexPoly(img, fixed(q), bgr(col), cv2.LINE_AA, 4)
    m = text("PEIL 28", 104, PAPER, slant=0.2); put(img, m, cx - m[0].shape[1] / 2, HY / 2 - 66)


def card(img, line, sub, age):
    img[:] = np.array(bgr(INK), np.uint8)
    k = ease(age / 0.5); m = text("PEIL 28", 176, PAPER, slant=0.2)
    y = 380; put(img, text(STUDIO, 34, GOLD), 160, y - 34, k); put(img, m, 150, y, k)
    slab(img, 158, y + 226, 150 * k, 7, GOLD)
    a = ease((age - 0.2) / 0.4)
    put(img, text(line, 54, PAPER, False), 154, y + 262, a); put(img, text(sub, 34, DIM, False), 155, y + 336, a)


# ---- putting it together ---------------------------------------------------------------------------------
class Film:
    def __init__(self):
        paint()
        self.tracks = [Track(s) for s in S.SCENARIOS]
        self.nets = [Net(t.cloth) for t in self.tracks]
        self.cuts, self.total = timeline(self.tracks)
        self.wipes = [int(TITLE * FPS)] + [f for f, kind, _, _ in self.cuts if kind == "replay"] + [self.total - int(END * FPS)]

    def frame(self, f):
        img = np.empty((HY, WX, 3), np.uint8)
        if f < self.wipes[0]: card(img, "Goal net physics", "Five shots, one piece of cloth", f / FPS)
        elif f >= self.wipes[-1]: card(img, "Open source net physics", "Python port of the game's net", (f - self.wipes[-1]) / FPS + 9)
        else:
            f0, kind, i, times = [c for c in self.cuts if c[0] <= f][-1]
            j = f - f0; t = times[j]; tr = self.tracks[i]; replay = kind == "replay"
            dt = (times[min(j + 1, len(times) - 1)] - times[max(j - 1, 0)]) / 2 or 1 / FPS
            cam = view((REPLAY if replay else LIVES)[i], j / (len(times) - 1))
            img = scene(cam, tr, self.nets[i], t, dt, replay)
            lower_third(img, tr.spec, j / FPS - (WIPE / 2 if replay or i == 0 else 0), replay)
            if replay: pushed(img, tr, t, j / FPS - WIPE / 2)
        for c in self.wipes:
            k = 0.5 + (f - c) / FPS / WIPE
            if 0 < k < 1: wipe(img, k)
        return img


FILM = None
def work(job):
    global FILM
    a, b, path = job
    FILM = FILM or Film()
    p = subprocess.Popen([ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WX}x{HY}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-threads", "2", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for f in range(a, b): p.stdin.write(FILM.frame(f).tobytes())
    p.stdin.close()
    if p.wait(): raise RuntimeError("ffmpeg failed")
    print(f"frames {a}-{b}", flush=True); return path


def main():
    if "--stills" in sys.argv:
        out = sys.argv[sys.argv.index("--stills") + 1]; os.makedirs(out, exist_ok=True)
        film = Film(); print("frames", film.total, "seconds", film.total / FPS)
        pick = [60, film.wipes[1] - 9]
        for f0, kind, i, times in film.cuts:
            tr = film.tracks[i]; at = (tr.goal + 0.05) if kind == "live" else tr.goal + 0.13
            pick.append(f0 + int(np.argmin(np.abs(np.array(times) - at))))
        for f in pick: cv2.imwrite(f"{out}/f{f:05d}.jpg", film.frame(f))
        return
    out = sys.argv[1] if len(sys.argv) > 1 else "goal-net-peil28.mp4"
    n = timeline([Track(s) for s in S.SCENARIOS])[1]; step = 180
    jobs = [(a, min(a + step, n), f"{out}.{a:05d}.mp4") for a in range(0, n, step)]
    with Pool(int(os.environ.get("JOBS", 2))) as pool: parts = pool.map(work, jobs, chunksize=1)
    with open(out + ".txt", "w") as fh: fh.writelines(f"file '{os.path.abspath(p)}'\n" for p in parts)
    import sound
    wav = sound.build(out + ".wav")
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", out + ".txt", "-i", wav, "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out], check=True)
    for p in parts + [out + ".txt", wav]: os.remove(p)


if __name__ == "__main__": main()
