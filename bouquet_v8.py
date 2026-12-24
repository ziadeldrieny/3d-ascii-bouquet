#!/usr/bin/env python3
"""Bouquet v8 core - petal separation: part-ID channel + depth-crevice seam (lilium-style), directional seam glyphs, per-petal value stagger. Based on v5 core - P0 speed+smoothness: soft-z bincount G-buffer,
float32 SoA, glyph hysteresis+EMA, per-head springs, travelling wave, gusts.
Based on v4 fix-list implementation. - fix-list implementation.
Pink sakura/rose bouquet + ONE purple accent (bow), muted green stems.
Per-part transforms + 15s assemble->bloom->orbit/zoom->dissolve loop,
real normals + N.L key/rim/spec/depth-dim/nook AO, petal groove+vein+notch,
ribbon-patch bow, 2x supersampled G-buffer, tonemap 1-exp(-1.3x),
luma ramp with sparse crevices, semantic words in highlights,
directional edge glyphs.
"""
import math
import numpy as np

RAMP = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
WORDS = {0: 'petal', 1: 'rose', 2: 'bow', 3: 'stem', 4: 'leaf', 5: 'bloom'}
GLYPHS = list(RAMP) + sorted(set(''.join(WORDS.values()))) + ['|', '-']
GLYPH_CODE = {c: i for i, c in enumerate(GLYPHS)}
WORD_CODES = {m: [GLYPH_CODE[c] for c in w] for m, w in WORDS.items()}
_TONEMAP_LUT = 1 - np.exp(-2.05 * np.arange(512) / 340.0)
# material ids: 0 petal, 1 centre, 2 bow, 3 stem, 4 leaf, 5 falling petal

# pink-only flowers, separated by VALUE (not hue): (x,y,z,r,tiltx,tilty,value)
FLOWERS = [
    ( 0.00,  0.52, 0.34, 0.37, -0.28,  0.00, 1.05),
    (-0.58,  0.40, 0.12, 0.32, -0.24,  0.45, 0.76),
    ( 0.58,  0.40, 0.12, 0.32, -0.24, -0.45, 0.92),
    (-0.34,  0.96, 0.04, 0.30, -0.45,  0.30, 0.98),
    ( 0.34,  0.96, 0.04, 0.30, -0.45, -0.30, 0.72),
    (-0.80,  0.84,-0.16, 0.28, -0.38,  0.65, 0.86),
    ( 0.80,  0.84,-0.16, 0.28, -0.38, -0.65, 0.66),
]
PINK_BASE = np.array([0.60, 0.03, 0.26])
PINK_MID  = np.array([0.98, 0.16, 0.44])
PINK_TIP  = np.array([1.00, 0.58, 0.72])
BOW_COL   = np.array([0.52, 0.22, 1.00])
STEM_COL  = np.array([0.09, 0.44, 0.17])
LEAF_COL  = np.array([0.03, 0.20, 0.08])
CENTRE_COL= np.array([1.00, 0.58, 0.05])
KEY = np.array([-0.45, 0.65, 0.62]); KEY /= np.linalg.norm(KEY)
FILL = np.array([0.7, 0.1, 0.4]); FILL /= np.linalg.norm(FILL)

def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def rot_mat(ax, ay):
    ca, sa, cb, sb = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay)
    Rx = np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]])
    Ry = np.array([[cb,0,sb],[0,1,0],[-sb,0,cb]])
    return Ry @ Rx

def petal_grid(nu=15, nv=9):
    """Petal with groove, vein-ready uv, tip notch. Returns pos, normal, u, v."""
    u = np.linspace(0, 1, nu)[:, None] * np.ones((1, nv))
    v = np.ones((nu, 1)) * np.linspace(-1, 1, nv)[None, :]
    width = np.sin(np.pi * np.power(u, 1.3)) ** 0.8
    width *= 1 - 0.35 * np.exp(-((u - 1) / 0.08) ** 2) * np.exp(-(v / 0.25) ** 2)  # notch
    x = v * 0.26 * width
    y = u.copy()
    z = (0.20 * v**2 * width - 0.28 * u**2.2
         - 0.07 * np.exp(-(v / 0.16) ** 2) * np.sin(np.pi * u))          # groove
    pos = np.stack([x, y, z], -1)
    du = np.gradient(pos, axis=0); dv = np.gradient(pos, axis=1)
    n = np.cross(dv, du)
    n /= (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
    return pos.reshape(-1, 3), n.reshape(-1, 3), u.ravel(), v.ravel()

class Scene:
    """Precomputed local geometry; per-frame per-part transforms."""
    def __init__(self):
        rng = np.random.default_rng(11)
        P, N, A, AO, MAT, PART, DELAY = [], [], [], [], [], [], []
        pid = 0
        ppos, pnorm, pu, pv = petal_grid()

        def add(pos, norm, alb, ao, mat, delay):
            nonlocal pid
            n = len(pos)
            P.append(pos); N.append(norm); A.append(alb)
            AO.append(ao); MAT.append(np.full(n, mat))
            PART.append(np.full(n, pid)); DELAY.append(np.full(n, delay))
            pid += 1

        centres = np.array([[f[0], f[1], f[2]] for f in FLOWERS])
        self.flower_centre = centres
        for fi, (fx, fy, fz, fr, tx, ty, val) in enumerate(FLOWERS):
            R = rot_mat(tx, ty)
            layers = [(8, 1.00, 0.95, 0.0), (6, 0.68, 0.55, 0.4), (5, 0.42, 0.25, 0.9)]
            for li, (count, length, open_a, phase) in enumerate(layers):
                for k in range(count):
                    ang = phase + k * 2 * math.pi / count + 0.05 * math.sin(fi * 7 + k)
                    local = ppos * np.array([fr * 1.2, fr * length, fr])
                    ln = pnorm.copy()
                    ca, sa = math.cos(open_a), math.sin(open_a)
                    local = local @ np.array([[1,0,0],[0,ca,sa],[0,-sa,ca]])
                    ln = ln @ np.array([[1,0,0],[0,ca,sa],[0,-sa,ca]])
                    cg, sg = math.cos(ang), math.sin(ang)
                    Rz = np.array([[cg,sg,0],[-sg,cg,0],[0,0,1]])
                    local = local @ Rz; ln = ln @ Rz
                    pos = local @ R.T + np.array([fx, fy, fz])
                    norm = ln @ R.T
                    u = pu
                    alb = np.where((u < 0.72)[:, None],
                                   PINK_BASE + (PINK_MID - PINK_BASE) * (u / 0.72)[:, None],
                                   PINK_MID + (PINK_TIP - PINK_MID) * ((u - 0.72) / 0.28)[:, None])
                    vein = 1 - 0.30 * np.abs(np.sin(np.pi * (3.5 * pv + 0.5 * u))) ** 3 * np.sin(np.pi * u)
                    alb = alb * vein[:, None] * val
                    ao = (0.16 + 0.84 * u ** 0.9) * (1 - 0.68 * np.abs(pv) ** 2.0)
                    ao *= 1 - 0.35 * np.exp(-(pv / 0.16) ** 2) * np.sin(np.pi * u)  # groove shadow
                    add(pos, norm, alb, ao, 0, li * 0.35 + fi * 0.06)
            # centre: golden spiral dome + dark ring
            n = 420; i = np.arange(n)
            r = fr * 0.35 * np.sqrt(i / n); th = i * 2.39996
            local = np.stack([r * np.cos(th), r * np.sin(th) * 0.92,
                              fr * 0.20 * (1 - (r / (fr * 0.35)) ** 2)], 1)
            ln = np.stack([local[:, 0], local[:, 1], np.full(n, fr * 0.5)], 1)
            ln /= np.linalg.norm(ln, axis=1, keepdims=True)
            pos = local @ R.T + np.array([fx, fy, fz + 0.20])
            ring = np.clip((r / (fr * 0.35) - 0.74) / 0.24, 0, 1)
            alb = (CENTRE_COL[None, :] * (1 - ring)[:, None]
                   + np.array([0.16, 0.05, 0.01])[None, :] * ring[:, None]) * val * 1.05
            add(pos, ln @ R.T, alb, np.full(n, 0.95), 1, 0.8 + fi * 0.06)

        # leaves (muted)
        for sx, sy, ang in [(-0.70, 0.28, 2.2), (0.70, 0.28, -2.2),
                            (-0.52, 0.0, 2.7), (0.52, 0.0, -2.7)]:
            local = ppos * np.array([0.21, 0.33, 0.3])
            cg, sg = math.cos(ang), math.sin(ang)
            Rz = np.array([[cg,sg,0],[-sg,cg,0],[0,0,1]])
            pos = local @ Rz + np.array([sx, sy, -0.28])
            ao = (0.25 + 0.75 * pu ** 0.8) * (1 - 0.4 * np.abs(pv) ** 2)
            add(pos, pnorm @ Rz, LEAF_COL[None, :] * np.ones((len(pos), 1)), ao, 4, 0.2)

        # stems converging + bundle
        for (fx, fy, fz, *_r) in FLOWERS:
            s = np.linspace(0, 1, 150)
            for dx in (-0.015, 0.0, 0.015):
                pos = np.stack([fx * (1 - s) ** 1.4 + dx + rng.normal(0, 0.006, s.size),
                                fy * (1 - s) - 0.55 * s,
                                fz * (1 - s) - 0.1 * s], 1)
                add(pos, np.tile([0, 0, 1.0], (s.size, 1)),
                    STEM_COL[None, :] * np.ones((s.size, 1)), 0.55 + 0.45 * s, 3, 0.1)
        s = np.linspace(0, 1, 280)
        for off in np.linspace(-0.07, 0.07, 7):
            pos = np.stack([off * (1 - 0.4 * s), -0.55 - 0.55 * s,
                            np.full(s.size, -0.12)], 1)
            add(pos, np.tile([0, 0, 1.0], (s.size, 1)),
                STEM_COL[None, :] * np.ones((s.size, 1)), np.full(s.size, 0.8), 3, 0.1)

        # ---- ribbon-patch bow: parametric strips with folds ----
        def ribbon(centre_fn, width_dir, nu_=70, nv_=10, delay=0.3):
            u = np.linspace(0, 1, nu_)[:, None] * np.ones((1, nv_))
            v = np.ones((nu_, 1)) * np.linspace(-1, 1, nv_)[None, :]
            c = centre_fn(u.ravel())
            fold = 0.035 * np.sin(u.ravel() * 22 + v.ravel() * 2)
            pos = c + np.outer(v.ravel(), width_dir) * 0.105
            pos[:, 2] += fold + 0.03 * (1 - v.ravel() ** 2)
            norm = np.tile([0, 0, 1.0], (len(pos), 1))
            norm[:, 0] = -0.6 * np.cos(u.ravel() * 22)
            norm /= np.linalg.norm(norm, axis=1, keepdims=True)
            ao = 0.30 + 0.95 * (0.5 + 0.5 * np.sin(u.ravel() * 22)) * (1 - 0.25 * np.abs(v.ravel()))
            add(pos, norm, BOW_COL[None, :] * np.ones((len(pos), 1)), ao, 2, delay)

        for side in (-1, 1):
            # loop: closed teardrop strip
            def loop_c(u, side=side):
                th = u * 2 * np.pi
                return np.stack([side * 0.30 + np.cos(th) * 0.24 * (0.75 + 0.25 * np.cos(th)),
                                 -0.50 + np.sin(th) * 0.15,
                                 np.full_like(th, 0.20)], 1)
            ribbon(loop_c, np.array([0.25, 0.9, 0.2]))
            # tail: hanging strip with sway curve + V notch shading at end
            def tail_c(u, side=side):
                return np.stack([side * (0.10 + 0.24 * u) + 0.04 * np.sin(u * 7 + side),
                                 -0.58 - 0.52 * u,
                                 np.full_like(u, 0.16)], 1)
            ribbon(tail_c, np.array([0.95, 0.15, 0.1]))
        # knot
        th = np.linspace(0, 2 * np.pi, 500)
        rr = np.sqrt(rng.uniform(0, 1, 500))
        pos = np.stack([np.cos(th) * 0.09 * rr, -0.50 + np.sin(th) * 0.11 * rr,
                        np.full(500, 0.26)], 1)
        add(pos, np.tile([0, 0, 1.0], (500, 1)),
            BOW_COL[None, :] * np.ones((500, 1)), np.full(500, 1.0), 2, 0.3)

        self.P = np.concatenate(P); self.N = np.concatenate(N)
        self.A = np.concatenate(A); self.AO = np.concatenate(AO)
        self.MAT = np.concatenate(MAT); self.PART = np.concatenate(PART)
        self.DELAY = np.concatenate(DELAY)
        # nook AO: darken near neighbouring flower centres
        d = np.linalg.norm(self.P[:, None, :] - centres[None, :, :], axis=2)
        d.sort(axis=1)
        self.nook = np.clip(0.55 + 0.45 * (d[:, 1] / 0.55), 0.55, 1.0)
        # scatter offsets for assemble/dissolve (per part, seeded)
        nparts = pid
        self.scatter = rng.normal(0, 1, (nparts, 3))
        self.scatter[:, 2] *= 0.4
        self.scatter /= np.linalg.norm(self.scatter, axis=1, keepdims=True)
        self.scatter *= rng.uniform(0.7, 1.6, (nparts, 1))
        # falling petals: analytic, front/back
        self.fall_seed = rng.uniform(0, 1, (46, 4))
        self.scatter_pt = self.scatter[self.PART]
        gu, gv = np.meshgrid(np.linspace(-1, 1, 6), np.linspace(-1, 1, 4))
        self.fall_off = np.stack([gu.ravel() * 0.045, gv.ravel() * 0.07], 1)
        # static lighting (yaw sway is small; depth-dim stays per-frame)
        ndl = np.abs(self.N @ KEY)
        diff = np.power(ndl, 1.15)
        fill = np.maximum(self.N @ FILL, 0) * 0.22
        ndv = np.abs(self.N[:, 2])
        rim = (1 - ndv) ** 3 * 0.55
        half = KEY + np.array([0, 0, 1.0]); half /= np.linalg.norm(half)
        self.spec = np.power(np.maximum(self.N @ half, 0), 24) * 0.16
        self.light_static = (0.42 + 1.02 * diff + fill + rim * 0.6) * \
            (0.35 + 0.65 * self.AO * self.nook)
        col = self.A * self.light_static[:, None] + \
            self.spec[:, None] * np.array([1.0, 0.55, 0.70])
        out = _TONEMAP_LUT[np.clip((col * 340).astype(int), 0, 511)]
        mx = out.max(1, keepdims=True)
        self.C_static = np.clip(mx - (mx - out) * 1.45, 0, 1)

        # flower id per point (nearest centre, petal/centre mats only)
        d = np.linalg.norm(self.P[:, None, :] - centres[None, :, :], axis=2)
        fid = np.argmin(d, axis=1)
        self.flower_id = np.where((self.MAT <= 1) & (d[np.arange(len(self.P)), fid] < 0.62), fid, -1)
        self.P = self.P.astype(np.float32); self.C_static = self.C_static.astype(np.float32)
        # per-petal value stagger: deterministic hash of part id, subtle
        _h = ((np.arange(pid) * 2654435761) % 1000) / 1000.0
        _stag = (0.92 + 0.16 * _h).astype(np.float32)
        _pm = self.MAT == 0
        self.C_static[_pm] = np.clip(self.C_static[_pm] * _stag[self.PART[_pm]][:, None], 0, 1)
        # part identity hash in [0,1] per point (mixed-part cell detection)
        self.part_hash = (((self.PART * 37 + 11) % 251) / 250.0).astype(np.float32)
        self.seam_strength = 1.0
        self.prev_ph = None
        self.scatter_pt = self.scatter_pt.astype(np.float32)
        self.DELAY = self.DELAY.astype(np.float32)
        # per-head springs (f 0.3-0.5Hz, zeta 0.35-0.55), fixed-step 1/120
        self.spring_pos = np.zeros((7, 2)); self.spring_vel = np.zeros((7, 2))
        self.spring_prev = np.zeros((7, 2)); self.sim_t = 0.0
        self.spring_f = np.array([0.34,0.42,0.38,0.47,0.31,0.44,0.36])
        self.spring_z = np.array([0.42,0.50,0.38,0.55,0.35,0.48,0.40])
        self.head_phase = np.arange(7) * 1.37
        # hysteresis / EMA state
        self.prev_code = None; self.prev_lum = None; self.ema_lum = None
        self.hysteresis = True

    def _head_target(self, t):
        # incommensurate sines + travelling phase lag head-to-head + gusts
        # ALL frequencies are integer cycles per 15s loop -> seamless
        gust = (max(0.0, math.sin(t * 0.418879 + 1.7)) ** 8) * 0.05 + \
               (max(0.0, math.sin(t * 0.418879 * 2 + 0.4)) ** 6) * 0.035
        x = 0.028 * np.sin(5 * 0.418879 * t + self.head_phase) + 0.017 * np.sin(9 * 0.418879 * t + self.head_phase * 2.3) + gust
        y = 0.016 * np.sin(4 * 0.418879 * t + self.head_phase * 1.7) + 0.010 * np.sin(7 * 0.418879 * t + self.head_phase)
        return np.stack([x, y], 1)

    def step_springs(self, dt):
        # one fixed step; gui accumulator calls at 1/120
        self.spring_prev = self.spring_pos.copy()
        self.sim_t += dt
        w = 2 * math.pi * self.spring_f
        acc = w[:, None] ** 2 * (self._head_target(self.sim_t) - self.spring_pos) \
            - 2 * self.spring_z[:, None] * w[:, None] * self.spring_vel
        self.spring_vel += acc * dt
        self.spring_pos += self.spring_vel * dt

    def head_offsets(self, alpha=1.0):
        return self.spring_prev + (self.spring_pos - self.spring_prev) * alpha

    def frame_points(self, t, offsets=None):
        """Timeline: 0-2 assemble, 2-5 bloom open, 5-13 orbit/zoom hero,
        13-15 dissolve to scattered (= frame 0 state, seamless)."""
        p = t % 15.0
        assemble = smoothstep(0.0, 2.0, p - self.DELAY * 0.6)
        dissolve = smoothstep(13.0, 15.0, p + self.DELAY * 0.4)
        s = ((1 - assemble) + dissolve).astype(np.float32)
        pos = self.P + self.scatter_pt * (s ** 1.5)[:, None]
        # bloom opening: scale petals out from flower centre, staggered
        open_f = (0.55 + 0.45 * smoothstep(2.0, 5.0, p - self.DELAY) * (1.0 - np.clip(s, 0, 1))).astype(np.float32)  # closes again in dissolve: end state == start state
        # (approx: radial scale around origin-ish dome centre for petal mat)
        dome = np.array([0, 0.62, 0])
        petal = self.MAT == 0
        pos[petal] = dome + (pos[petal] - dome) * open_f[petal][:, None]
        # per-head spring offsets + travelling wave stem->tip (phase lag by height)
        if offsets is not None:
            m = self.flower_id >= 0
            env = (1.0 - np.clip(s[m], 0, 1))  # offsets fade out in scatter -> loop seam invisible
            pos[m, 0] += offsets[self.flower_id[m], 0] * env
            pos[m, 1] += offsets[self.flower_id[m], 1] * env
        hgt = np.clip((pos[:, 1] + 1.1) / 2.5, 0, 1)
        pos[:, 0] += (0.012 * np.sin(5 * 0.418879 * t - hgt * 4.2) * hgt ** 2 * (1.0 - np.clip(s, 0, 1))).astype(np.float32)
        # orbit sway + zoom hero
        yaw = 0.30 * math.sin(p * 2 * math.pi / 15.0) + 0.06 * math.sin(2 * 0.418879 * t)
        zoom = 1.0 + 0.16 * smoothstep(6.0, 9.0, p) * (1 - smoothstep(11.0, 13.0, p))
        bob = 0.02 * math.sin(2 * 0.418879 * t)
        ca, sa = math.cos(yaw), math.sin(yaw)
        x = (pos[:, 0] * ca + pos[:, 2] * sa) * zoom
        z = -pos[:, 0] * sa + pos[:, 2] * ca
        y = (pos[:, 1] + bob) * zoom
        P = np.stack([x, y, z], 1)
        # falling petals (front z=0.55 / back z=-0.45), vectorised
        sx, ph, front, sp = self.fall_seed.T
        life = ((p / 15.0) + ph) % 1.0   # exactly one fall per loop
        cx = (sx - 0.5) * 2.0 + 0.25 * np.sin(3 * 0.418879 * t + np.arange(46))
        cy = 1.35 - life * 2.5
        cz = np.where(front > 0.5, 0.55, -0.45)
        fade = np.sqrt(np.sin(np.pi * life))
        off = self.fall_off[None, :, :] * np.array([1.0, 1.0])
        off = off * np.stack([np.ones(46), np.cos(5 * 0.418879 * t + np.arange(46))], 1)[:, None, :]
        fp = np.concatenate([np.stack([cx, cy], 1)[:, None, :] + off,
                             np.repeat(cz[:, None, None], 24, 1)], 2).reshape(-1, 3)
        fmat = np.full(len(fp), 5)
        P = np.concatenate([P, fp])
        MAT = np.concatenate([self.MAT, fmat])
        PART = np.concatenate([self.part_hash,
                               np.repeat(((np.arange(46) * 37 + 11) % 251) / 250.0, 24).astype(np.float32)])
        fall_c = np.tile(np.array([0.95, 0.30, 0.52]), (len(fp), 1)) * \
            np.repeat(fade, 24)[:, None]
        return P, MAT, fall_c, PART

    def shade(self, P, fall_c):
        depth_dim = 0.62 + 0.38 * np.clip((P[:, 2] + 0.7) / 1.4, 0, 1)
        C = np.empty((len(P), 3))
        n0 = len(self.P)
        C[:n0] = self.C_static * depth_dim[:n0, None]
        C[n0:] = fall_c
        return C

    def render_grid(self, t, cols, rows, cell_aspect=0.55, offsets=None):
        """Soft-z bincount G-buffer (2x SS) -> glyph codes + colours.
        Returns (codes uint8, col float32, lum float32). Hysteresis+EMA
        applied to glyph choice; bypass during assemble/dissolve."""
        P, MAT, fall_c, PH = self.frame_points(t, offsets)
        C = self.shade(P, fall_c)
        SS = getattr(self, 'ss', 1)
        sc, sr = cols * SS, rows * SS
        x_range = max(2.6 * (cols * cell_aspect) / (rows * 1.06), 2.15)
        gx = ((P[:, 0] / x_range + 0.5) * (sc - 1)).round().astype(np.int32)
        gy = ((1.38 - P[:, 1]) / 2.55 * (sr - 1)).round().astype(np.int32)
        ok = (gx >= 0) & (gx < sc) & (gy >= 0) & (gy < sr)
        gx, gy, z, C, MAT, PH = gx[ok], gy[ok], P[ok, 2], C[ok], MAT[ok], PH[ok]
        key = gy * sc + gx
        # soft z-buffer: weight grows with depth, front points dominate
        w = np.exp((z - 0.2) * 9.0).astype(np.float32)
        ncell = sr * sc
        wsum = np.bincount(key, weights=w, minlength=ncell).astype(np.float32)
        col = np.empty((ncell, 3), np.float32)
        for c in range(3):
            col[:, c] = np.bincount(key, weights=w * C[:, c], minlength=ncell)
        dep = np.bincount(key, weights=w * z, minlength=ncell).astype(np.float32)
        mat_acc = np.bincount(key, weights=w * MAT, minlength=ncell).astype(np.float32)
        ph_acc = np.bincount(key, weights=w * PH, minlength=ncell).astype(np.float32)
        filled = wsum > 0.02
        inv = np.where(filled, 1.0 / np.maximum(wsum, 1e-6), 0).astype(np.float32)
        col = (col * inv[:, None]).reshape(sr, sc, 3)
        dep = np.where(filled, dep * inv, -9.0).reshape(sr, sc)
        mat = np.rint(mat_acc * inv).astype(np.int32).reshape(sr, sc)
        ph_mean = (ph_acc * inv).reshape(sr, sc)
        cover_ss = filled.reshape(sr, sc).astype(np.float32)
        # downsample 2x2
        if SS == 1:
            cover = cover_ss
        else:
            col = col.reshape(rows, SS, cols, SS, 3).sum((1, 3), dtype=np.float32) * 0.25
            d4 = dep.reshape(rows, SS, cols, SS)
            dep = np.maximum(np.maximum(d4[:,0,:,0], d4[:,0,:,1]), np.maximum(d4[:,1,:,0], d4[:,1,:,1]))
            mat = mat.reshape(rows, SS, cols, SS)[:, 0, :, 0]
            ph_mean = ph_mean.reshape(rows, SS, cols, SS)[:, 0, :, 0]
            cover = cover_ss.reshape(rows, SS, cols, SS).sum((1, 3), dtype=np.float32) * 0.25
        # hole-fill dilation via nonzero indexing (no full-array rolls of col)
        for dy, dx in ((0,1),(0,-1),(1,0),(-1,0)):
            sh_dep = np.roll(dep, (dy, dx), (0, 1))
            m = (dep <= -9) & (sh_dep > -9)
            if m.any():
                yy, xx = np.nonzero(m)
                sy = np.clip(yy - dy, 0, rows - 1); sx = np.clip(xx - dx, 0, cols - 1)
                dep[yy, xx] = sh_dep[yy, xx] - 0.01
                col[yy, xx] = col[sy, sx] * 0.92
                mat[yy, xx] = mat[sy, sx]
                cover[yy, xx] = 0.5
        # --- petal separation seam (lilium-style) ---
        # mixed-part cells (high part-hash variance) + depth crevice
        # (a closer neighbour means this cell is the far side of an overlap)
        # part-boundary: neighbour part-hash jump (same part -> ~0)
        mixed = np.zeros_like(dep)
        mixed[:, :-1] = np.maximum(mixed[:, :-1], np.abs(ph_mean[:, 1:] - ph_mean[:, :-1]))
        mixed[:, 1:] = np.maximum(mixed[:, 1:], np.abs(ph_mean[:, :-1] - ph_mean[:, 1:]))
        mixed[:-1, :] = np.maximum(mixed[:-1, :], np.abs(ph_mean[1:, :] - ph_mean[:-1, :]))
        mixed[1:, :] = np.maximum(mixed[1:, :], np.abs(ph_mean[:-1, :] - ph_mean[1:, :]))
        mixed *= 2.2; np.clip(mixed, 0, 1, out=mixed)
        crevice = np.zeros_like(dep)
        crevice[:, :-1] += np.clip(dep[:, 1:] - dep[:, :-1] - 0.05, 0, 0.45) * (dep[:, 1:] > -9)
        crevice[:, 1:] += np.clip(dep[:, :-1] - dep[:, 1:] - 0.05, 0, 0.45) * (dep[:, :-1] > -9)
        crevice[:-1, :] += np.clip(dep[1:, :] - dep[:-1, :] - 0.05, 0, 0.45) * (dep[1:, :] > -9)
        crevice[1:, :] += np.clip(dep[:-1, :] - dep[1:, :] - 0.05, 0, 0.45) * (dep[:-1, :] > -9)
        crevice *= 1.5; np.clip(crevice, 0, 1, out=crevice)
        petal_mask = ((mat == 0) | (mat == 4)) & (dep > -9)
        seam = np.clip(crevice * 0.60 + mixed * 0.38, 0, 1) * petal_mask * self.seam_strength
        seam[0, :] = seam[-1, :] = 0; seam[:, 0] = seam[:, -1] = 0
        self._seam = seam
        col = col * (1.0 - 0.40 * seam)[:, :, None]
        col = np.clip(col * 1.45, 0, 1)
        lum = col.max(2) * (0.65 + 0.35 * cover)
        # EMA tone smoothing
        if self.ema_lum is None or self.ema_lum.shape != lum.shape:
            self.ema_lum = lum.copy()
        else:
            self.ema_lum += (lum - self.ema_lum) * 0.45
        lum_s = self.ema_lum
        idx = np.clip((lum_s ** 0.55 * (len(RAMP) - 1)).astype(np.int32), 9, len(RAMP) - 1)
        idx = np.where((cover < 0.6) & (seam > 0.2), np.maximum(idx - 5, 9), idx)
        codes = np.where(dep > -9, idx, 0).astype(np.uint8)
        # semantic words in highlights, stable per cell (vectorised)
        yy, xx = np.nonzero((lum_s > 0.93) & (dep > -9) & ((np.arange(cols)[None,:] + np.arange(rows)[:,None]) % 3 == 0))
        if len(yy):
            for m_id, wc in WORD_CODES.items():
                sel = mat[yy, xx] == m_id
                if sel.any():
                    codes[yy[sel], xx[sel]] = np.array(wc, np.uint8)[(xx[sel] + yy[sel] * 3) % len(wc)]
        # directional edge glyphs + Schmitt trigger (on 0.30, off 0.15)
        dzx = np.zeros_like(dep); dzy = np.zeros_like(dep)
        dzx[:, 1:] = dep[:, 1:] - dep[:, :-1]
        dzy[1:, :] = dep[1:, :] - dep[:-1, :]
        dz = np.maximum(np.abs(dzx), np.abs(dzy))
        if not hasattr(self, 'edge_state') or self.edge_state.shape != dep.shape:
            self.edge_state = np.zeros(dep.shape, bool)
        self.edge_state = np.where(dz > 0.30, True, np.where(dz < 0.15, False, self.edge_state))
        edge = self.edge_state & (dep > -9) & (lum_s <= 0.93)
        codes[edge & (np.abs(dzx) >= np.abs(dzy))] = GLYPH_CODE['|']
        codes[edge & (np.abs(dzx) < np.abs(dzy))] = GLYPH_CODE['-']
        col = np.where((edge & (seam <= 0.45))[:, :, None], np.clip(col * 1.25 + 0.05, 0, 1), col)
        # directional seam glyphs along petal boundaries (dark, not bright)
        se = (seam > 0.45) & (dep > -9) & (lum_s <= 0.93)
        ax, ay = np.abs(dzx), np.abs(dzy)
        codes[se & (ax > ay * 2)] = GLYPH_CODE['|']
        codes[se & (ay > ax * 2)] = GLYPH_CODE['-']
        diag = se & (ax <= ay * 2) & (ay <= ax * 2)
        codes[diag & (dzx * dzy > 0)] = GLYPH_CODE['\\']
        codes[diag & (dzx * dzy <= 0)] = GLYPH_CODE['/']
        # glyph hysteresis: keep previous glyph unless lum moved > margin
        p = t % 15.0
        bypass = p < 2.2 or p > 12.8
        if self.hysteresis and not bypass and self.prev_code is not None \
                and self.prev_code.shape == codes.shape:
            small = np.abs(lum_s - self.prev_lum) < 0.06
            if self.prev_ph is not None and self.prev_ph.shape == ph_mean.shape:
                small &= np.abs(ph_mean - self.prev_ph) < 0.05
            codes = np.where(small, self.prev_code, codes)
        self.prev_code = codes.copy(); self.prev_lum = lum_s.copy()
        self.prev_ph = ph_mean.copy()
        return codes, col.astype(np.float32), lum_s
