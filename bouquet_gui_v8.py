#!/usr/bin/env python3
"""Bouquet GUI v8 landscape - P0: dirty-cell diffing on persistent art surface,
quarter-res threshold bloom, fixed-step 1/120 springs + interpolation,
HUD fps/frame-ms/p95. - 16:9 landscape window (1280x720), art left + code pane right, glyph cell = measured font
advance x line height, threshold bloom, cached code-pane lines with
smooth sub-pixel scroll, HUD fps. q/Esc quit, F fullscreen.
"""
import os, re, sys, time
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import numpy as np
import pygame
from bouquet_v8 import Scene, GLYPHS

W, H = 1280, 720          # windowed size; F = native-res fullscreen
ART_W = 820               # art pane width at windowed size (64% of W)
CODE_W = W - ART_W
MAX_CELLS = 27000         # adaptive cell size above this (frame budget)
KEYWORDS = {'def','return','for','in','if','else','elif','import','from',
            'class','while','try','except','with','as','None','True',
            'False','not','and','or','lambda'}

def load_font(size):
    for name in ('Consolas', 'Cascadia Mono', 'DejaVu Sans Mono', 'Courier New'):
        path = pygame.font.match_font(name, bold=True)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)

class Renderer:
    def __init__(self, screen):
        self.screen = screen
        self.scene = Scene()
        self.cache = {}
        self.line_cache = {}
        self.prev_packed = None
        self.layout(W, H)
        self.frame_ms = []
        self.stage_ms = {}
        src = []
        here = os.path.dirname(os.path.abspath(__file__))
        for f in ('bouquet_v8.py', 'bouquet_gui_v8.py'):
            p = os.path.join(here, f)
            if os.path.exists(p):
                src += open(p, encoding='utf-8').read().splitlines()
        self.src = src

    def layout(self, w, h):
        """(Re)compute panes + grid for a window/display size.

        Fullscreen lesson (reviewed projects: larpmde spider desktop-size
        overlay with fixed 6x9 cells, lilium canvas=rect*dpr with fixed
        density-preset cells, terminal apps where resize = more room not
        bigger cells): keep the glyph cell ~the same pixel size and let
        the grid GROW with resolution -> more cells = more detail, not
        bigger glyphs.  Only when the cell count would blow the frame
        budget (MAX_CELLS) does the font step up one size at a time.
        """
        self.w, self.h = w, h
        self.art_w = int(round(w * ART_W / W))
        self.code_w = w - self.art_w
        self.ui_scale = h / H
        for size in range(7, 17):
            font = load_font(size)
            cw = max(3, font.size('M')[0])       # exact advance
            ch = max(7, font.get_linesize())
            cols, rows = self.art_w // cw, h // ch
            if cols * rows <= MAX_CELLS or size == 16:
                break
        self.font, self.cw, self.ch = font, cw, ch
        self.cols, self.rows = cols, rows
        self.code_font = load_font(max(13, round(13 * self.ui_scale)))
        self.code_line_h = max(16, round(16 * self.ui_scale))
        self.art = pygame.Surface((self.art_w, h))
        self.black_tile = pygame.Surface((cw, ch))
        self.prev_packed = None
        self.cache.clear()
        self.line_cache.clear()

    def glyph(self, ch, rgb):
        key = (ch, rgb)
        s = self.cache.get(key)
        if s is None:
            if len(self.cache) > 60000:
                self.cache.clear()
            s = self.font.render(ch, True, rgb)
            self.cache[key] = s
        return s

    def draw_art(self, t, offsets=None):
        t0 = time.perf_counter()
        codes, C, lum = self.scene.render_grid(t, self.cols, self.rows,
                                               cell_aspect=self.cw / self.ch,
                                               offsets=offsets)
        t1 = time.perf_counter()
        q = (np.clip(C, 0, 1) * 15).astype(np.int32)
        packed = codes.astype(np.int32) | (q[:, :, 0] << 8) | (q[:, :, 1] << 12) | (q[:, :, 2] << 16)
        if self.prev_packed is None or self.prev_packed.shape != packed.shape:
            self.art.fill((0, 0, 0)); dirty = np.ones(packed.shape, bool)
        else:
            dirty = packed != self.prev_packed
        ys, xs = np.nonzero(dirty)
        cache, font, cw, ch = self.cache, self.font, self.cw, self.ch
        blits = []
        for y, x in zip(ys.tolist(), xs.tolist()):
            code = int(codes[y, x])
            if code == 0:
                blits.append((self.black_tile, (x * cw, y * ch))); continue
            key = int(packed[y, x])
            gsurf = cache.get(key)
            if gsurf is None:
                if len(cache) > 60000:
                    cache.clear()
                gsurf = font.render(GLYPHS[code], True, tuple((q[y, x] * 17).tolist()))
                # paint on black tile so dirty redraw fully replaces cell
                tile = pygame.Surface((cw, ch)); tile.blit(gsurf, (0, 0)); gsurf = tile
                cache[key] = gsurf
            blits.append((gsurf, (x * cw, y * ch)))
        self.art.blits(blits, doreturn=0)
        self.screen.blit(self.art, (0, 0))
        self.prev_packed = packed
        t2 = time.perf_counter()
        self.stage_ms['grid'] = (t1 - t0) * 1000
        self.stage_ms['present'] = (t2 - t1) * 1000
        self.stage_ms['dirty'] = int(dirty.sum())

    def draw_bloom(self):
        # threshold bloom at 1/4 scale: only bright areas glow
        small = pygame.transform.smoothscale(self.art, (self.art_w // 12, self.h // 12))
        arr = pygame.surfarray.array3d(small).astype(np.int16)
        arr = (np.clip(arr - 175, 0, 255) * 0.55).astype(np.uint8)
        pygame.surfarray.blit_array(small, arr)
        glow = pygame.transform.smoothscale(small, (self.art_w, self.h))
        self.screen.blit(glow, (0, 0), special_flags=pygame.BLEND_ADD)

    def code_line(self, i):
        s = self.line_cache.get(i)
        if s is not None:
            return s
        line = self.src[i][:int(58 * self.code_w / CODE_W)]
        surf = pygame.Surface((self.code_w, self.code_line_h), pygame.SRCALPHA)
        surf.blit(self.code_font.render(f'{i+1:4}', True, (85, 85, 100)), (6, 0))
        x = round(48 * self.ui_scale)
        for tok in re.split(r'(\s+|[()\[\]{},.:=+\-*/<>]+)', line):
            if not tok:
                continue
            if tok in KEYWORDS:
                col = (220, 110, 150)
            elif re.fullmatch(r'[0-9.]+', tok):
                col = (110, 160, 210)
            elif tok.startswith(("'", '"')):
                col = (90, 200, 180)
            else:
                col = (168, 168, 178)
            ts = self.code_font.render(tok, True, col)
            surf.blit(ts, (x, 0)); x += ts.get_width()
            if x > self.code_w - 8:
                break
        if len(self.line_cache) > 4000:
            self.line_cache.clear()
        self.line_cache[i] = surf
        return surf

    def draw_code(self, t, fps):
        pygame.draw.line(self.screen, (60, 60, 75), (self.art_w + 2, 0), (self.art_w + 2, self.h))
        p95 = sorted(self.frame_ms)[int(len(self.frame_ms) * 0.95)] if self.frame_ms else 0
        hud = f'@clipperstudio8  bouquet v8  {self.cols}x{self.rows}'
        hud2 = f'{fps:.0f} fps  {self.stage_ms.get("total",0):.1f}ms p95 {p95:.1f}  q quit F full M mute'
        self.screen.blit(self.code_font.render(hud, True, (220, 110, 150)), (self.art_w + round(12 * self.ui_scale), round(10 * self.ui_scale)))
        self.screen.blit(self.code_font.render(hud2, True, (220, 110, 150)), (self.art_w + round(12 * self.ui_scale), round(30 * self.ui_scale)))
        pane_y = round(58 * self.ui_scale)
        line_h = self.code_line_h
        visible = (self.h - pane_y) // line_h
        scroll = (t * 1.25) % max(1, len(self.src) - visible)
        top = int(scroll); frac = scroll - top
        clip = self.screen.get_clip()
        self.screen.set_clip(pygame.Rect(self.art_w, pane_y, self.code_w, self.h - pane_y))
        for i in range(visible + 1):
            if top + i < len(self.src):
                self.screen.blit(self.code_line(top + i),
                                 (self.art_w + 4, pane_y + i * line_h - int(frac * line_h)))
        self.screen.set_clip(clip)

    def frame(self, t, fps=60.0, offsets=None):
        t0 = time.perf_counter()
        self.screen.fill((0, 0, 0))
        self.draw_art(t, offsets)
        tb = time.perf_counter()
        if self.stage_ms.get('total', 0) < 22:   # adaptive: skip bloom after a slow frame
            self.draw_bloom()
        self.stage_ms['bloom'] = (time.perf_counter() - tb) * 1000
        tc = time.perf_counter(); self.draw_code(t, fps)
        self.stage_ms['code'] = (time.perf_counter() - tc) * 1000
        ms = (time.perf_counter() - t0) * 1000
        self.frame_ms.append(ms)
        if len(self.frame_ms) > 240:
            self.frame_ms.pop(0)
        self.stage_ms['total'] = ms

def make_sound():
    """15s generated ambient loop: soft pad chords + pluck arpeggio +
    assemble/dissolve whoosh, synced to the 15s animation loop."""
    import io, wave
    sr, dur = 44100, 15.0
    t = np.arange(int(sr * dur)) / sr
    audio = np.zeros_like(t)
    chords = [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63),
              (196.0, 246.94, 293.66), (164.81, 196.0, 246.94)]  # Am F G Em
    seg = dur / 4
    for i, chord in enumerate(chords):
        m = (t >= i * seg) & (t < (i + 1) * seg)
        env = np.sin(np.pi * (t[m] - i * seg) / seg) ** 1.5
        for f in chord:
            audio[m] += env * (0.16 * np.sin(2 * np.pi * f * t[m])
                                + 0.05 * np.sin(4 * np.pi * f * t[m]))
        # gentle plucks
        for j, f in enumerate(chord * 2):
            start = i * seg + j * seg / 6
            pm = (t >= start) & (t < start + 1.2)
            audio[pm] += 0.10 * np.exp(-3 * (t[pm] - start)) * np.sin(4 * np.pi * f * t[pm])
    # whoosh at assemble (0-2s) and dissolve (13-15s)
    rng = np.random.default_rng(4)
    noise = np.convolve(rng.normal(0, 1, t.size), np.ones(400) / 400, 'same')
    whoosh_env = np.exp(-((t - 1.0) / 0.7) ** 2) + np.exp(-((t - 14.0) / 0.7) ** 2)
    audio += 0.25 * noise * whoosh_env
    audio *= 0.8 / max(1e-6, np.abs(audio).max())
    stereo = np.repeat(audio[:, None], 2, axis=1)
    pcm = (stereo * 32767).astype('<i2')
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, 'bouquet_sound.wav')
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path

def main():
    shot = '--shot' in sys.argv
    bench = '--bench' in sys.argv
    if shot or bench:
        os.environ['SDL_VIDEODRIVER'] = 'dummy'
        os.environ['SDL_AUDIODRIVER'] = 'dummy'
    if sys.platform == 'win32':
        # physical pixels, not DPI-scaled ones (larpmde spider lesson),
        # so fullscreen really is the panel's native resolution
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
    pygame.init()
    win_w, win_h = W, H
    if '--size' in sys.argv:      # headless verification at other resolutions
        win_w, win_h = (int(v) for v in sys.argv[sys.argv.index('--size') + 1].split('x'))
    try:
        screen = pygame.display.set_mode((win_w, win_h), vsync=1)
    except Exception:
        screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption('Bouquet v8 landscape - code art')
    r = Renderer(screen)
    if (win_w, win_h) != (W, H):
        r.layout(win_w, win_h)
    print(f'grid {r.cols}x{r.rows} cell {r.cw}x{r.ch}')
    def simulate_to(t):
        # deterministic spring warm-up for shots/bench (fixed 1/120 steps)
        while r.scene.sim_t < t - 1e-9:
            r.scene.step_springs(1 / 120)
    if shot:
        i = sys.argv.index('--shot')
        t = float(sys.argv[i + 1]); simulate_to(t)
        # settle EMA/hysteresis with a few frames at same t
        for k in range(6):
            r.frame(t, offsets=r.scene.head_offsets(1.0))
        pygame.image.save(screen, sys.argv[i + 2])
        print('saved', sys.argv[i + 2]); return
    if bench:
        simulate_to(5.0)
        stages = []
        for i in range(120):
            r.scene.step_springs(1 / 120); r.scene.step_springs(1 / 120)
            r.frame(5.0 + i / 60, offsets=r.scene.head_offsets(0.5))
            stages.append(dict(r.stage_ms))
        for k in ('grid', 'present', 'bloom', 'code', 'total', 'dirty'):
            vals = sorted(st[k] for st in stages)
            print(f'{k}: mean {sum(vals)/len(vals):.2f}  p95 {vals[int(len(vals)*0.95)]:.2f}')
        ms = sum(st['total'] for st in stages) / len(stages)
        print(f'bench {ms:.1f} ms/frame ({1000/ms:.0f} fps)'); return
    sound = None
    try:
        pygame.mixer.init(frequency=44100, size=-16, channels=2)
        wav = make_sound()
        snd = pygame.mixer.Sound(wav)
        snd.set_volume(1.0)
        chan = snd.play(loops=-1)
        sound = snd
        print('sound: playing', wav, 'channel busy =', bool(chan and chan.get_busy()))
    except Exception as e:
        print('sound FAILED:', repr(e))
        sound = None
    clock = pygame.time.Clock()
    start = time.time(); full = False
    acc = 0.0; last = time.time()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return
            if e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_q, pygame.K_ESCAPE):
                    return
                if e.key == pygame.K_m and sound:
                    sound.set_volume(0.0 if sound.get_volume() > 0 else 1.0)
                if e.key == pygame.K_f:
                    full = not full
                    # native display resolution + grid recomputed at the
                    # same cell size (more detail), NOT a scaled-up
                    # 1280x720 surface (bigger glyphs)
                    target = (pygame.display.get_desktop_sizes()[0]
                              if full else (W, H))
                    try:
                        screen = pygame.display.set_mode(
                            target, (pygame.FULLSCREEN if full else 0), vsync=1)
                    except Exception:
                        screen = pygame.display.set_mode(
                            target, pygame.FULLSCREEN if full else 0)
                    r.screen = screen
                    r.layout(*screen.get_size())
                    print(f'{"fullscreen" if full else "windowed"} '
                          f'{screen.get_width()}x{screen.get_height()} '
                          f'grid {r.cols}x{r.rows} cell {r.cw}x{r.ch}')
        now = time.time()
        acc += min(now - last, 0.1); last = now   # dt clamp
        while acc >= 1 / 120:
            r.scene.step_springs(1 / 120); acc -= 1 / 120
        alpha = acc / (1 / 120)
        r.frame(now - start, clock.get_fps(), offsets=r.scene.head_offsets(alpha))
        pygame.display.flip()
        clock.tick(60)

if __name__ == '__main__':
    main()
