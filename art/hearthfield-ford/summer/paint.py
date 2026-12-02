"""Paints the summer textures of Hearthfield Ford (style sheet: soft gradients, a few strokes, no grime).

    python3 paint.py [out_dir] [name ...]

Every ground texture tiles: its noise comes from filtered white noise on a torus (FFT), and every stroke that
crosses an edge is drawn again on the far side. Colours are the style sheet's (sRGB).
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures")


def hexc(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def fbm(n, beta=2.2, seed=0, lo=2.0, hi=None):
    """Tiling noise, n x n, zero mean, unit spread; beta sets how smooth (higher = broader shapes)."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n) * n
    r = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    amp = np.where(r >= lo, 1.0 / np.maximum(r, 1e-6) ** (beta / 2.0 + 0.5), 0.0)
    if hi:
        amp *= np.exp(-(r / hi) ** 2)
    spec = amp * np.exp(2j * np.pi * rng.random((n, n)))
    out = np.real(np.fft.ifft2(spec))
    return (out - out.mean()) / (out.std() + 1e-9)


def ramp(t, stops):
    """Colour ramp: t in 0..1 through [(pos, '#hex'), ...]."""
    t = np.clip(t, 0, 1)
    out = np.zeros(t.shape + (3,), np.float32)
    pos = [p for p, _ in stops]
    cols = [hexc(c) for _, c in stops]
    for k in range(3):
        out[..., k] = np.interp(t, pos, [c[k] for c in cols])
    return out


def smooth01(x):
    return 1.0 / (1.0 + np.exp(-x))


def wrapped(draw_fn, n, x, y, margin):
    """Calls draw_fn(x, y) and again shifted by the tile size wherever the shape crosses an edge."""
    for dx in (-n, 0, n):
        for dy in (-n, 0, n):
            if -margin <= x + dx <= n + margin and -margin <= y + dy <= n + margin:
                draw_fn(x + dx, y + dy)


def save(name, arr, alpha=None):
    os.makedirs(OUT, exist_ok=True)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    if alpha is not None:
        img.putalpha(Image.fromarray(np.clip(alpha, 0, 255).astype(np.uint8), "L"))
    img.save(os.path.join(OUT, name))
    print("wrote", name, img.size)


# ---------------------------------------------------------------- grass
def grass(n=2048, seed=1):
    """Meadow seen from a walker's height: mid green, broad soft patches lighter and darker, and short painted
    dabs of blades in three greens. 4 m across on the ground."""
    broad = fbm(n, 3.0, seed, lo=1.0, hi=8)
    mid = fbm(n, 2.4, seed + 1, lo=3.0, hi=40)
    t = 0.5 + 0.18 * broad + 0.10 * mid
    base = ramp(t, [(0.0, "#4E7A2A"), (0.35, "#5F8C34"), (0.6, "#73A03E"), (1.0, "#93B852")])
    img = Image.fromarray(base.astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(seed + 7)
    shades = [hexc(c) for c in ("#456F26", "#5A8A30", "#6E9A3C", "#86AE48", "#A8C25A", "#B9CC6A")]
    for i in range(26000):
        x, y = rng.random() * n, rng.random() * n
        # light dabs where the broad noise is light, dark where it is dark
        b = broad[int(y) % n, int(x) % n]
        k = int(np.clip(2.5 + 1.4 * b + rng.normal(0, 1.1), 0, len(shades) - 1))
        col = tuple(int(c) for c in shades[k])
        length = rng.uniform(10, 26)
        ang = math.radians(rng.uniform(-35, 35))
        w = int(rng.uniform(2, 4))
        dx, dy = math.sin(ang) * length, -math.cos(ang) * length

        def blade(px, py, col=col, dx=dx, dy=dy, w=w):
            d.line([(px, py), (px + dx * 0.5 + dy * 0.08, py + dy * 0.5), (px + dx, py + dy)], fill=col, width=w)
        wrapped(blade, n, x, y, 30)
    img = img.filter(ImageFilter.GaussianBlur(0.7))
    arr = np.asarray(img).astype(np.float32)
    arr *= (1.0 + 0.05 * fbm(n, 1.6, seed + 3, lo=20))[..., None]
    save("grass_albedo.png", arr)


# ---------------------------------------------------------------- path
def path(n=2048, seed=2):
    """Packed ochre earth with small round pebbles and a few darker worn hollows. 3 m across."""
    broad = fbm(n, 3.0, seed, lo=1.0, hi=10)
    mid = fbm(n, 2.2, seed + 1, lo=4.0, hi=80)
    t = 0.55 + 0.15 * broad + 0.08 * mid
    base = ramp(t, [(0.0, "#A9824F"), (0.4, "#C29A62"), (0.7, "#D2B07A"), (1.0, "#E0C38E")])
    img = Image.fromarray(base.astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(seed + 9)
    # soft darker hollows
    for i in range(90):
        x, y = rng.random() * n, rng.random() * n
        rx, ry = rng.uniform(30, 90), rng.uniform(12, 40)
        col = tuple(int(c) for c in hexc("#B08857"))
        wrapped(lambda px, py, rx=rx, ry=ry, col=col: d.ellipse([px - rx, py - ry, px + rx, py + ry], fill=col), n, x, y, 100)
    img = img.filter(ImageFilter.GaussianBlur(14))
    d = ImageDraw.Draw(img)
    # pebbles: a shadow below, a light top
    for i in range(1500):
        x, y = rng.random() * n, rng.random() * n
        r = rng.uniform(3, 11) if rng.random() < 0.92 else rng.uniform(12, 22)
        sq = rng.uniform(0.55, 0.9)
        light = tuple(int(c) for c in (hexc("#E8DCC0") * rng.uniform(0.85, 1.0)))
        dark = tuple(int(c) for c in hexc("#8F7048"))

        def peb(px, py, r=r, sq=sq, light=light, dark=dark):
            d.ellipse([px - r, py - r * sq + r * 0.25, px + r, py + r * sq + r * 0.25], fill=dark)
            d.ellipse([px - r, py - r * sq, px + r, py + r * sq], fill=light)
        wrapped(peb, n, x, y, 30)
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    save("path_albedo.png", np.asarray(img).astype(np.float32))


# ---------------------------------------------------------------- foliage
def leaf(d, x, y, size, ang, col, hi):
    """One painted leaf: a pointed oval, its upper half lighter."""
    ca, sa = math.cos(ang), math.sin(ang)
    pts = []
    for k in range(14):
        t = k / 13.0 * math.pi * 2
        px, py = math.cos(t) * size, math.sin(t) * size * 0.45 * (1.0 - 0.35 * math.cos(t))
        pts.append((x + px * ca - py * sa, y + px * sa + py * ca))
    d.polygon(pts, fill=col)
    pts2 = [(x + (px - x) * 0.6 + (-sa) * -size * 0.12, y + (py - y) * 0.6 + ca * -size * 0.12) for px, py in pts[:8]]
    d.polygon(pts2, fill=hi)


def foliage(n=2048, seed=3):
    """The skin of a crown's leaf masses: overlapping leaves, darker in the gaps, lighter at their tips."""
    broad = fbm(n, 2.6, seed, lo=1.0, hi=12)
    base = ramp(0.5 + 0.2 * broad, [(0, "#2C4A1E"), (1, "#3E6428")])
    img = Image.fromarray(base.astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(seed + 5)
    greens = ["#3F6A27", "#4C7A2E", "#5B8A34", "#6E9A3C", "#86AE48", "#A8C25A"]
    for i in range(16000):
        x, y = rng.random() * n, rng.random() * n
        k = int(np.clip(2.6 + 1.2 * broad[int(y) % n, int(x) % n] + rng.normal(0, 1.2), 0, len(greens) - 1))
        col = tuple(int(c) for c in hexc(greens[k]))
        hi = tuple(int(c) for c in np.minimum(hexc(greens[k]) * 1.18 + 10, 255))
        size = rng.uniform(9, 18)
        ang = rng.uniform(0, math.pi * 2)
        wrapped(lambda px, py, size=size, ang=ang, col=col, hi=hi: leaf(d, px, py, size, ang, col, hi), n, x, y, 24)
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    save("foliage_albedo.png", np.asarray(img).astype(np.float32))


def leafcard(n=1024, seed=4):
    """A clump of leaves on a clear ground, for the cards round a crown's edge: round, denser in the middle."""
    img = Image.new("RGBA", (n, n), (70, 110, 45, 0))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(seed)
    greens = ["#3F6A27", "#4C7A2E", "#5B8A34", "#6E9A3C", "#86AE48", "#A8C25A"]
    for i in range(1500):
        r = (rng.random() ** 0.5) * n * 0.44
        a = rng.uniform(0, math.pi * 2)
        x, y = n / 2 + math.cos(a) * r, n / 2 + math.sin(a) * r * 0.9
        # lighter towards the top of the clump
        k = int(np.clip(2.5 - 2.2 * (y - n / 2) / n + rng.normal(0, 1.0), 0, len(greens) - 1))
        col = tuple(int(c) for c in hexc(greens[k])) + (255,)
        hi = tuple(int(c) for c in np.minimum(hexc(greens[k]) * 1.18 + 10, 255)) + (255,)
        leaf(d, x, y, rng.uniform(16, 30), rng.uniform(0, math.pi * 2), col, hi)
    img.save(os.path.join(OUT, "leafcard.png"))
    print("wrote leafcard.png", img.size)


# ---------------------------------------------------------------- sky
def sky(w=4096, h=2048, seed=5):
    """Equirectangular summer sky: deep blue overhead, pale towards the horizon, cream cumulus heaped in a band a
    little above it, their tops lit, their flat bases a soft blue-grey; below the horizon a warm haze."""
    v = (np.arange(h) + 0.5) / h                 # 0 at the zenith, 0.5 at the horizon, 1 at the nadir
    elev = (0.5 - v) * 180.0
    # pale only in a thin band over the horizon, a clear mid blue by a dozen degrees up (the target's sky)
    t = np.clip(elev / 90.0, 0, 1)
    col = ramp(t, [(0.0, "#B9D8F2"), (0.025, "#9CC6F0"), (0.07, "#7AB0E6"), (0.14, "#5E98D8"), (0.3, "#4A84CE"),
                   (1.0, "#3A6EC0")])
    below = ramp(np.clip(-elev / 30.0, 0, 1), [(0, "#D9E2E4"), (1, "#A9B6A0")])
    rows = np.where((elev >= 0)[:, None], col, below)
    img = np.repeat(rows[:, None, :], w, axis=1).astype(np.float32)
    mask = Image.new("L", (w, h), 0)
    lit = Image.new("L", (w, h), 0)
    dm, dl = ImageDraw.Draw(mask), ImageDraw.Draw(lit)
    rng = np.random.default_rng(seed)
    for c in range(64):
        u = rng.random()
        k = rng.random()
        # most clouds sit low, heaped over the hills as the target shows them; a few higher up
        e = rng.uniform(2, 9) if k < 0.6 else (rng.uniform(9, 24) if k < 0.85 else rng.uniform(24, 50))
        cx, base = u * w, (0.5 - e / 180.0) * h
        size = rng.uniform(22, 60) * (1.0 if e < 20 else 0.8)
        span = size * rng.uniform(2.0, 4.5)
        for p in range(int(rng.uniform(10, 26))):
            px = cx + rng.uniform(-span, span)
            # puffs higher towards the cloud's middle, all resting on its flat base
            mid = 1.0 - abs(px - cx) / span
            r = size * rng.uniform(0.45, 0.95) * (0.5 + 0.6 * mid)
            py = base - r * rng.uniform(0.2, 0.8) - size * 0.9 * mid * rng.uniform(0.3, 1.0)
            for dx in (-w, 0, w):
                x = px + dx
                dm.ellipse([x - r, py - r, x + r, min(py + r, base)], fill=255)
                # the lit cap of each puff, towards its top and the sun's side
                dl.ellipse([x - r * 0.75 + r * 0.15, py - r * 0.95, x + r * 0.85 + r * 0.15, py + r * 0.35], fill=255)
    mask = np.asarray(mask.filter(ImageFilter.GaussianBlur(3.5))).astype(np.float32)[..., None] / 255.0
    lit = np.asarray(lit.filter(ImageFilter.GaussianBlur(9))).astype(np.float32)[..., None] / 255.0
    cloud = hexc("#C2CEDF") * (1 - lit) + hexc("#FFF9EE") * lit
    img = img * (1 - mask * 0.97) + cloud * mask * 0.97
    save("sky_summer.png", img)


def mountains(w=4096, h=512, seed=6):
    """Hazy blue-violet range for the mountain ring: lighter at the tops, a little green low down."""
    v = (np.arange(h) + 0.5) / h
    n1 = fbm(w, 2.4, seed, lo=2.0)[:h, :] if h <= w else None
    t = np.clip(v[:, None] + 0.08 * n1, 0, 1)
    col = ramp(t, [(0.0, "#A9B3D3"), (0.35, "#8692BD"), (0.7, "#7480A8"), (0.9, "#6E8A86"), (1.0, "#6A8C6A")])
    save("mountain_summer.png", col)


# ---------------------------------------------------------------- meadow plants (cut-out cards)
def _rgba(h, a=255):
    return tuple(int(c) for c in hexc(h)) + (a,)


def _blade(d, x0, y0, height, lean, width, cols, steps=6):
    """One tapering, curving blade from its foot at (x0, y0) upwards, darker at the foot."""
    left, right = [], []
    for k in range(steps + 1):
        t = k / steps
        x, y = x0 + lean * t * t, y0 - height * t
        w = width * (1 - t) ** 0.9 + 0.6
        left.append((x - w, y))
        right.append((x + w, y))
    for k in range(steps):
        d.polygon([left[k], right[k], right[k + 1], left[k + 1]], fill=cols[min(len(cols) - 1, k * len(cols) // steps)])


def _petal(d, cx, cy, a, r0, r1, w, col, squash=0.8):
    """A lens-shaped petal from r0 to r1 out from (cx, cy) at angle a; squash flattens the flower's face."""
    ca, sa = math.cos(a), math.sin(a)
    pts = []
    for k in range(9):
        t = k / 8
        r = r0 + (r1 - r0) * t
        off = w * math.sin(math.pi * t)
        pts.append((cx + ca * r - sa * off, cy + (sa * r + ca * off) * squash))
    for k in range(7, 0, -1):
        t = k / 8
        r = r0 + (r1 - r0) * t
        off = -w * math.sin(math.pi * t)
        pts.append((cx + ca * r - sa * off, cy + (sa * r + ca * off) * squash))
    d.polygon(pts, fill=col)


GREENS = [["#4A6E22", "#628A2C", "#86A83C", "#B2C55A"], ["#56782A", "#739434", "#9AB648", "#C8D46E"],
          ["#5E7E2E", "#7E9C3A", "#A8BE52", "#D8DC82"]]


def _blades(d, rng, n, count, lo, hi, spread=0.13, width=(4, 9), h=None):
    h = h or n
    for i in range(count):
        cols = [_rgba(c) for c in GREENS[int(rng.integers(0, 3))]]
        x0 = n / 2 + rng.normal(0, n * spread)
        _blade(d, x0, h - 2, h * rng.uniform(lo, hi) * (1 - 0.8 * abs(x0 - n / 2) / n), rng.normal(0, n * 0.12),
               rng.uniform(*width), cols)


def _card(n, h=None):
    img = Image.new("RGBA", (n, h or n), (80, 120, 50, 0))
    return img, ImageDraw.Draw(img)


def tuft(n=512, seed=11):
    """A clump of meadow grass, lighter at the blades' tips."""
    img, d = _card(n)
    _blades(d, np.random.default_rng(seed), n, 80, 0.35, 0.95)
    img.save(os.path.join(OUT, "tuft.png"))
    print("wrote tuft.png", img.size)


def daisy(n=512, seed=12):
    """Ox-eye daisies over a little grass: white rayed heads with yellow middles."""
    img, d = _card(n)
    rng = np.random.default_rng(seed)
    _blades(d, rng, n, 26, 0.2, 0.5)
    for i in range(int(rng.integers(11, 16))):
        x0 = n / 2 + rng.normal(0, n * 0.14)
        hx, hy = x0 + rng.normal(0, n * 0.05), n - n * rng.uniform(0.35, 0.85)
        d.line([(x0, n - 2), (hx, hy)], fill=_rgba("#4E7A2C"), width=3)
        r = rng.uniform(24, 34)
        for k in range(13):
            a = 2 * math.pi * k / 13 + rng.uniform(-0.1, 0.1)
            shade = 0.86 + 0.14 * (0.5 - 0.5 * math.sin(a))
            _petal(d, hx, hy, a, r * 0.2, r, r * 0.17, tuple(int(c * shade) for c in (252, 250, 242)) + (255,))
        d.ellipse([hx - 8, hy - 7, hx + 8, hy + 7], fill=_rgba("#E8B423"))
        d.ellipse([hx - 5.5, hy - 6, hx + 4, hy + 1.5], fill=_rgba("#F6D44A"))
    img.save(os.path.join(OUT, "daisy.png"))
    print("wrote daisy.png", img.size)


def lupin(n=512, seed=13):
    """Lupins: tall spikes of violet, blue or pink florets, darker below, over hand-shaped leaves."""
    img, d = _card(n)
    rng = np.random.default_rng(seed)
    for i in range(4):
        cx, cy = n / 2 + rng.normal(0, n * 0.12), n - rng.uniform(20, 70)
        for k in range(7):
            _petal(d, cx, cy, -math.pi * (0.1 + 0.8 * k / 6), 3, rng.uniform(34, 48), 8, _rgba("#4A7A2A"), 0.6)
    palettes = [("#4B3591", "#7458B8", "#A48ADF"), ("#3C4C9E", "#5E74C9", "#93A6EA"), ("#8C3E7E", "#B860A6", "#E29AD2")]
    for i in range(int(rng.integers(6, 9))):
        pal = [_rgba(c) for c in palettes[int(rng.integers(0, 3))]]
        x0 = n / 2 + rng.normal(0, n * 0.11)
        top = n * rng.uniform(0.6, 0.95)
        lean = rng.normal(0, n * 0.04)
        d.line([(x0, n - 2), (x0 + lean, n - top)], fill=_rgba("#4E7A2C"), width=5)
        for j in range(30):
            t = 0.35 + 0.65 * j / 30
            x, y = x0 + lean * t, n - top * t
            sz = 6 + 13 * (1 - t)
            col = pal[min(2, int((t - 0.35) / 0.65 * 3))]
            side = -1 if j % 2 else 1
            d.ellipse([x + side * sz * 0.5 - sz, y - sz * 0.6, x + side * sz * 0.5 + sz * 0.3, y + sz * 0.6], fill=col)
        d.ellipse([x0 + lean - 4, n - top - 8, x0 + lean + 4, n - top + 4], fill=_rgba("#7E9A4A"))
    img.save(os.path.join(OUT, "lupin.png"))
    print("wrote lupin.png", img.size)


def buttercup(n=512, seed=14):
    """Buttercups: small glossy yellow cups on thin stems over short grass."""
    img, d = _card(n)
    rng = np.random.default_rng(seed)
    _blades(d, rng, n, 30, 0.2, 0.55)
    for i in range(int(rng.integers(11, 17))):
        x0 = n / 2 + rng.normal(0, n * 0.15)
        hx, hy = x0 + rng.normal(0, n * 0.06), n - n * rng.uniform(0.3, 0.8)
        d.line([(x0, n - 2), (hx, hy)], fill=_rgba("#557F2E"), width=2)
        r = rng.uniform(7, 11)
        d.ellipse([hx - r, hy - r * 0.8, hx + r, hy + r * 0.8], fill=_rgba("#D99A0E"))
        d.ellipse([hx - r * 0.85, hy - r * 0.85, hx + r * 0.8, hy + r * 0.45], fill=_rgba("#F4C51A"))
        d.ellipse([hx - r * 0.5, hy - r * 0.7, hx + r * 0.2, hy - r * 0.1], fill=_rgba("#FFE968"))
    img.save(os.path.join(OUT, "buttercup.png"))
    print("wrote buttercup.png", img.size)


def reed(n=512, seed=15):
    """Reeds at the water's edge: long olive leaves and a few brown bulrush heads (twice as tall as wide)."""
    h = 2 * n
    img, d = _card(n, h)
    rng = np.random.default_rng(seed)
    olive = [["#3E5A22", "#56742C", "#7A9440", "#A2B25E"], ["#465F26", "#617A30", "#88A048", "#B2BE6C"]]
    for i in range(int(rng.integers(3, 6))):
        x0 = n / 2 + rng.normal(0, n * 0.1)
        top = h * rng.uniform(0.72, 0.95)
        lean = rng.normal(0, n * 0.04)
        d.line([(x0, h - 2), (x0 + lean, h - top)], fill=_rgba("#5C7A34"), width=4)
        hx, hy = x0 + lean * 0.92, h - top * 0.86
        d.rounded_rectangle([hx - 8, hy - 44, hx + 8, hy + 44], radius=8, fill=_rgba("#6B4423"))
        d.rounded_rectangle([hx - 6, hy - 42, hx - 1, hy + 38], radius=3, fill=_rgba("#8A5A32"))
    for i in range(44):
        cols = [_rgba(c) for c in olive[int(rng.integers(0, 2))]]
        x0 = n / 2 + rng.normal(0, n * 0.12)
        _blade(d, x0, h - 2, h * rng.uniform(0.4, 0.92), rng.normal(0, n * 0.14), rng.uniform(4, 8), cols, steps=8)
    img.save(os.path.join(OUT, "reed.png"))
    print("wrote reed.png", img.size)


if __name__ == "__main__":
    want = sys.argv[2:] or ["grass", "path", "foliage", "leafcard", "sky", "mountains", "tuft", "daisy", "lupin",
                            "buttercup", "reed"]
    for name in want:
        globals()[name]()
