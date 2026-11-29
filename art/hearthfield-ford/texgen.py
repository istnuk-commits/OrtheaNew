"""Generates the tileable textures for the Hearthfield Ford mood scene.

Run with plain Python 3 (numpy + Pillow + scipy):  python texgen.py <out_dir>
Every texture is periodic (built in the frequency domain or with np.roll),
so it tiles without seams in Blender and in Unity. Normal maps use the
OpenGL convention (+Y up), which both Blender and Unity expect.
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = sys.argv[1] if len(sys.argv) > 1 else "textures"
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- helpers
def fbm(h, w, beta=2.0, seed=0, lo=1.0, hi=None, aniso=(1.0, 1.0)):
    """Periodic fractal noise in 0..1 (power spectrum ~ 1/f^beta)."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(h)[:, None] * h * aniso[0]
    fx = np.fft.rfftfreq(w)[None, :] * w * aniso[1]
    f = np.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1.0
    amp = 1.0 / np.power(f, beta / 2.0)
    amp[f < lo] = 0.0
    if hi is not None:
        amp[f > hi] = 0.0
    amp[0, 0] = 0.0
    ph = rng.uniform(0, 2 * np.pi, amp.shape)
    spec = amp * (np.cos(ph) + 1j * np.sin(ph))
    n = np.fft.irfft2(spec, s=(h, w))
    n -= n.min()
    n /= max(n.max(), 1e-9)
    return n


def cells(h, w, count, seed=0):
    """Periodic Worley F1 distance (0 at the cell centre)."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 1, (count, 2))
    yy, xx = np.mgrid[0:h, 0:w]
    yy = yy / h
    xx = xx / w
    d = np.full((h, w), 9.0)
    for py, px in pts:
        dy = np.abs(yy - py)
        dy = np.minimum(dy, 1 - dy)
        dx = np.abs(xx - px)
        dx = np.minimum(dx, 1 - dx)
        d = np.minimum(d, np.sqrt(dx * dx + dy * dy))
    return d / d.max()


def normal_from_height(hgt, strength=4.0):
    dx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * 0.5
    dy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * 0.5
    nx = -dx * strength * hgt.shape[1] / 256.0
    ny = dy * strength * hgt.shape[0] / 256.0  # image rows go down; OpenGL +Y up
    nz = np.ones_like(hgt)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    n = np.stack([nx / ln, ny / ln, nz / ln], -1)
    return ((n * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)


def lerp(a, b, t):
    t = t[..., None] if np.ndim(t) == 2 else t
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t


def save_rgb(name, arr):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").save(os.path.join(OUT, name))


def save_gray(name, arr):
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), "L").save(os.path.join(OUT, name))


def srgb(hexstr):
    hexstr = hexstr.lstrip("#")
    return [int(hexstr[i:i + 2], 16) for i in (0, 2, 4)]


def smooth(t, a, b):
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


S = 1024

# ---------------------------------------------------------------- snow
def snow():
    big = fbm(S, S, 2.6, 1, lo=2)
    mid = fbm(S, S, 2.0, 2, lo=8)
    fine = fbm(S, S, 1.2, 3, lo=64)
    crust = cells(S, S, 140, 4)
    h = 0.55 * big + 0.25 * mid + 0.08 * fine + 0.12 * smooth(crust, 0.0, 0.35)
    col = lerp(srgb("c9d3e6"), srgb("f4f7fc"), smooth(h, 0.25, 0.8))
    rng = np.random.default_rng(5)
    sparkle = (rng.random((S, S)) > 0.9985).astype(float)
    sparkle = np.array(Image.fromarray((sparkle * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))) / 255.0
    col = col + sparkle[..., None] * 40
    save_rgb("snow_albedo.png", col)
    save_rgb("snow_normal.png", normal_from_height(h, 3.0))
    save_gray("snow_rough.png", 0.72 - sparkle * 0.5 + fine * 0.1)


# ---------------------------------------------------------------- log wall (4 logs per tile, logs run along U)
def logwall():
    yy, xx = np.mgrid[0:S, 0:S] / S
    logs = 4
    v = (yy * logs) % 1.0
    idx = np.floor(yy * logs).astype(int)
    prof = np.sqrt(np.clip(1 - (2 * v - 1) ** 2, 0, 1))  # round log profile
    grain = fbm(S, S, 2.0, 11, lo=2, aniso=(0.08, 1.0))  # stretched along U
    cracks = fbm(S, S, 1.6, 12, lo=20, aniso=(0.05, 1.0))
    crackmask = smooth(cracks, 0.78, 0.86)
    knots = smooth(1 - cells(S, S, 18, 13), 0.93, 0.99)
    gap = 1 - smooth(prof, 0.0, 0.35)
    moss = fbm(S, S, 2.2, 14, lo=4) * gap
    tone = np.array([0.9, 1.05, 0.95, 1.1])[idx]
    dark = srgb("1c140f")
    mid = srgb("3b2a1f")
    light = srgb("5a4433")
    c = lerp(dark, mid, smooth(grain, 0.2, 0.8))
    c = lerp(c, light, smooth(grain, 0.75, 1.0) * prof)
    c = c * tone[..., None] * (0.55 + 0.45 * prof[..., None])
    c = lerp(c, dark, np.clip(crackmask + knots * 0.7, 0, 1))
    c = lerp(c, srgb("3c4a26"), smooth(moss, 0.45, 0.7) * 0.85)
    c = lerp(c, srgb("0d0907"), gap * 0.6)
    h = prof * 0.8 + grain * 0.12 - crackmask * 0.15 - knots * 0.05
    save_rgb("logwall_albedo.png", c)
    save_rgb("logwall_normal.png", normal_from_height(h, 6.0))
    save_gray("logwall_rough.png", 0.82 + 0.1 * gap - 0.1 * prof)


# ---------------------------------------------------------------- roof: snow over dark thatch/turf
def roof():
    yy, xx = np.mgrid[0:S, 0:S] / S
    straw = fbm(S, S, 1.5, 21, lo=8, aniso=(1.0, 0.06))  # streaks run down the slope (V)
    rows = (yy * 10) % 1.0
    thatch_h = straw * 0.6 + (1 - rows) * 0.3
    snowh = fbm(S, S, 2.4, 22, lo=2) * 0.8 + fbm(S, S, 1.8, 23, lo=16) * 0.2
    cover = smooth(snowh + 0.15 * (1 - rows), 0.38, 0.52)
    thatch = lerp(srgb("2a2018"), srgb("5c4a35"), smooth(straw, 0.3, 0.9))
    snowc = lerp(srgb("bcc8dc"), srgb("eef2fa"), smooth(snowh, 0.4, 0.9))
    c = lerp(thatch, snowc, cover)
    h = thatch_h * (1 - cover) + (0.6 + snowh * 0.4) * cover
    save_rgb("roof_albedo.png", c)
    save_rgb("roof_normal.png", normal_from_height(h, 5.0))
    save_gray("roof_rough.png", 0.9 - cover * 0.2)


# ---------------------------------------------------------------- bark (fibres run along V)
def bark():
    fib = fbm(S, S, 1.8, 31, lo=4, aniso=(1.0, 0.07))
    plates = cells(S, S, 60, 32)
    plates = np.array(Image.fromarray((plates * 255).astype(np.uint8)).resize((S, S)))
    furrow = smooth(fbm(S, S, 1.4, 33, lo=6, aniso=(1.0, 0.12)), 0.55, 0.75)
    lichen = smooth(fbm(S, S, 2.4, 34, lo=4), 0.68, 0.8)
    c = lerp(srgb("2b2119"), srgb("6a5847"), smooth(fib, 0.2, 0.9))
    c = lerp(c, srgb("17110c"), furrow * 0.8)
    c = lerp(c, srgb("7d8566"), lichen * 0.6)
    h = fib * 0.5 + (1 - furrow) * 0.5
    save_rgb("bark_albedo.png", c)
    save_rgb("bark_normal.png", normal_from_height(h, 7.0))


# ---------------------------------------------------------------- end grain (log ends, one disc per texture)
ENDGRAIN_VERSIONS = 8


def endgrain_version(seed, n):
    """One log end: growth rings around an off-centre pith, darker heartwood, a few drying cracks and
    faint saw marks. Every seed is a different log."""
    rng = np.random.default_rng(1000 + seed)
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5 - n / 2) / (n / 2)
    r = np.sqrt(xx * xx + yy * yy)
    # rings grow around the pith, which is rarely in the middle; they are a little oval and wavy
    px, py = rng.uniform(-0.16, 0.16, 2)
    squash = rng.uniform(0.86, 1.0)
    turn = rng.uniform(0, np.pi)
    ax = (xx - px) * np.cos(turn) + (yy - py) * np.sin(turn)
    ay = -(xx - px) * np.sin(turn) + (yy - py) * np.cos(turn)
    rr = np.sqrt(ax * ax + (ay / squash) ** 2)
    ang = np.arctan2(yy - py, xx - px)
    wob = (fbm(n, n, 2.6, 300 + seed, lo=2) - 0.5) * rng.uniform(0.05, 0.11)
    count = rng.uniform(13, 22)
    late = np.clip(np.sin((rr + wob) * count * 2 * np.pi) * 0.5 + 0.5, 0, 1) ** rng.uniform(1.6, 3.0)   # thin dark latewood
    fine = fbm(n, n, 1.4, 400 + seed, lo=12)
    light = np.array(srgb("b09c82"), float) * rng.uniform(0.9, 1.08)
    dark = np.array(srgb("6f5f4f"), float) * rng.uniform(0.88, 1.05)
    c = lerp(light, dark, late * 0.75 + fine * 0.25)
    # heartwood: the middle of the log is darker and warmer
    heart = 1 - smooth(rr, rng.uniform(0.25, 0.4), rng.uniform(0.5, 0.7))
    c = lerp(c, c * np.array([0.82, 0.72, 0.62]), heart * rng.uniform(0.35, 0.8))
    # weathering: grey patches on some logs
    grey = smooth(fbm(n, n, 2.2, 500 + seed, lo=2), 0.45, 0.8) * rng.uniform(0.0, 0.5)
    c = lerp(c, c.mean(-1, keepdims=True) * np.array([0.98, 1.0, 1.04]), grey)
    # saw marks: faint parallel lines
    saw_dir = rng.uniform(0, np.pi)
    saw = np.sin((xx * np.cos(saw_dir) + yy * np.sin(saw_dir)) * rng.uniform(55, 90) + fbm(n, n, 2.0, 600 + seed, lo=2) * 4)
    c = c * (1 + 0.035 * saw[..., None])
    # drying cracks run from near the pith towards the bark, widest part-way out
    crack = np.zeros((n, n))
    for _ in range(int(rng.choice([0, 1, 1, 2, 2, 3]))):
        a0 = rng.uniform(-np.pi, np.pi)
        reach = rng.uniform(0.45, 0.95)
        start = rng.uniform(0.0, 0.12)
        width = rng.uniform(0.012, 0.03)
        bend = (fbm(n, n, 2.4, int(rng.integers(1, 9999)), lo=2) - 0.5) * 0.5
        d = np.abs(np.angle(np.exp(1j * (ang - a0 - bend * rr)))) * rr           # distance from the crack line
        along = smooth(rr, start, start + 0.08) * (1 - smooth(rr, reach * 0.75, reach))
        w = width * (0.35 + 0.65 * np.sin(np.clip((rr - start) / max(reach - start, 1e-3), 0, 1) * np.pi))
        crack = np.maximum(crack, (1 - smooth(d, w * 0.4, w)) * along)
    c = lerp(c, srgb("241a12"), crack)
    # sapwood stain, bark, and the dark surround that every version shares
    c = lerp(c, srgb("5a3f26"), smooth(r, 0.80, 0.9) * rng.uniform(0.75, 1.0))
    c = lerp(c, srgb("2b2019"), smooth(r, 0.9, 0.95))
    return c


def endgrain():
    save_rgb("endgrain_albedo.png", endgrain_version(0, 512))       # the plain texture: one log end for every log
    for v in range(ENDGRAIN_VERSIONS):                              # the versions tileset.py puts on a sheet
        save_rgb("endgrain_v%d.png" % v, endgrain_version(v, 256))


# ---------------------------------------------------------------- weathered planks (grain along U)
def planks():
    yy, xx = np.mgrid[0:S, 0:S] / S
    boards = 4
    v = (yy * boards) % 1.0
    idx = np.floor(yy * boards).astype(int)
    grain = fbm(S, S, 1.8, 51, lo=3, aniso=(0.06, 1.0))
    seam = smooth(np.minimum(v, 1 - v), 0.0, 0.03)
    tone = np.array([1.0, 0.85, 1.1, 0.92])[idx]
    c = lerp(srgb("3a3129"), srgb("7a6c5c"), smooth(grain, 0.2, 0.95)) * tone[..., None]
    c = c * (0.35 + 0.65 * seam[..., None])
    h = grain * 0.3 + seam * 0.7
    save_rgb("planks_albedo.png", c)
    save_rgb("planks_normal.png", normal_from_height(h, 5.0))


# ---------------------------------------------------------------- granite with moss and lichen
def stone():
    base = fbm(S, S, 2.2, 61, lo=2)
    speck = fbm(S, S, 0.6, 62, lo=120)
    pits = smooth(1 - cells(S, S, 300, 63), 0.9, 0.97)
    moss = smooth(fbm(S, S, 2.4, 64, lo=3), 0.6, 0.75)
    lichen = smooth(fbm(S, S, 1.6, 65, lo=12), 0.74, 0.8)
    c = lerp(srgb("3d3e40"), srgb("8a8b88"), smooth(base * 0.7 + speck * 0.3, 0.2, 0.9))
    c = lerp(c, srgb("222322"), pits * 0.7)
    c = lerp(c, srgb("33421f"), moss * 0.85)
    c = lerp(c, srgb("a3ab8c"), lichen * 0.5)
    h = base * 0.6 + speck * 0.2 - pits * 0.2 + moss * 0.05
    save_rgb("stone_albedo.png", c)
    save_rgb("stone_normal.png", normal_from_height(h, 5.0))
    save_gray("stone_rough.png", 0.85 - moss * 0.1)


# ---------------------------------------------------------------- coarse wool
def wool():
    yy, xx = np.mgrid[0:S, 0:S]
    weave = (np.sin(xx / S * 2 * np.pi * 160) * np.sin(yy / S * 2 * np.pi * 160)) * 0.5 + 0.5
    felt = fbm(S, S, 1.4, 71, lo=8)
    blot = fbm(S, S, 2.6, 72, lo=2)
    c = lerp(srgb("1f1b18"), srgb("4a4239"), smooth(felt * 0.6 + weave * 0.25 + blot * 0.3, 0.2, 0.95))
    h = weave * 0.4 + felt * 0.6
    save_rgb("wool_albedo.png", c)
    save_rgb("wool_normal.png", normal_from_height(h, 3.0))


# ---------------------------------------------------------------- fur trim
def fur():
    f = fbm(S, S, 1.0, 81, lo=30, aniso=(1.0, 0.15))
    c = lerp(srgb("3b3029"), srgb("a08f7a"), smooth(f, 0.3, 0.9))
    save_rgb("fur_albedo.png", c)
    save_rgb("fur_normal.png", normal_from_height(f, 4.0))


# ---------------------------------------------------------------- ice
def ice():
    a = fbm(S, S, 2.0, 91, lo=2)
    cr = cells(S, S, 80, 92)
    crack = smooth(1 - np.abs(cr - np.roll(cr, 3, 1)) * 40, 0.85, 1.0)
    c = lerp(srgb("9fc3dd"), srgb("e3f1fb"), smooth(a, 0.2, 0.9))
    c = lerp(c, srgb("ffffff"), crack * 0.5)
    save_rgb("ice_albedo.png", c)
    save_rgb("ice_normal.png", normal_from_height(a * 0.8 + crack * 0.2, 4.0))


# ---------------------------------------------------------------- water ripples
def water():
    a = fbm(S, S, 2.8, 101, lo=3, aniso=(1.0, 0.5))
    b = fbm(S, S, 1.8, 102, lo=20, aniso=(1.0, 0.6))
    save_rgb("water_normal.png", normal_from_height(a * 0.7 + b * 0.3, 2.5))


# ---------------------------------------------------------------- spruce branch card (alpha)
def needles():
    w, h = 512, 1024
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(111)
    # the twig runs bottom (attached to trunk) to top (tip), with sub-twigs
    def twig(x0, y0, x1, y1, width, depth):
        d.line([(x0, y0), (x1, y1)], fill=(52, 38, 28, 255), width=max(1, int(width)))
        length = math.hypot(x1 - x0, y1 - y0)
        steps = int(length / 2)
        for i in range(steps):
            t = i / max(steps, 1)
            px = x0 + (x1 - x0) * t
            py = y0 + (y1 - y0) * t
            ang = math.atan2(y1 - y0, x1 - x0)
            nl = (30 if depth == 0 else 22) * (1 - 0.5 * t)
            for side in (-1, 1):
                a = ang + side * (0.9 + rng.uniform(-0.25, 0.25))
                g = int(rng.uniform(40, 75))
                col = (int(g * 0.45), g, int(g * 0.62), 255)
                d.line([(px, py), (px + math.cos(a) * nl, py + math.sin(a) * nl)], fill=col, width=3)
        if depth < 1:
            n = 15
            for i in range(1, n):
                t = i / n
                px = x0 + (x1 - x0) * t
                py = y0 + (y1 - y0) * t
                ang = math.atan2(y1 - y0, x1 - x0)
                for side in (-1, 1):
                    a = ang + side * 0.75
                    l = length * 0.45 * (1 - t * 0.75)
                    twig(px, py, px + math.cos(a) * l, py + math.sin(a) * l, width * 0.5, depth + 1)
    twig(w / 2, h - 10, w / 2, 20, 6, 0)
    img = img.filter(ImageFilter.SMOOTH)
    img.save(os.path.join(OUT, "spruce_branch.png"))


# ---------------------------------------------------------------- rune stone carving (serpent knot band)
def runes():
    w, h = 512, 1536
    hi = Image.new("L", (w * 2, h * 2), 0)
    d = ImageDraw.Draw(hi)
    W, H = w * 2, h * 2
    cx = W / 2

    def ribbon(phase, amp, width):
        pts = []
        for i in range(0, 1001):
            t = i / 1000
            y = 80 + t * (H - 160)
            x = cx + amp * math.sin(t * 2 * math.pi * 3.5 + phase)
            pts.append((x, y))
        d.line(pts, fill=255, width=width, joint="curve")
        d.line(pts, fill=0, width=width - 22, joint="curve")

    ribbon(0, W * 0.22, 64)
    ribbon(math.pi, W * 0.22, 64)
    # serpent head at the top and tail at the bottom
    d.ellipse([cx - 70, 30, cx + 70, 170], outline=255, width=20)
    d.ellipse([cx - 14, 80, cx + 14, 108], fill=255)
    # a band of rune-like staves down each side of the knot
    rng = np.random.default_rng(121)
    for col in (W * 0.1, W * 0.9):
        y = 260
        while y < H - 260:
            x = col
            d.line([(x, y), (x, y + 70)], fill=255, width=14)
            k = rng.integers(0, 4)
            if k == 0:
                d.line([(x, y + 10), (x + 30, y + 40)], fill=255, width=12)
            elif k == 1:
                d.line([(x, y + 10), (x - 30, y + 40)], fill=255, width=12)
                d.line([(x, y + 40), (x - 30, y + 70)], fill=255, width=12)
            elif k == 2:
                d.line([(x - 28, y + 20), (x + 28, y + 50)], fill=255, width=12)
            else:
                d.line([(x, y + 35), (x + 28, y + 10)], fill=255, width=12)
                d.line([(x, y + 35), (x + 28, y + 60)], fill=255, width=12)
            y += 120
    mask = hi.resize((w, h), Image.LANCZOS).filter(ImageFilter.GaussianBlur(1.2))
    mask.save(os.path.join(OUT, "runes_mask.png"))


# ---------------------------------------------------------------- lit window (mullions, warm glass)
def window():
    w, h = 256, 256
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    glow = 1 - np.sqrt((xx - 0.5) ** 2 + (yy - 0.55) ** 2) * 1.2
    c = lerp(srgb("8a3e0c"), srgb("ffcf7a"), np.clip(glow, 0, 1))
    frame = (np.abs(xx - 0.5) < 0.04) | (np.abs(yy - 0.5) < 0.04) | (xx < 0.07) | (xx > 0.93) | (yy < 0.07) | (yy > 0.93)
    c[frame] = srgb("1a120c")
    save_rgb("window_albedo.png", c)


# ---------------------------------------------------------------- sky panorama (equirectangular, used in Blender and as the Unity skybox)
def sky():
    w, h = 4096, 2048
    yy, xx = np.mgrid[0:h, 0:w]
    lat = (0.5 - yy / h) * np.pi  # +pi/2 top
    lon = (xx / w) * 2 * np.pi - np.pi  # -pi..pi ; 0 = image centre
    el = lat
    # afterglow sits towards lon = sun_lon, low on the horizon
    sun_lon = -0.28
    dl = np.angle(np.exp(1j * (lon - sun_lon)))
    glow = np.exp(-(dl ** 2) / 0.6) * np.exp(-np.clip(el - 0.06, 0, None) / 0.07)
    glow2 = np.exp(-(dl ** 2) / 1.0) * np.exp(-np.clip(el, 0, None) / 0.16)
    t = np.clip(el / (np.pi / 2), 0, 1)
    zen = np.array(srgb("141634"), float)
    mid = np.array(srgb("2a2e66"), float)
    hor = np.array(srgb("584c88"), float)
    c = lerp(hor, mid, smooth(t, 0.0, 0.18))
    c = lerp(c, zen, smooth(t, 0.15, 0.75))
    c = lerp(c, srgb("8a4f70"), glow2 * 0.35)
    c = lerp(c, srgb("ff9a70"), np.clip(glow * 3.4, 0, 1))
    c = lerp(c, srgb("ffb565"), np.clip(glow * 2.0 - 1.0, 0, 1))
    # streaky clouds
    cl = fbm(512, 1024, 2.3, 131, lo=2, aniso=(0.25, 1.0))
    cl = np.array(Image.fromarray((cl * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)) / 255.0
    cmask = smooth(cl, 0.5, 0.78) * smooth(t, 0.02, 0.1) * (1 - smooth(t, 0.45, 0.8))
    cloudcol = lerp(srgb("2a2140"), srgb("c06e7e"), np.clip(glow2 * 1.8, 0, 1))
    c = lerp(c, cloudcol, cmask * 0.85)
    # stars
    rng = np.random.default_rng(132)
    st = np.zeros((h, w))
    n = 5000
    sy = rng.integers(0, int(h * 0.45), n)
    sx = rng.integers(0, w, n)
    st[sy, sx] = rng.uniform(0.3, 1.0, n) ** 3
    st = st * (1 - cmask) * smooth(t, 0.12, 0.4)
    c = c + st[..., None] * 255
    # below the horizon: dark
    below = el < 0
    c[below] = lerp(hor, srgb("0b0a12"), smooth(-el, 0, 0.2))[below]
    save_rgb("sky_pano.png", c)


# ---------------------------------------------------------------- moon (crescent, alpha)
def moon():
    n = 256
    yy, xx = (np.mgrid[0:n, 0:n] - n / 2) / (n / 2)
    r1 = np.sqrt(xx ** 2 + yy ** 2)
    r2 = np.sqrt((xx - 0.35) ** 2 + (yy + 0.2) ** 2)
    a = smooth(1 - r1, 0.0, 0.06) * smooth(r2, 0.85, 0.92)
    img = np.zeros((n, n, 4))
    img[..., 0] = 255
    img[..., 1] = 244
    img[..., 2] = 220
    img[..., 3] = a * 255
    Image.fromarray(img.astype(np.uint8), "RGBA").save(os.path.join(OUT, "moon.png"))


def snowbranch():
    """Snow clumps that sit on top of the spruce branch cards (same layout as spruce_branch.png)."""
    br = np.array(Image.open(os.path.join(OUT, "spruce_branch.png")))
    a = br[..., 3] / 255.0
    a = np.array(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(3))) / 255.0
    n = fbm(1024, 512, 2.0, 141, lo=6)
    m = smooth(a * (0.55 + n), 0.75, 0.95)
    out = np.zeros((1024, 512, 4))
    col = lerp(srgb("b9c6dc"), srgb("f2f5fb"), n)
    out[..., :3] = col
    out[..., 3] = m * 255
    Image.fromarray(out.astype(np.uint8), "RGBA").save(os.path.join(OUT, "spruce_snow.png"))


if __name__ == "__main__":
    for fn in (snow, logwall, roof, bark, endgrain, planks, stone, wool, fur, ice, water, needles, snowbranch, runes, window, sky, moon):
        fn()
        print("made", fn.__name__)
    # textures painted by the Astra image model (see astra/README.md) override or add to the code-painted set
    import shutil
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "astra")
    for f in sorted(os.listdir(here)) if os.path.isdir(here) else []:
        if f.endswith(".png") and not f.startswith("src_"):
            shutil.copy(os.path.join(here, f), os.path.join(OUT, f))
            print("copied", f)
    # tile sheets: several versions of each tile that fit next to each other (see tileset.py)
    import tileset
    if not tileset.build(OUT):
        sys.exit("a tile sheet failed its check: see the line marked CHECK above")
