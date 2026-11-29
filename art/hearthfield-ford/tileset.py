"""Builds tile sheets: several versions of each texture that fit next to each other in any order.

    python3 tileset.py <out_dir> [--check <dir>]

A plain tiling texture repeats the same picture every tile. A tile sheet holds several
versions of the tile, and the materials show a different version in every tile cell
(tilevariants.py says which, for Blender and for the Orthea/TileVariants shader in the
Unity client alike), so no two stretches of snow, wall or bark look the same.

For that to work without seams, every version must fit against every other version.
All versions of a family therefore share one thin border ring: the outermost pixels of
every tile come from the same "ring" picture, which continues across its own edges.
Inside the ring each tile keeps its own content. The join between the two runs along
the path where they differ least, with broad colour differences faded out over a wider
band, so the ring does not show as a frame.

Versions are cut from the paintings in astra/ (see astra/README.md). Dropping another
painting into astra/src/ (snow_c.png, logwall_b.png ...) adds versions without any code
change: the sheet grows, and tilesets.json tells Blender and Unity its new layout. A sheet
holds at most 16 versions; build() says so when it has to leave some out.

Writes into <out_dir>:
  tiles_<family>_albedo.png, tiles_<family>_normal.png   the sheets (OpenGL normals, +Y up)
  tilesets.json                                          layout of every sheet
With --check it also writes random mosaics there and prints how well the borders fit.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from tilevariants import pick_version

HERE = os.path.dirname(os.path.abspath(__file__))
ASTRA = os.path.join(HERE, "astra")

T = 512        # tile size in pixels (log courses use their own size, see FAMILIES)
EDGE = 6       # the outermost pixels of every tile are pure ring
BAND = 56      # the join between ring and tile stays within this many pixels of the edge
FADE = 96      # broad colour differences fade out over this many pixels from the edge
LAP = 64       # width of the joins inside the ring itself

# One entry per sheet.
#   sources  paintings, in order (missing files are skipped, so the sheets work with whatever exists)
#   like     the plain texture the versions must match in colour and contrast
#   mode     "quad": the four quarters of each painting are the versions (tiles keep the painting's
#            texel density, so a material shows two tile cells per old tile);
#            "courses": every log course of a wall painting, turned so the grain runs along V;
#            "separate": whole pictures that never touch each other (log ends). They are only put
#            side by side on a sheet: no shared border and no normal map. Their sources are the
#            pictures texgen.py paints into the output folder, not paintings in astra/
#   bump     strength of the normal map made from the picture's brightness
#   flips    mirrored copies may fill the sheet when there are fewer versions than places ("u", "v" or both;
#            empty where a mirror image would look wrong, such as snow drifts shaded from one side)
#   fill     the sheet has at least this many places
#   size     tile size in pixels (width, height) where it is not T x T. A log course is long and narrow:
#            256 x 1024 keeps every pixel of the painting along the log (the picture covers 1.8 m of log)
#   slope    how much steeper the normal map is across the tile than along it, for tiles whose pixels
#            are not square on the model (a log pixel is 1.2 mm across the log and 1.8 mm along it)
FAMILIES = [
    dict(name="snow", mode="quad", sources="src/snow_*.png", like="astra_snow_albedo.png", bump=16.0, flips="", fill=4),
    dict(name="granite", mode="quad", sources="src/granite_*.png", like="astra_granite_albedo.png", bump=8.0, flips="uv",
         fill=8),
    dict(name="bark", mode="quad", sources="src/bark_*.png", like="astra_bark_albedo.png", bump=8.0, flips="uv", fill=8),
    dict(name="roofsnow", mode="quad", sources="astra_roofsnow_albedo.png", like="astra_roofsnow_albedo.png", bump=14.0,
         flips="", fill=4),
    dict(name="log", mode="courses", sources="src/logwall_*.png", like="astra_log_albedo.png", bump=7.0, flips="v", fill=8,
         size=(256, 1024), slope=1.5),
    dict(name="endgrain", mode="separate", sources="endgrain_v*.png", fill=8, size=(256, 256)),
]
GRIDS = ((2, 2), (4, 2), (4, 4))   # sheet layouts (columns, rows); sheets stay powers of two


# ---------------------------------------------------------------- small helpers
def load(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0


def save(path, arr):
    Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB").save(path)


def lum(a):
    return a.mean(2)


def blur(a, sigma, mode):
    return gaussian_filter(a, (sigma, sigma, 0) if a.ndim == 3 else sigma, mode=mode)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def resize(a, w, h):
    img = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB").resize((w, h), Image.LANCZOS)
    return np.asarray(img).astype(np.float32) / 255.0


# ---------------------------------------------------------------- colour matching
def match(painting, like):
    """Bring a painting to the plain texture's mean colour and contrast, and flatten slow drifts
    in brightness, so that no version is the bright one or the dark one in a mix."""
    a = painting.copy()
    big = blur(a, 0.2 * a.shape[0], "reflect")
    a -= 0.6 * (big - a.reshape(-1, 3).mean(0))
    own = lum(a).std()
    want = lum(like).std()
    k = float(np.clip(want / max(own, 1e-6), 0.85, 1.2))
    mean = a.reshape(-1, 3).mean(0)
    a = (a - mean) * k + like.reshape(-1, 3).mean(0)
    return np.clip(a, 0, 1)


def level(tile, like):
    """Small per-tile correction after cutting: every tile ends at the family's mean colour."""
    return np.clip(tile + (like.reshape(-1, 3).mean(0) - tile.reshape(-1, 3).mean(0)), 0, 1)


# ---------------------------------------------------------------- cutting versions out of paintings
def quarters(painting):
    h, w = painting.shape[:2]
    out = []
    for qy in (0, 1):
        for qx in (0, 1):
            q = painting[qy * h // 2:(qy + 1) * h // 2, qx * w // 2:(qx + 1) * w // 2]
            out.append(q if q.shape[:2] == (T, T) else resize(q, T, T))
    return out


def gap_rows(painting):
    """Rows of the dark moss-filled gaps between the log courses of a wall painting."""
    rows = gaussian_filter1d(lum(painting).mean(1), 4, mode="wrap")
    n = len(rows)
    dark = np.percentile(rows, 25)
    gaps = [i for i in range(n) if rows[i] < rows[i - 1] and rows[i] <= rows[(i + 1) % n] and rows[i] < dark]
    merged = []
    for g in gaps:   # a gap right at the top and bottom edge is one gap
        if merged and g - merged[-1] < 60:
            continue
        merged.append(g)
    if merged and merged[0] + n - merged[-1] < 60:
        merged.pop()
    return merged


def courses(painting, w, h):
    """Each log course as a w x h tile, turned so the grain runs along V (up the image)."""
    n = painting.shape[0]
    gaps = gap_rows(painting)
    out = []
    for i, g in enumerate(gaps):
        nxt = gaps[i + 1] if i + 1 < len(gaps) else gaps[0] + n
        rows = np.arange(g, nxt) % n
        strip = painting[rows]                       # (course height, length, 3): the log runs along x
        turned = np.transpose(strip, (1, 0, 2))      # the log runs along y (V)
        out.append(resize(turned, w, h))
    return out


def flipped(tile, how):
    return tile[::-1] if how == "v" else tile[:, ::-1]


# ---------------------------------------------------------------- the shared ring
def join(a, b):
    """Two pictures of the same size joined left to right: a on the left, b on the right, switching
    along the path where they differ least, with broad colour faded across the whole width."""
    h, w = a.shape[:2]
    diff = gaussian_filter(((a - b) ** 2).mean(2), 1.0, mode="nearest")
    path = seam(diff[:, 4:w - 4] / max(float(diff.mean()), 1e-9)) + 4
    sharp = gaussian_filter((np.arange(w)[None, :] > path[:, None]).astype(np.float32), 0.8, mode="nearest")
    sharp[:, :2] = 0.0
    sharp[:, -2:] = 1.0
    wide = smoothstep(0.0, w - 1.0, np.arange(w, dtype=np.float32))[None, :, None]
    lo_a = blur(a, 6.0, "nearest")
    lo_b = blur(b, 6.0, "nearest")
    return lo_a * (1 - wide) + lo_b * wide + (a - lo_a) * (1 - sharp[..., None]) + (b - lo_b) * sharp[..., None]


def calm_ring(painting):
    """The ring: the border every version of a family shares.

    It is the middle cross of the calmest T x T window of the painting, rolled by half a tile so
    the cross lies on the border. Across each border the ring is then the painting itself, uncut.
    Half-way along each side the window's two ends meet; there the painting's own continuation on
    either side is joined along the path of least difference."""
    l = lum(painting)
    busy = np.abs(blur(l, 5, "reflect") - blur(l, 40, "reflect")) + 0.5 * np.abs(l - blur(l, 5, "reflect"))
    busy = blur(busy, 6, "reflect")
    h, w = l.shape
    half = T // 2
    m = LAP // 2
    cols = np.cumsum(busy, axis=0)   # running sum down every column
    rows = np.cumsum(busy, axis=1)   # running sum along every row
    best = None
    for cy in range(half + m, h - half - m + 1, 8):
        for cx in range(half + m, w - half - m + 1, 8):
            if abs(cx - w // 2) < 16 or abs(cy - h // 2) < 16:
                continue     # the four screen captures of a painting meet in its middle: no border along that
            arm_v = cols[cy + half - 1, cx] - cols[cy - half - 1, cx]
            arm_h = rows[cy, cx + half - 1] - rows[cy, cx - half - 1]
            if best is None or arm_v + arm_h < best[0]:
                best = (arm_v + arm_h, cx, cy)
    _, cx, cy = best
    x0 = cx - half
    y0 = cy - half

    def part(u0, u1, v0, v1):      # a piece of the painting in window coordinates (may reach past the window)
        return painting[y0 + v0:y0 + v1, x0 + u0:x0 + u1]

    ring = np.roll(part(0, T, 0, T), (half, half), axis=(0, 1)).copy()
    d = FADE + 16
    deep = np.arange(-d, d) % T
    span = np.arange(half - m, half + m)
    # half-way along the top and bottom sides: the window's right end meets its left end
    ring[np.ix_(deep, span)] = join(part(T - m, T + m, half - d, half + d), part(-m, m, half - d, half + d))
    # half-way along the left and right sides: the window's bottom end meets its top end
    a = np.transpose(part(half - d, half + d, T - m, T + m), (1, 0, 2))
    b = np.transpose(part(half - d, half + d, -m, m), (1, 0, 2))
    ring[np.ix_(span, deep)] = np.transpose(join(a, b), (1, 0, 2))
    return ring


def course_ring(tile):
    """Ring for log courses: along the log (V) it is a stretch from inside one course, which
    continues across the border by construction. Around the log (U) both edges are the dark moss
    gap; they are evened out to one profile so the tile also closes on itself around the log.

    The border is put five eighths of the way along the course, not half-way: the paintings were
    put together from four screen captures that meet in the middle, and a few pixels are missing
    there, so the middle is the one place a border should not be."""
    ring = np.roll(tile, tile.shape[0] * 5 // 8, axis=0)
    edge = 0.5 * (ring[:, 0] + ring[:, -1])
    for x in range(EDGE * 2):
        w = 1.0 - smoothstep(EDGE * 0.5, EDGE * 2.0, x)
        ring[:, x] = ring[:, x] * (1 - w) + edge * w
        ring[:, -1 - x] = ring[:, -1 - x] * (1 - w) + edge * w
    return ring


# ---------------------------------------------------------------- fitting a version into the ring
def seam(cost):
    """Cheapest top-to-bottom path through cost (rows, band): one column index per row."""
    h, b = cost.shape
    acc = cost.astype(np.float64).copy()
    for y in range(1, h):
        prev = acc[y - 1]
        left = np.concatenate(([np.inf], prev[:-1]))
        right = np.concatenate((prev[1:], [np.inf]))
        acc[y] += np.minimum(prev, np.minimum(left, right))
    path = np.empty(h, dtype=np.int64)
    path[-1] = int(np.argmin(acc[-1]))
    for y in range(h - 2, -1, -1):
        x = path[y + 1]
        lo = max(0, x - 1)
        hi = min(b, x + 2)
        path[y] = lo + int(np.argmin(acc[y, lo:hi]))
    return path


def fit(tile, ring, sides="lrtb", band=BAND, fade=FADE):
    """The tile with its border replaced by the ring's. Fine detail switches along the path of
    least difference inside band; broad colour fades from tile to ring over fade."""
    h, w = tile.shape[:2]
    diff = np.sqrt(((tile - ring) ** 2).mean(2))
    diff = gaussian_filter(diff, 1.0, mode="nearest")
    cost = diff * diff / max(float((diff * diff).mean()), 1e-9)
    depth = np.arange(band - EDGE, dtype=np.float32) / (band - EDGE)
    inside = np.ones((h, w), dtype=bool)
    for k, side in enumerate("ltrb"):      # rot90 k times brings each side to the left
        if side not in sides:
            continue
        c = np.rot90(cost, -k)[:, EDGE:band] + 0.5 * depth[None, :]
        path = seam(c) + EDGE
        across = h if k % 2 else w         # width of the turned picture
        m = np.arange(across)[None, :] > path[:, None]
        inside &= np.rot90(m, k)
    sharp = gaussian_filter(inside.astype(np.float32), 0.8, mode="nearest")
    far = max(h, w)
    d_x = np.minimum(np.arange(w), w - 1 - np.arange(w))[None, :] if ("l" in sides or "r" in sides) else np.full((1, w), far)
    d_y = np.minimum(np.arange(h), h - 1 - np.arange(h))[:, None] if ("t" in sides or "b" in sides) else np.full((h, 1), far)
    dist = np.minimum(d_x, d_y) + np.zeros((h, w), dtype=np.int64)
    sharp[dist < 2] = 0.0
    wide = smoothstep(1.0, float(fade), dist.astype(np.float32))
    lo_t = blur(tile, 6.0, "nearest")
    lo_r = blur(ring, 6.0, "wrap")
    low = lo_t * wide[..., None] + lo_r * (1 - wide[..., None])
    high = (tile - lo_t) * sharp[..., None] + (ring - lo_r) * (1 - sharp[..., None])
    return np.clip(low + high, 0, 1), inside


# ---------------------------------------------------------------- normal maps
def normal_map(tile, strength, slope=1.0):
    """Normal map from brightness (bright = raised), OpenGL convention. The border wraps around,
    which is right for every neighbour because every tile shares the ring."""
    l = gaussian_filter(lum(tile), 1.2, mode="wrap")
    gx = np.roll(l, -1, 1) - np.roll(l, 1, 1)
    gy = np.roll(l, -1, 0) - np.roll(l, 1, 0)
    nx = -gx * strength * slope ** 0.5
    ny = gy * strength / slope ** 0.5
    ln = np.sqrt(nx * nx + ny * ny + 1)
    return np.stack([nx / ln, ny / ln, 1 / ln], 2) * 0.5 + 0.5


# ---------------------------------------------------------------- sheets
def find(pattern):
    return sorted(glob.glob(os.path.join(ASTRA, pattern)))


def build_family(fam, out):
    tw, th = fam.get("size", (T, T))
    if fam["mode"] == "separate":
        return build_separate(fam, sorted(glob.glob(os.path.join(out, fam["sources"]))), tw, th)
    paths = find(fam["sources"])
    like_path = os.path.join(ASTRA, fam["like"])
    if not paths or not os.path.exists(like_path):
        return None
    like = load(like_path)
    paintings = [match(load(p), like) for p in paths]
    if fam["mode"] == "courses":
        versions = [c for p in paintings for c in courses(p, tw, th)]
        ring = course_ring(versions[0].copy())
        sides = "tb"       # along the log the tiles meet each other; around it a tile only meets itself
    else:
        versions = [q for p in paintings for q in quarters(p)]
        ring = calm_ring(paintings[0])
        sides = "lrtb"
    versions = [level(v, like) for v in versions]
    ring = level(ring, like)
    cols, rows, base, versions = fill_sheet(fam, versions)
    places = cols * rows
    tiles = []
    for v in versions:
        if fam["mode"] == "courses":
            # around the log every course keeps its own gap-to-gap picture; only the ends along the log are fitted
            tile, _ = fit(v, ring, sides="tb", band=BAND * th // T, fade=FADE * th // T)
            edge = 0.5 * (tile[:, 0] + tile[:, -1])
            for x in range(EDGE * 2):
                w = 1.0 - smoothstep(EDGE * 0.5, EDGE * 2.0, x)
                tile[:, x] = tile[:, x] * (1 - w) + edge * w
                tile[:, -1 - x] = tile[:, -1 - x] * (1 - w) + edge * w
            # the two ends must still be pure ring after that
            tile[:EDGE] = ring[:EDGE]
            tile[-EDGE:] = ring[-EDGE:]
        else:
            tile, _ = fit(v, ring, sides)
        tiles.append(tile)
    sheet = lay_out(tiles, cols, rows)
    nsheet = lay_out([normal_map(tile, fam["bump"], fam.get("slope", 1.0)) for tile in tiles], cols, rows)
    info = dict(albedo="tiles_%s_albedo.png" % fam["name"], normal="tiles_%s_normal.png" % fam["name"],
                cols=cols, rows=rows, count=places, versions=base, tile_px=[tw, th],
                cells=2 if fam["mode"] == "quad" else 1,
                sources=[os.path.relpath(p, ASTRA).replace(os.sep, "/") for p in paths])
    return info, sheet, nsheet, tiles, like


def fill_sheet(fam, versions):
    """Picks the sheet layout and fills spare places with mirrored copies (or repeats)."""
    cols, rows = next((g for g in GRIDS if g[0] * g[1] >= max(len(versions), fam["fill"])), GRIDS[-1])
    places = cols * rows
    if len(versions) > places:
        print("tiles_%s: %d versions were cut, but the largest sheet holds %d: the last %d are left out"
              % (fam["name"], len(versions), places, len(versions) - places))
    versions = versions[:places]
    base = len(versions)
    flips = fam.get("flips", "")
    i = 0
    while len(versions) < places:
        how = flips[(i // base) % len(flips)] if flips else None
        src = versions[i % base]
        versions.append(flipped(src, "v" if how == "v" else "u") if how else src)
        i += 1
    return cols, rows, base, versions


def lay_out(tiles, cols, rows):
    """The tiles side by side on one sheet. Tile 0 sits at the bottom left, like UV space."""
    th, tw = tiles[0].shape[:2]
    sheet = np.zeros((rows * th, cols * tw, 3), dtype=np.float32)
    for n, tile in enumerate(tiles):
        cx = n % cols
        cy = rows - 1 - n // cols
        sheet[cy * th:(cy + 1) * th, cx * tw:(cx + 1) * tw] = tile
    return sheet


def build_separate(fam, paths, tw, th):
    if not paths:
        return None
    cols, rows, base, tiles = fill_sheet(fam, [resize(load(p), tw, th) for p in paths])
    info = dict(albedo="tiles_%s_albedo.png" % fam["name"], normal=None, cols=cols, rows=rows, count=cols * rows,
                versions=base, tile_px=[tw, th], cells=1, sources=[os.path.basename(p) for p in paths])
    return info, lay_out(tiles, cols, rows), None, tiles, None


def border_fit(tiles):
    """How well any tile continues into any other: the jump across a shared border, compared with
    the jump between neighbouring pixel columns inside the tiles (1.0 = no different)."""
    inner = float(np.mean([np.abs(t[:, 1:] - t[:, :-1]).mean() for t in tiles]))
    inner_v = float(np.mean([np.abs(t[1:] - t[:-1]).mean() for t in tiles]))
    worst_h = max(float(np.abs(a[:, -1] - b[:, 0]).mean()) for a in tiles for b in tiles)
    worst_v = max(float(np.abs(a[-1] - b[0]).mean()) for a in tiles for b in tiles)
    return worst_h / max(inner, 1e-9), worst_v / max(inner_v, 1e-9)


def mosaic(tiles, cols, rows, seed, plain=None):
    """A stretch of tile cells laid out the way the materials lay them out (cell 0, 0 at the bottom left)."""
    th, tw = tiles[0].shape[:2]
    out = np.zeros((rows * th, cols * tw, 3), dtype=np.float32)
    for y in range(rows):
        for x in range(cols):
            t = plain if plain is not None else tiles[int(pick_version(x, y, seed, len(tiles)))]
            out[(rows - 1 - y) * th:(rows - y) * th, x * tw:(x + 1) * tw] = t
    return out


def build(out, check=None):
    """Writes every sheet and tilesets.json into out. Returns True when every border check passed."""
    os.makedirs(out, exist_ok=True)
    if check:
        os.makedirs(check, exist_ok=True)
    manifest = {}
    ok = True
    for fam in FAMILIES:
        built = build_family(fam, out)
        if built is None:
            print("skipped", fam["name"], "(no sources)")
            continue
        info, sheet, nsheet, tiles, like = built
        save(os.path.join(out, info["albedo"]), sheet)
        manifest[fam["name"]] = info
        if fam["mode"] == "separate":
            print("made tiles_%s: %d separate pictures (%d painted, %d repeated) in %dx%d" % (
                fam["name"], info["count"], info["versions"], info["count"] - info["versions"], info["cols"], info["rows"]))
            if check:
                save(os.path.join(check, "mosaic_%s.png" % fam["name"]), mosaic(tiles, 12, 6, 0))
            continue
        save(os.path.join(out, info["normal"]), nsheet)
        h, v = border_fit(tiles)
        means = np.array([t.reshape(-1, 3).mean(0) for t in tiles]) * 255
        drift = float(np.abs(means - like.reshape(-1, 3).mean(0) * 255).max())
        good = v < 1.6 and drift < 2.5 and (h < 1.6 or fam["mode"] == "courses")
        ok &= good
        print("made tiles_%s: %d versions (%d cut, %d mirrored or repeated) in %dx%d, border fit %.2f / %.2f, "
              "colour drift %.2f%s" % (fam["name"], info["count"], info["versions"], info["count"] - info["versions"],
                                      info["cols"], info["rows"], h, v, drift, "" if good else "  <-- CHECK"))
        if check:
            if fam["mode"] == "courses":
                # logs lie side by side in the check picture, three tiles end to end
                save(os.path.join(check, "mosaic_%s.png" % fam["name"]), mosaic(tiles, 8, 3, 0)[::2, ::2])
            else:
                save(os.path.join(check, "mosaic_%s.png" % fam["name"]), mosaic(tiles, 6, 4, 0)[::2, ::2])
            if fam["mode"] == "courses":
                save(os.path.join(check, "plain_%s.png" % fam["name"]), like[::2, ::2])
            else:
                rep = np.tile(like, (2, 3, 1))[: 2 * like.shape[0], : 3 * like.shape[1]]
                save(os.path.join(check, "plain_%s.png" % fam["name"]), rep[::2, ::2])
    with open(os.path.join(out, "tilesets.json"), "w") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
    print("wrote tilesets.json with", len(manifest), "sheets")
    return ok


def main():
    args = sys.argv[1:]
    check = None
    if "--check" in args:
        i = args.index("--check")
        check = args[i + 1]
        del args[i:i + 2]
    return 0 if build(args[0] if args else os.path.join(HERE, "textures"), check) else 1


if __name__ == "__main__":
    sys.exit(main())
