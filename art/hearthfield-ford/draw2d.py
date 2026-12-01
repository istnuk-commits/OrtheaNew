"""The flat pictures of the probe tools: the zone drawn over a plan render, the contact sheet of the probes
and the walk map. No Blender in here, so the system's python3 can run it too.

    python3 draw2d.py job.json      draws every picture listed in job.json (draw() sends work this way)

A picture is a size, a background and a list of drawing steps. The steps are plain lists, so they go to another
Python as JSON. draw() uses Pillow when this Python has it, else the system's python3 when that one has it, else
numpy alone (plainer: lines, shapes and a small block font).

Steps (pixels from the top left, colours [r, g, b] or [r, g, b, a] from 0 to 255):
    ["image", path, [x, y, w, h]]                         a PNG, scaled into that box
    ["line", [[x, y], ...], colour, width]                a line through the points
    ["poly", [[x, y], ...], outline, fill, width]         a closed shape; outline or fill may be null
    ["circle", [x, y], radius, outline, fill, width]
    ["text", [x, y], text, colour, size, background, anchor]
          anchor: where [x, y] is on the text, l/m/r across and t/m/b down ("lt" is the top left corner)
"""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))

# the fonts to look for, in order; the first one found is used
FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
         "/usr/share/fonts/opentype/inter/Inter-Bold.otf", "/Library/Fonts/Arial.ttf", "C:/Windows/Fonts/arialbd.ttf")


# ============================================================== where things go on a top-down picture
def top_down(cx, cy, mpp, w, h, ox=0.0, oy=0.0):
    """The pixel of a world point (x east, y north) in a top-down picture w x h pixels centred on (cx, cy),
    mpp metres to a pixel, north up; ox, oy move the picture within a larger one."""
    def to_px(x, y):
        return [ox + w / 2 + (x - cx) / mpp, oy + h / 2 - (y - cy) / mpp]
    return to_px


def label_step(mpp, least_px=60):
    """How many metres apart the grid's numbers go: 20, 50 or 100, as close as legible."""
    for step in (20, 50, 100, 200):
        if step / mpp >= least_px:
            return step
    return 500


def grid_steps(to_px, mpp, x_range, y_range, box, step=10.0, numbers=True, size=12):
    """A grid of lines every step metres over the world box x_range by y_range, with the metres written
    along the top and the left of the picture box (x, y, w, h) every label_step metres."""
    out = []
    bx, by, bw, bh = box
    every = label_step(mpp)
    x0 = math.floor(x_range[0] / step) * step
    y0 = math.floor(y_range[0] / step) * step
    x = x0
    while x <= x_range[1] + 1e-6:
        major = abs(x / every - round(x / every)) < 1e-6
        colour = [255, 255, 255, 120] if major else [255, 255, 255, 55]
        p0, p1 = to_px(x, y_range[0]), to_px(x, y_range[1])
        if bx - 1 <= p0[0] <= bx + bw + 1:
            out.append(["line", [p0, p1], colour, 1.4 if major else 1.0])
            if numbers and major:
                out.append(["text", [p0[0], by + 3], "%g" % x, [255, 255, 255], size, [0, 0, 0, 150], "mt"])
        x += step
    y = y0
    while y <= y_range[1] + 1e-6:
        major = abs(y / every - round(y / every)) < 1e-6
        colour = [255, 255, 255, 120] if major else [255, 255, 255, 55]
        p0, p1 = to_px(x_range[0], y), to_px(x_range[1], y)
        if by - 1 <= p0[1] <= by + bh + 1:
            out.append(["line", [p0, p1], colour, 1.4 if major else 1.0])
            if numbers and major:
                out.append(["text", [bx + 3, p0[1]], "%g" % y, [255, 255, 255], size, [0, 0, 0, 150], "lm"])
        y += step
    return out


def stroke(points, colour, width, under=(0, 0, 0, 200)):
    """A line with a dark edge, so it shows on white snow and on dark forest alike."""
    return [["line", points, list(under), width + 2.5], ["line", points, colour, width]]


def dashes(points, colour, width, on=8.0, off=6.0):
    """A dashed line through the points (dash and gap lengths in pixels)."""
    out = []
    period = on + off
    done = 0.0                      # how far along the whole line the segment starts
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
        length = math.hypot(x1 - x0, y1 - y0)
        t = 0.0
        while t < length:
            phase = (done + t) % period
            t1 = min(length, t + (on - phase if phase < on else period - phase))
            if phase < on:
                out.append(["line", [[x0 + (x1 - x0) * t / length, y0 + (y1 - y0) * t / length],
                                     [x0 + (x1 - x0) * t1 / length, y0 + (y1 - y0) * t1 / length]], colour, width])
            t = t1
        done += length
    return out


def offset_band(points, half):
    """The outline of a band half metres to either side of a polyline (world coordinates), as one closed shape."""
    left, right = [], []
    n = len(points)
    for i, (x, y) in enumerate(points):
        ax, ay = points[max(i - 1, 0)]
        bx, by = points[min(i + 1, n - 1)]
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length, dx / length
        left.append((x + nx * half, y + ny * half))
        right.append((x - nx * half, y - ny * half))
    # round the ends off: each cap runs from the left side round the end to the right side
    ends = []
    for (x, y), (ax, ay) in ((points[-1], points[-2]), (points[0], points[1])):
        ends.append([(x + half * math.cos(a), y + half * math.sin(a))
                     for a in [math.atan2(y - ay, x - ax) + math.radians(d) for d in range(90, -91, -30)]])
    return left + ends[0] + right[::-1] + ends[1]


def box_corners(pos, size, facing):
    """The corners of a reserved box: size is (across, along) its facing, facing in degrees clockwise from
    north; returns the corners and the middle of its front side."""
    f = math.radians(facing)
    fwd = (math.sin(f), math.cos(f))
    right = (math.cos(f), -math.sin(f))
    w, d = size[0] / 2.0, size[1] / 2.0
    pts = [(pos[0] + right[0] * sx * w + fwd[0] * sy * d, pos[1] + right[1] * sx * w + fwd[1] * sy * d)
           for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    front = (pos[0] + fwd[0] * d, pos[1] + fwd[1] * d)
    return pts, front


class Labels:
    """Names put down one after another, each in the first of a few places round its point where it covers no
    name already down and stays inside bounds (x0, y0, x1, y1), when given; the first place when none will do.
    keep_clear are boxes no name may cover either, such as a title. Their steps go after everything else, so no
    line crosses a name. The size of a name is guessed from its length (bold sans: at most 0.72 of the font
    size a letter)."""

    def __init__(self, bounds=None, keep_clear=()):
        self.bounds = bounds
        self.boxes = [tuple(b) for b in keep_clear]
        self.steps = []

    def fits(self, b):
        if self.bounds is not None:
            x0, y0, x1, y1 = self.bounds
            if b[0] < x0 or b[1] < y0 or b[2] > x1 or b[3] > y1:
                return False
        return all(b[2] <= o[0] or b[0] >= o[2] or b[3] <= o[1] or b[1] >= o[3] for o in self.boxes)

    @staticmethod
    def box(x, y, text, size, anchor):
        w, h = 0.72 * size * len(text) + 6.0, size + 6.0
        x0 = x if anchor[0] == "l" else (x - w if anchor[0] == "r" else x - w / 2.0)
        y0 = y - h if anchor[1] in "bsd" else (y if anchor[1] in "ta" else y - h / 2.0)
        return x0, y0, x0 + w, y0 + h

    def add(self, point, text, colour, size, back, tries=((0, 0, "lm"),)):
        """tries: (dx, dy, anchor) offsets from the point, in the order to try them."""
        chosen = None
        for dx, dy, anchor in tries:
            x, y = point[0] + dx, point[1] + dy
            b = self.box(x, y, text, size, anchor)
            if chosen is None:
                chosen = (x, y, anchor, b)
            if self.fits(b):
                chosen = (x, y, anchor, b)
                break
        x, y, anchor, b = chosen
        self.boxes.append(b)
        self.steps.append(["text", [x, y], text, colour, size, back, anchor])


def around(size, rings=3):
    """The places to try for a name beside a point: up right, down right, up left, down left, then the same a
    line further out, and so on."""
    out = []
    line = size + 6.0
    for k in range(rings):
        out += [(5, -4 - k * line, "lb"), (5, 4 + k * line, "lt"), (-5, -4 - k * line, "rb"), (-5, 4 + k * line, "rt")]
    return tuple(out)


def zone_steps(zone, to_px, mpp, detail=True, size=12, bounds=None, keep_clear=()):
    """The zone of zone.json drawn over a top-down picture: the zone square, the boundary, the gate, the road,
    the paths, the ford band, the reserved spots and the spawn. detail=False leaves out all names but the gate's
    and the spawn's (for small pictures such as the contact sheet's). The names keep inside bounds and off
    keep_clear where they can (see Labels)."""
    out = []
    names = Labels(bounds, keep_clear)
    px = lambda p: to_px(p[0], p[1])  # noqa: E731
    sq = zone.get("transform", {}).get("art_square")
    if sq:
        (x0, x1), (y0, y1) = sq["x"], sq["y"]
        out += dashes([px(p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))], [255, 255, 255, 200], 1.5)
    band = zone.get("ford_band")
    if band:
        shape = offset_band([tuple(p) for p in band], 3.0)
        out.append(["poly", [px(p) for p in shape], [0, 230, 255, 230], [0, 230, 255, 60], 1.5])
        out += stroke([px(p) for p in band], [0, 230, 255], 2.0)
        if detail:
            start = px(band[0])
            names.add([start[0] - 3.0 / mpp, start[1]], "ford band", [0, 230, 255], size, [0, 0, 0, 160],
                      ((0, 0, "rm"),))
    road = zone.get("road")
    if road:
        out += stroke([px(p) for p in road], [235, 135, 40], 3.0)
        if detail:
            mid = road[len(road) // 2]
            names.add(px(mid), "road", [235, 135, 40], size, [0, 0, 0, 160])
    for name, pts in sorted(zone.get("paths", {}).items()):
        out += stroke([px(p) for p in pts], [70, 230, 100], 2.2)
        if detail:
            mid = pts[len(pts) // 2]
            names.add(px(mid), name.split("_")[0], [70, 230, 100], size - 1, [0, 0, 0, 160])
    boundary = zone.get("boundary")
    if boundary:
        ring = [px(p) for p in boundary] + [px(boundary[0])]
        out += stroke(ring, [255, 215, 0], 2.6)
    gate = zone.get("gate")
    if gate:
        g = gate["pos"]
        half = gate.get("width", 10.0) / 2.0
        # the gate lies along the boundary edge nearest to it
        ux, uy = 1.0, 0.0
        if boundary:
            best = None
            for a, b in zip(boundary, boundary[1:] + boundary[:1]):
                d, _ = _seg_dist(g, a, b)
                if best is None or d < best[0]:
                    best = (d, a, b)
            _, a, b = best
            length = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
            ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        ends = [px((g[0] - ux * half, g[1] - uy * half)), px((g[0] + ux * half, g[1] + uy * half))]
        out += stroke(ends, [0, 235, 255], 6.0)
        # the name beside the gate's right-hand end, clear of anything drawn on the gate itself, or above it
        c = px(g)
        right, left = sorted(ends, key=lambda e: -e[0])
        rx, ry, lx, ly = right[0] - c[0], right[1] - c[1], left[0] - c[0], left[1] - c[1]
        line = size + 6.0
        tries = [(rx + 8, ry, "lm"), (lx - 8, ly, "rm")]
        for k in range(4):
            tries += [(rx + 4, ry - 8 - k * line, "lb"), (lx - 4, ly - 8 - k * line, "rb"),
                      (rx + 4, ry + 8 + k * line, "lt"), (lx - 4, ly + 8 + k * line, "rt")]
        names.add(c, "gate to " + gate.get("to", "?"), [0, 235, 255], size, [0, 0, 0, 170], tries)
    for spot in zone.get("reserved", []):
        kind = spot.get("kind")
        p = spot["pos"]
        colour = [255, 70, 210]
        if kind == "circle":
            c = px(p)
            out.append(["circle", c, spot["r"] / mpp, colour, colour[:3] + [45], 2.0])
        elif kind == "box":
            corners, front = box_corners(p, spot["size"], spot.get("facing", 0.0))
            out.append(["poly", [px(q) for q in corners], colour, colour[:3] + [45], 2.0])
            # a tick on the front side shows which way it faces
            out.append(["line", [px(p), px(front)], colour, 1.5])
        else:
            c = px(p)
            out.append(["circle", c, 3.5, [0, 0, 0], colour, 1.5])
    spawn = zone.get("spawn")
    if spawn:
        c = px(spawn["pos"])
        h = math.radians(spawn.get("heading", 0.0))
        tip = [c[0] + math.sin(h) * 22, c[1] - math.cos(h) * 22]
        out.append(["line", [c, tip], [0, 0, 0], 5.0])
        out.append(["line", [c, tip], [255, 60, 60], 3.0])
        out.append(["circle", c, 6.5, [0, 0, 0], [255, 255, 255], 2.0])
        names.add(c, "spawn", [255, 255, 255], size, [0, 0, 0, 170],
                  ((9, 4, "lt"), (9, -4, "lb"), (-9, 4, "rt"), (-9, -4, "rb")) + around(size)[4:])
    if detail:
        for spot in zone.get("reserved", []):
            names.add(px(spot["pos"]), spot["name"], [255, 150, 235], size - 1, [0, 0, 0, 150], around(size - 1))
    return out + names.steps


def _seg_dist(p, a, b):
    """Distance from p to the segment a-b, and how far along it (0..1) the nearest point lies."""
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    ll = dx * dx + dy * dy
    t = 0.0 if ll == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / ll))
    return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy), t


# ============================================================== drawing with Pillow
_FONT_PATH = []


def _font(size):
    from PIL import ImageFont
    if not _FONT_PATH:
        _FONT_PATH.append(next((f for f in FONTS if os.path.exists(f)), None))
    path = _FONT_PATH[0]
    size = max(6, int(round(size)))
    if path:
        return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _rgba(c):
    c = [int(round(v)) for v in c]
    return tuple(c) if len(c) == 4 else tuple(c) + (255,)


def _draw_pil(pic):
    from PIL import Image, ImageDraw
    w, h = pic["size"]
    canvas = Image.new("RGBA", (w, h), _rgba(pic.get("background", [24, 24, 28])))
    fonts = {}
    layer = [None]

    def target(colours):
        """Opaque steps draw straight onto the picture; see-through ones gather on a layer laid over it."""
        if all(c is None or len(c) < 4 or c[3] >= 255 for c in colours):
            flush()
            return ImageDraw.Draw(canvas)
        if layer[0] is None:
            layer[0] = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        return ImageDraw.Draw(layer[0])

    def flush():
        if layer[0] is not None:
            canvas.alpha_composite(layer[0])
            layer[0] = None

    for step in pic["steps"]:
        kind = step[0]
        if kind == "image":
            flush()
            _, path, (x, y, bw, bh) = step
            im = Image.open(path).convert("RGBA")
            if im.size != (int(bw), int(bh)):
                im = im.resize((int(bw), int(bh)), Image.LANCZOS)
            canvas.alpha_composite(im, (int(x), int(y)))
        elif kind == "line":
            _, pts, colour, width = step
            d = target([colour])
            pts = [tuple(p) for p in pts]
            d.line(pts, fill=_rgba(colour), width=max(1, int(round(width))), joint="curve")
            if width >= 3:
                r = width / 2.0 - 0.5
                for x, y in (pts[0], pts[-1]):
                    d.ellipse((x - r, y - r, x + r, y + r), fill=_rgba(colour))
        elif kind == "poly":
            _, pts, outline, fill, width = step
            d = target([outline, fill])
            pts = [tuple(p) for p in pts]
            if fill is not None:
                d.polygon(pts, fill=_rgba(fill))
            if outline is not None:
                d.line(pts + [pts[0]], fill=_rgba(outline), width=max(1, int(round(width))), joint="curve")
        elif kind == "circle":
            _, (x, y), r, outline, fill, width = step
            d = target([outline, fill])
            d.ellipse((x - r, y - r, x + r, y + r), fill=_rgba(fill) if fill is not None else None,
                      outline=_rgba(outline) if outline is not None else None, width=max(1, int(round(width))))
        elif kind == "text":
            _, (x, y), text, colour, size, background, anchor = step
            key = int(round(size))
            if key not in fonts:
                fonts[key] = _font(key)
            font = fonts[key]
            anchor = anchor if len(anchor) == 2 else "lt"
            if background is not None:
                d = target([background])
                x0, y0, x1, y1 = d.textbbox((x, y), text, font=font, anchor=anchor)
                d.rectangle((x0 - 3, y0 - 2, x1 + 3, y1 + 2), fill=_rgba(background))
            d = target([colour])
            d.text((x, y), text, fill=_rgba(colour), font=font, anchor=anchor)
    flush()
    canvas.convert("RGB").save(pic["out"])


# ============================================================== drawing with numpy alone
# a 5 x 7 block font: each glyph is seven rows of five bits, the top row first
_GLYPHS = {
    " ": "00000000000000", "0": "0e11131519110e", "1": "040c040404040e", "2": "0e11010204081f", "3": "1f02040201110e",
    "4": "02060a121f0202", "5": "1f101e0101110e", "6": "0608101e11110e", "7": "1f010204080808", "8": "0e11110e11110e",
    "9": "0e11110f01020c", "A": "0e11111f111111", "B": "1e11111e11111e", "C": "0e11101010110e", "D": "1c12111111121c",
    "E": "1f10101e10101f", "F": "1f10101e101010", "G": "0e11101713110f", "H": "1111111f111111", "I": "0e04040404040e",
    "J": "0702020202120c", "K": "11121418141211", "L": "1010101010101f", "M": "111b1515111111", "N": "11111915131111",
    "O": "0e11111111110e", "P": "1e11111e101010", "Q": "0e11111115120d", "R": "1e11111e141211", "S": "0f10100e01011e",
    "T": "1f040404040404", "U": "1111111111110e", "V": "11111111110a04", "W": "11111115151b11", "X": "11110a040a1111",
    "Y": "11110a04040404", "Z": "1f01020408101f", "-": "0000001f000000", ".": "0000000000000c", ",": "00000000000c08",
    ":": "000c0c000c0c00", "/": "01010204081010", "(": "02040808080402", ")": "08040202020408", "_": "0000000000001f",
    "%": "18190204081303", "+": "0004041f040400", "=": "00001f001f0000", ">": "08040201020408", "<": "02040810080402",
    "'": "0c040800000000", "!": "04040404000004", "?": "0e110102040004", "[": "0e08080808080e", "]": "0e02020202020e",
    "*": "00040a1f0a0400", "#": "0a0a1f0a1f0a0a", "x": "0000110a040a11",
}


def _glyph(ch):
    code = _GLYPHS.get(ch, _GLYPHS.get(ch.upper(), _GLYPHS["?"]))
    return [int(code[i:i + 2], 16) for i in range(0, 14, 2)]


class _NumpyCanvas:
    def __init__(self, w, h, background):
        import numpy as np
        self.np = np
        self.w, self.h = w, h
        self.px = np.empty((h, w, 3), np.float32)
        self.px[:] = np.array(background[:3], np.float32)

    def paint(self, x0, y0, mask, colour):
        """Lay colour over the pixels where mask (a float array whose top left is at x0, y0) is 1."""
        np = self.np
        h, w = mask.shape
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(self.w, x0 + w), min(self.h, y0 + h)
        if xa >= xb or ya >= yb:
            return
        m = mask[ya - y0:yb - y0, xa - x0:xb - x0][..., None]
        a = (colour[3] / 255.0 if len(colour) > 3 else 1.0) * m
        region = self.px[ya:yb, xa:xb]
        region[:] = region * (1 - a) + np.array(colour[:3], np.float32) * a

    def segment(self, p, q, colour, width):
        np = self.np
        r = max(0.6, width / 2.0)
        x0, y0 = int(math.floor(min(p[0], q[0]) - r - 1)), int(math.floor(min(p[1], q[1]) - r - 1))
        x1, y1 = int(math.ceil(max(p[0], q[0]) + r + 1)), int(math.ceil(max(p[1], q[1]) + r + 1))
        if x1 < 0 or y1 < 0 or x0 > self.w or y0 > self.h:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
        dx, dy = q[0] - p[0], q[1] - p[1]
        ll = dx * dx + dy * dy
        t = np.zeros_like(xx) if ll == 0 else np.clip(((xx - p[0]) * dx + (yy - p[1]) * dy) / ll, 0, 1)
        d = np.hypot(xx - p[0] - t * dx, yy - p[1] - t * dy)
        self.paint(x0, y0, np.clip(r + 0.5 - d, 0, 1), colour)

    def line(self, pts, colour, width):
        for p, q in zip(pts[:-1], pts[1:]):
            # long lines go in short pieces, so no piece covers a large box of pixels
            n = max(1, int(math.hypot(q[0] - p[0], q[1] - p[1]) // 64) + 1)
            for i in range(n):
                a = [p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n]
                b = [p[0] + (q[0] - p[0]) * (i + 1) / n, p[1] + (q[1] - p[1]) * (i + 1) / n]
                self.segment(a, b, colour, width)

    def poly(self, pts, outline, fill, width):
        np = self.np
        if fill is not None:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x0, y0 = max(0, int(min(xs))), max(0, int(min(ys)))
            x1, y1 = min(self.w, int(max(xs)) + 1), min(self.h, int(max(ys)) + 1)
            if x0 < x1 and y0 < y1:
                yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
                inside = np.zeros(xx.shape, bool)
                for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
                    if ay == by:
                        continue
                    crosses = ((ay > yy) != (by > yy)) & (xx < ax + (yy - ay) * (bx - ax) / (by - ay))
                    inside ^= crosses
                self.paint(x0, y0, inside.astype(np.float32), fill)
        if outline is not None:
            self.line(list(pts) + [pts[0]], outline, width)

    def circle(self, c, r, outline, fill, width):
        np = self.np
        x0, y0 = int(math.floor(c[0] - r - width - 1)), int(math.floor(c[1] - r - width - 1))
        x1, y1 = int(math.ceil(c[0] + r + width + 1)), int(math.ceil(c[1] + r + width + 1))
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
        d = np.hypot(xx - c[0], yy - c[1])
        if fill is not None:
            self.paint(x0, y0, np.clip(r + 0.5 - d, 0, 1), fill)
        if outline is not None:
            self.paint(x0, y0, np.clip(width / 2.0 + 0.5 - abs(d - r), 0, 1), outline)

    def text(self, xy, text, colour, size, background, anchor):
        np = self.np
        s = max(1, int(round(size / 8.0)))
        w, h = len(text) * 6 * s - s, 7 * s
        x, y = xy
        x -= {"l": 0, "m": w / 2.0, "r": w}.get(anchor[0], 0)
        y -= {"t": 0, "m": h / 2.0, "b": h}.get(anchor[1] if len(anchor) > 1 else "t", 0)
        x, y = int(round(x)), int(round(y))
        if background is not None:
            self.paint(x - 3, y - 2, np.ones((h + 4, w + 6), np.float32), background)
        mask = np.zeros((h, w), np.float32)
        for i, ch in enumerate(text):
            rows = _glyph(ch)
            for j, bits in enumerate(rows):
                for k in range(5):
                    if bits & (16 >> k):
                        mask[j * s:(j + 1) * s, i * 6 * s + k * s:i * 6 * s + (k + 1) * s] = 1.0
        self.paint(x, y, mask, colour)

    def image(self, path, box):
        np = self.np
        im = _load_png(path)
        x, y, w, h = [int(round(v)) for v in box]
        ys = np.clip((np.arange(h) + 0.5) * im.shape[0] / h, 0, im.shape[0] - 1).astype(int)
        xs = np.clip((np.arange(w) + 0.5) * im.shape[1] / w, 0, im.shape[1] - 1).astype(int)
        xa, ya, xb, yb = max(0, x), max(0, y), min(self.w, x + w), min(self.h, y + h)
        self.px[ya:yb, xa:xb] = im[ys][:, xs][ya - y:yb - y, xa - x:xb - x, :3]


def _load_png(path):
    """A PNG as an array of floats 0-255 (rows from the top), read with Blender's image loader: the numpy
    drawing only runs inside the Blender Python, where Pillow is missing."""
    import numpy as np
    import bpy
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    buf = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)
    return (buf.reshape(h, w, 4)[::-1] * 255.0).clip(0, 255)


def write_png(path, rgb):
    """Write an array (height x width x 3, 0-255) as an 8-bit PNG, with zlib alone."""
    import numpy as np
    a = np.ascontiguousarray(np.clip(rgb, 0, 255).astype(np.uint8))
    h, w = a.shape[:2]
    raw = b"".join(b"\x00" + a[i].tobytes() for i in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _draw_numpy(pic):
    w, h = pic["size"]
    cv = _NumpyCanvas(w, h, pic.get("background", [24, 24, 28]))
    for step in pic["steps"]:
        kind = step[0]
        if kind == "image":
            cv.image(step[1], step[2])
        elif kind == "line":
            cv.line([tuple(p) for p in step[1]], step[2], step[3])
        elif kind == "poly":
            cv.poly([tuple(p) for p in step[1]], step[2], step[3], step[4])
        elif kind == "circle":
            cv.circle(step[1], step[2], step[3], step[4], step[5])
        elif kind == "text":
            cv.text(step[1], step[2], step[3], step[4], step[5], step[6])
    write_png(pic["out"], cv.px)


# ============================================================== choosing how to draw
def _has_pillow():
    try:
        import PIL.Image  # noqa: F401
        import PIL.ImageDraw  # noqa: F401
        return True
    except Exception:
        return False


def _other_python():
    """A python3 other than this one that has Pillow, or None."""
    me = os.path.realpath(sys.executable)
    for cand in (shutil.which("python3"), "/usr/bin/python3", "/usr/local/bin/python3"):
        if not cand or not os.path.exists(cand) or os.path.realpath(cand) == me:
            continue
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        try:
            r = subprocess.run([cand, "-c", "import PIL.Image, PIL.ImageDraw"], env=env, capture_output=True, timeout=60)
        except Exception:
            continue
        if r.returncode == 0:
            return cand
    return None


def draw(pictures, work_dir):
    """Draw the pictures (dicts with size, background, steps and out). Returns how they were drawn."""
    if not pictures:
        return "nothing"
    if _has_pillow():
        for pic in pictures:
            _draw_pil(pic)
        return "pillow"
    other = _other_python()
    if other:
        job = os.path.join(work_dir, "draw_job.json")
        with open(job, "w") as fh:
            json.dump(pictures, fh)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        r = subprocess.run([other, os.path.join(HERE, "draw2d.py"), job], env=env, capture_output=True, text=True)
        if r.returncode == 0:
            os.remove(job)
            return "pillow in " + other
        print("drawing with %s failed, drawing with numpy instead:\n%s" % (other, r.stderr[-2000:]))
    for pic in pictures:
        _draw_numpy(pic)
    return "numpy"


if __name__ == "__main__":
    with open(sys.argv[1]) as fh:
        for picture in json.load(fh):
            _draw_pil(picture)
