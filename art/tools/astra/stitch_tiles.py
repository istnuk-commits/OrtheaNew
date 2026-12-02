"""Stitch screen captures of an image back together.

usage: python3 -I stitch_tiles.py out.png W H K tiles_dir sx,sy,file [sx,sy,file ...]

Each capture shows the image region whose top-left corner is (sx, sy); one captured pixel is K image pixels
(K = 1.0 when the overlay canvas has the screenshot frame's size). Magenta pixels (outside the image) are
dropped and overlaps are feathered. The overlap report shows the mean squared difference of every overlapping
pair: under about 60 is normal, hundreds or more mean a stale or misplaced tile that must be taken again.
"""
import os, sys
import numpy as np
from PIL import Image

out, W, H, K, tiles_dir = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
acc = np.zeros((H, W, 3)); wsum = np.zeros((H, W, 1))
tiles = []
for spec in sys.argv[6:]:
    sx, sy, name = spec.split(',', 2); sx, sy = int(sx), int(sy)
    im = Image.open(os.path.join(tiles_dir, name)).convert('RGB')
    w, h = round(im.width / K), round(im.height / K)
    t = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(float)
    mag = (t[..., 0] > 200) & (t[..., 1] < 60) & (t[..., 2] > 200)
    w = min(w, W - sx); h = min(h, H - sy); t = t[:h, :w]; mag = mag[:h, :w]
    yy = np.minimum(np.arange(h) + 1, h - np.arange(h))[:, None]; xx = np.minimum(np.arange(w) + 1, w - np.arange(w))[None, :]
    wt = np.minimum(np.minimum(yy, xx), 24).astype(float)[..., None] * (~mag)[..., None]
    tiles.append((sx, sy, t))
    acc[sy:sy + h, sx:sx + w] += t * wt; wsum[sy:sy + h, sx:sx + w] += wt
worst = 0.0
for i in range(len(tiles)):
    for j in range(i + 1, len(tiles)):
        ax, ay, A = tiles[i]; bx, by, B = tiles[j]
        x0, y0 = max(ax, bx), max(ay, by); x1 = min(ax + A.shape[1], bx + B.shape[1]); y1 = min(ay + A.shape[0], by + B.shape[0])
        if x1 - x0 > 20 and y1 - y0 > 20:
            mse = float(np.mean((A[y0 - ay:y1 - ay, x0 - ax:x1 - ax] - B[y0 - by:y1 - by, x0 - bx:x1 - bx]) ** 2))
            worst = max(worst, mse)
            print(f'overlap {ax},{ay} x {bx},{by}: {x1 - x0}x{y1 - y0} mse {mse:.1f}')
print('uncovered px', int((wsum[..., 0] == 0).sum()), '| worst overlap mse', round(worst, 1), '(check the tiles if over 100)')
res = np.where(wsum > 0, acc / np.maximum(wsum, 1e-6), 0).clip(0, 255).astype(np.uint8)
Image.fromarray(res).save(out); print('->', out, res.shape)
