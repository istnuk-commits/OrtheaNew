"""Reads the uncompressed OpenEXR files that the scripts here render (Blender multilayer, one part per pass):

    passes = exr.read(path)     # {"<part>.<channel>": 2D float32 array, rows from the top}

Only what Blender writes with exr_codec NONE is supported: scanlines, no compression, half or float channels.
"""
import struct
import numpy as np


def _header(data, pos):
    attrs = {}
    while data[pos] != 0:
        end = data.index(b"\0", pos); name = data[pos:end].decode(); pos = end + 1
        end = data.index(b"\0", pos); kind = data[pos:end].decode(); pos = end + 1
        size = struct.unpack_from("<i", data, pos)[0]; pos += 4
        attrs[name] = (kind, data[pos:pos + size]); pos += size
    return attrs, pos + 1


def _channels(raw):
    chans, p = [], 0
    while raw[p] != 0:
        end = raw.index(b"\0", p); cname = raw[p:end].decode(); p = end + 1
        ptype = struct.unpack_from("<i", raw, p)[0]; p += 16
        chans.append((cname, ptype))
    return chans


def read(path):
    data = open(path, "rb").read()
    magic, ver = struct.unpack_from("<iI", data, 0)
    assert magic == 20000630, "not an EXR"
    multi = bool(ver & 0x1000)
    pos = 8
    headers = []
    while True:
        attrs, pos = _header(data, pos)
        headers.append(attrs)
        if not multi or data[pos] == 0:
            break
    if multi:
        pos += 1
    out = {}
    tables = []
    for attrs in headers:
        x0, y0, x1, y1 = struct.unpack("<4i", attrs["dataWindow"][1])
        n = struct.unpack("<i", attrs["chunkCount"][1])[0] if "chunkCount" in attrs else (y1 - y0 + 1)
        tables.append(np.frombuffer(data, "<u8", n, pos)); pos += 8 * n
    sizes = {0: 4, 1: 2, 2: 4}
    types = {0: "<u4", 1: "<f2", 2: "<f4"}
    for part, (attrs, table) in enumerate(zip(headers, tables)):
        assert attrs["compression"][1][0] == 0, "compressed EXR; write with codec NONE"
        x0, y0, x1, y1 = struct.unpack("<4i", attrs["dataWindow"][1])
        w, h = x1 - x0 + 1, y1 - y0 + 1
        prefix = attrs["name"][1].decode().rstrip("\0") + "." if "name" in attrs else ""
        chans = _channels(attrs["channels"][1])
        arrs = {c: np.zeros((h, w), np.float32) for c, _ in chans}
        for off in table:
            q = int(off)
            if multi:
                q += 4
            y, nbytes = struct.unpack_from("<2i", data, q); q += 8
            for c, t in chans:
                arrs[c][y - y0] = np.frombuffer(data, types[t], w, q).astype(np.float32)
                q += w * sizes[t]
        for c, a in arrs.items():
            out[prefix + c] = a
    return out
