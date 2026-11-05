"""Minimal PNG decode/encode for the probe's V2-off group (2x nearest-neighbour upscaling).

Standard library only (Python 3.9+). Supports what the kit meets: non-interlaced PNGs with bit
depth 8 or 16 and any colour type (grey, RGB, palette, grey+alpha, RGBA). The published Murdoku
screenshots and resvg frames are 8-bit RGBA. Upscaling works on the unfiltered scanlines, so pixels
are copied byte for byte: no colour conversion, and PLTE / tRNS / colour-space chunks are kept.
The output is written with filter type 0 and zlib level 6, so it is deterministic.
"""

from __future__ import annotations

import struct
import zlib

SIGNATURE = b"\x89PNG\r\n\x1a\n"
CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
# Ancillary chunks that change how pixel values are shown; kept in the upscaled copy.
KEEP = (b"PLTE", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"iCCP", b"sBIT")


class PngError(ValueError):
    pass


def chunks(data: bytes):
    """[(type, payload)] of a PNG, checking the signature and every CRC."""
    if data[:8] != SIGNATURE:
        raise PngError("not a PNG (bad signature)")
    out, pos = [], 8
    while pos < len(data):
        if pos + 8 > len(data):
            raise PngError("truncated chunk header")
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        crc = data[pos + 8 + length:pos + 12 + length]
        if len(payload) != length or len(crc) != 4:
            raise PngError(f"truncated {kind!r} chunk")
        if struct.unpack(">I", crc)[0] != zlib.crc32(kind + payload) & 0xFFFFFFFF:
            raise PngError(f"bad CRC in {kind!r} chunk")
        out.append((kind, payload))
        pos += 12 + length
        if kind == b"IEND":
            break
    if not out or out[0][0] != b"IHDR" or out[-1][0] != b"IEND":
        raise PngError("PNG without IHDR first and IEND last")
    return out


def _header(payload):
    width, height, depth, ctype, compression, filtering, interlace = struct.unpack(">IIBBBBB", payload)
    if ctype not in CHANNELS:
        raise PngError(f"unknown colour type {ctype}")
    if depth not in (8, 16) or (ctype == 3 and depth != 8):
        raise PngError(f"bit depth {depth} is not supported (8 or 16 only)")
    if compression or filtering:
        raise PngError("unknown compression or filter method")
    if interlace:
        raise PngError("interlaced PNGs are not supported")
    return width, height, depth, ctype


def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def unfilter(raw: bytes, height: int, stride: int, bpp: int) -> bytearray:
    """The unfiltered scanlines (height * stride bytes) of decompressed IDAT data."""
    if len(raw) != height * (stride + 1):
        raise PngError(f"image data is {len(raw)} bytes, expected {height * (stride + 1)}")
    out = bytearray(height * stride)
    prev = bytearray(stride)
    pos = 0
    for y in range(height):
        kind = raw[pos]
        line = bytearray(raw[pos + 1:pos + 1 + stride])
        pos += 1 + stride
        if kind == 0:
            pass
        elif kind == 1:
            for x in range(bpp, stride):
                line[x] = (line[x] + line[x - bpp]) & 0xFF
        elif kind == 2:
            line = bytearray((u + p) & 0xFF for u, p in zip(line, prev))
        elif kind == 3:
            for x in range(stride):
                left = line[x - bpp] if x >= bpp else 0
                line[x] = (line[x] + ((left + prev[x]) >> 1)) & 0xFF
        elif kind == 4:
            for x in range(stride):
                left = line[x - bpp] if x >= bpp else 0
                corner = prev[x - bpp] if x >= bpp else 0
                line[x] = (line[x] + _paeth(left, prev[x], corner)) & 0xFF
        else:
            raise PngError(f"unknown filter type {kind} in row {y}")
        out[y * stride:(y + 1) * stride] = line
        prev = line
    return out


def decode(data: bytes):
    """(width, height, bit depth, colour type, unfiltered pixel bytes, kept ancillary chunks)."""
    parts = chunks(data)
    width, height, depth, ctype = _header(parts[0][1])
    bpp = CHANNELS[ctype] * depth // 8
    idat = b"".join(payload for kind, payload in parts if kind == b"IDAT")
    try:
        raw = zlib.decompress(idat)
    except zlib.error as exc:
        raise PngError(f"bad image data: {exc}") from exc
    pixels = unfilter(raw, height, width * bpp, bpp)
    kept = [(kind, payload) for kind, payload in parts if kind in KEEP]
    return width, height, depth, ctype, pixels, kept


def _chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)


def encode(width, height, depth, ctype, pixels, kept=(), level=6) -> bytes:
    bpp = CHANNELS[ctype] * depth // 8
    stride = width * bpp
    if len(pixels) != height * stride:
        raise PngError("pixel data does not match the size")
    body = b"".join(b"\x00" + bytes(pixels[y * stride:(y + 1) * stride]) for y in range(height))
    header = struct.pack(">IIBBBBB", width, height, depth, ctype, 0, 0, 0)
    out = [SIGNATURE, _chunk(b"IHDR", header)]
    out += [_chunk(kind, payload) for kind, payload in kept]
    out += [_chunk(b"IDAT", zlib.compress(body, level)), _chunk(b"IEND", b"")]
    return b"".join(out)


def upscale_nearest(data: bytes, factor: int = 2) -> bytes:
    """The PNG scaled by an integer factor, each pixel repeated factor x factor times."""
    if not isinstance(factor, int) or factor < 1:
        raise PngError("factor must be a positive integer")
    width, height, depth, ctype, pixels, kept = decode(data)
    bpp = CHANNELS[ctype] * depth // 8
    stride = width * bpp
    out = bytearray()
    for y in range(height):
        row = pixels[y * stride:(y + 1) * stride]
        wide = b"".join(bytes(row[x:x + bpp]) * factor for x in range(0, stride, bpp))
        out += wide * factor
    return encode(width * factor, height * factor, depth, ctype, out, kept)


def size(data: bytes):
    """(width, height) from IHDR."""
    parts = chunks(data)
    return _header(parts[0][1])[:2]
