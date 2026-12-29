"""Image loading for necromantic-resonator (standard library only).

Supported inputs:
  * PNG  - non-interlaced and Adam7 interlaced; grayscale, RGB, palette,
           grayscale+alpha, RGBA; bit depths 1/2/4/8/16.
  * PNM  - PBM/PGM/PPM, ASCII (P1-P3) and binary (P4-P6), plus 16-bit binary.
  * BMP  - uncompressed 1/4/8/24/32-bit, BI_RGB, top-down or bottom-up.

JPEG and HEIC are detected and rejected with a conversion hint, because the
standard library has no decoder for them.

The loader returns a GrayImage: 8-bit grayscale pixels, already downscaled so
the longest side is at most ``max_side`` (box-averaged), which keeps tracing
fast on slow devices such as iSH.
"""

import struct
import zlib

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

CONVERT_HINT = (
    "Convert it to PNG first. On iPhone: open the Shortcuts app, make a shortcut "
    "with 'Select Photos' -> 'Convert Image' (format: PNG) -> 'Save File', run it, "
    "then copy the PNG into iSH."
)


class ImageError(Exception):
    """Raised when an image cannot be read or is an unsupported format."""


class GrayImage(object):
    """8-bit grayscale image stored row-major in a bytearray."""

    __slots__ = ("width", "height", "pixels")

    def __init__(self, width, height, pixels):
        if width <= 0 or height <= 0:
            raise ImageError("image has zero size")
        if len(pixels) != width * height:
            raise ImageError("pixel buffer size does not match dimensions")
        self.width = width
        self.height = height
        self.pixels = pixels if isinstance(pixels, bytearray) else bytearray(pixels)

    def get(self, x, y):
        return self.pixels[y * self.width + x]


class _BoxDownscaler(object):
    """Accumulates source rows into a smaller grid by box averaging."""

    def __init__(self, width, height, max_side):
        self.width = width
        self.height = height
        longest = max(width, height)
        if max_side and longest > max_side:
            self.out_w = max(1, int(round(width * max_side / float(longest))))
            self.out_h = max(1, int(round(height * max_side / float(longest))))
        else:
            self.out_w = width
            self.out_h = height
        self.sums = [0] * (self.out_w * self.out_h)
        self.counts = [0] * (self.out_w * self.out_h)
        self.xmap = [min(self.out_w - 1, x * self.out_w // width) for x in range(width)]
        self.covered = None

    def add_row(self, y, row, xs=None):
        """Add a full source row, or only the columns listed in xs."""
        oy = min(self.out_h - 1, y * self.out_h // self.height)
        base = oy * self.out_w
        sums = self.sums
        counts = self.counts
        xmap = self.xmap
        if xs is None:
            for x in range(self.width):
                i = base + xmap[x]
                sums[i] += row[x]
                counts[i] += 1
        else:
            for x in xs:
                i = base + xmap[x]
                sums[i] += row[x]
                counts[i] += 1

    def finish(self):
        out = bytearray(self.out_w * self.out_h)
        for i, c in enumerate(self.counts):
            out[i] = (self.sums[i] + c // 2) // c if c else 0
        return GrayImage(self.out_w, self.out_h, out)


def _luma(r, g, b):
    # Integer Rec. 601 luma.
    return (r * 299 + g * 587 + b * 114 + 500) // 1000


def detect_format(data):
    if data.startswith(PNG_SIGNATURE):
        return "png"
    if data[:2] == b"BM":
        return "bmp"
    if len(data) >= 2 and data[0:1] == b"P" and data[1:2] in b"123456":
        return "pnm"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"heim", b"heis"):
            return "heic"
        return "isobmff"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:3] == b"GIF":
        return "gif"
    return "unknown"


def load_image(path, max_side=192):
    """Load an image file as a downscaled GrayImage."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        raise ImageError("cannot read %s: %s" % (path, exc))
    fmt = detect_format(data)
    if fmt == "png":
        return decode_png(data, max_side)
    if fmt == "bmp":
        return decode_bmp(data, max_side)
    if fmt == "pnm":
        return decode_pnm(data, max_side)
    if fmt in ("jpeg", "heic", "tiff", "webp", "gif", "isobmff"):
        label = {"jpeg": "JPEG", "heic": "HEIC/HEIF", "tiff": "TIFF", "webp": "WebP",
                 "gif": "GIF", "isobmff": "HEIF/AVIF"}[fmt]
        raise ImageError("%s images are not supported (no stdlib decoder). %s" % (label, CONVERT_HINT))
    raise ImageError("unrecognised image format. Supported: PNG, PNM (PBM/PGM/PPM), BMP. " + CONVERT_HINT)


# --------------------------------------------------------------------------
# PNG
# --------------------------------------------------------------------------

_PNG_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
          (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))


def _paeth(a, b, c):
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter(raw, pos, height, bpp, stride):
    """Reverse PNG scanline filters. Returns (rows as bytearrays, new pos)."""
    rows = []
    prev = bytearray(stride)
    for _ in range(height):
        if pos >= len(raw):
            raise ImageError("PNG pixel data is truncated")
        ftype = raw[pos]
        pos += 1
        line = bytearray(raw[pos:pos + stride])
        if len(line) < stride:
            raise ImageError("PNG pixel data is truncated")
        pos += stride
        if ftype == 0:
            pass
        elif ftype == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                ul = prev[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + _paeth(left, prev[i], ul)) & 0xFF
        else:
            raise ImageError("PNG uses unknown filter type %d" % ftype)
        rows.append(line)
        prev = line
    return rows, pos


def _palette_gray(index, palette, trns):
    if palette is None or index * 3 + 2 >= len(palette):
        raise ImageError("PNG palette index out of range")
    g = _luma(palette[index * 3], palette[index * 3 + 1], palette[index * 3 + 2])
    if trns is not None and index < len(trns):
        a = trns[index]
        g = (g * a + 255 * (255 - a)) // 255
    return g


def _png_row_to_gray(line, width, depth, ctype, channels, palette, trns):
    """Convert one unfiltered PNG scanline to a list of grayscale values.

    Transparent pixels are composited over white.
    """
    out = [0] * width
    if depth == 16:
        step = channels * 2
        if ctype == 0:
            for x in range(width):
                out[x] = line[x * 2]
        elif ctype == 4:
            for x in range(width):
                g = line[x * step]
                a = line[x * step + 2]
                out[x] = (g * a + 255 * (255 - a)) // 255
        elif ctype == 2:
            for x in range(width):
                i = x * step
                out[x] = _luma(line[i], line[i + 2], line[i + 4])
        elif ctype == 6:
            for x in range(width):
                i = x * step
                g = _luma(line[i], line[i + 2], line[i + 4])
                a = line[i + 6]
                out[x] = (g * a + 255 * (255 - a)) // 255
        return out
    if depth < 8:
        mask = (1 << depth) - 1
        per_byte = 8 // depth
        for x in range(width):
            byte = line[x // per_byte]
            shift = 8 - depth * (x % per_byte + 1)
            v = (byte >> shift) & mask
            if ctype == 3:
                out[x] = _palette_gray(v, palette, trns)
            else:
                out[x] = v * 255 // mask
        return out
    if ctype == 0:
        return list(line[:width])
    if ctype == 3:
        for x in range(width):
            out[x] = _palette_gray(line[x], palette, trns)
        return out
    if ctype == 4:
        for x in range(width):
            g = line[x * 2]
            a = line[x * 2 + 1]
            out[x] = (g * a + 255 * (255 - a)) // 255
        return out
    if ctype == 2:
        for x in range(width):
            i = x * 3
            out[x] = _luma(line[i], line[i + 1], line[i + 2])
        return out
    if ctype == 6:
        for x in range(width):
            i = x * 4
            g = _luma(line[i], line[i + 1], line[i + 2])
            a = line[i + 3]
            out[x] = (g * a + 255 * (255 - a)) // 255
        return out
    raise ImageError("unsupported PNG colour type %d" % ctype)


def decode_png(data, max_side=192):
    if not data.startswith(PNG_SIGNATURE):
        raise ImageError("not a PNG file")
    pos = 8
    width = height = depth = ctype = interlace = None
    palette = None
    trns = None
    idat = []
    n = len(data)
    while pos + 8 <= n:
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        if len(body) < length:
            raise ImageError("PNG chunk is truncated")
        pos += 12 + length
        if ctag == b"IHDR":
            if length != 13:
                raise ImageError("bad PNG IHDR")
            width, height, depth, ctype, comp, filt, interlace = struct.unpack(">IIBBBBB", body)
            if comp != 0 or filt != 0:
                raise ImageError("unsupported PNG compression/filter method")
        elif ctag == b"PLTE":
            palette = body
        elif ctag == b"tRNS":
            trns = body
        elif ctag == b"IDAT":
            idat.append(body)
        elif ctag == b"IEND":
            break
    if width is None:
        raise ImageError("PNG has no IHDR chunk")
    if width == 0 or height == 0:
        raise ImageError("PNG has zero size")
    if width * height > 80_000_000:
        raise ImageError("PNG is too large to decode safely (%dx%d)" % (width, height))
    if ctype not in _PNG_CHANNELS:
        raise ImageError("unsupported PNG colour type %d" % ctype)
    if depth not in (1, 2, 4, 8, 16):
        raise ImageError("unsupported PNG bit depth %d" % depth)
    if ctype in (2, 4, 6) and depth < 8:
        raise ImageError("invalid PNG bit depth for colour type")
    if ctype == 3 and depth == 16:
        raise ImageError("invalid PNG palette bit depth")
    if ctype == 3 and palette is None:
        raise ImageError("PNG palette image has no PLTE chunk")
    channels = _PNG_CHANNELS[ctype]
    try:
        raw = zlib.decompress(b"".join(idat))
    except zlib.error as exc:
        raise ImageError("PNG decompression failed: %s" % exc)

    ds = _BoxDownscaler(width, height, max_side)
    bits_per_pixel = channels * depth
    bpp = max(1, bits_per_pixel // 8)

    if interlace == 0:
        stride = (width * bits_per_pixel + 7) // 8
        rows, _ = _unfilter(raw, 0, height, bpp, stride)
        for y, line in enumerate(rows):
            ds.add_row(y, _png_row_to_gray(line, width, depth, ctype, channels, palette, trns))
    elif interlace == 1:
        pos = 0
        for (x0, y0, dx, dy) in _ADAM7:
            pw = (width - x0 + dx - 1) // dx if width > x0 else 0
            ph = (height - y0 + dy - 1) // dy if height > y0 else 0
            if pw == 0 or ph == 0:
                continue
            stride = (pw * bits_per_pixel + 7) // 8
            rows, pos = _unfilter(raw, pos, ph, bpp, stride)
            xs = [x0 + i * dx for i in range(pw)]
            for j, line in enumerate(rows):
                gray = _png_row_to_gray(line, pw, depth, ctype, channels, palette, trns)
                full = [0] * width
                for i, g in enumerate(gray):
                    full[x0 + i * dx] = g
                ds.add_row(y0 + j * dy, full, xs)
    else:
        raise ImageError("unknown PNG interlace method %d" % interlace)
    return ds.finish()


# --------------------------------------------------------------------------
# PNM
# --------------------------------------------------------------------------

def _pnm_tokens(data, start, count):
    tokens = []
    i = start
    n = len(data)
    while len(tokens) < count:
        while i < n and data[i:i + 1].isspace():
            i += 1
        if i < n and data[i:i + 1] == b"#":
            while i < n and data[i:i + 1] not in b"\r\n":
                i += 1
            continue
        j = i
        while j < n and not data[j:j + 1].isspace() and data[j:j + 1] != b"#":
            j += 1
        if j == i:
            raise ImageError("PNM header is truncated")
        tokens.append(data[i:j])
        i = j
    return tokens, i


def decode_pnm(data, max_side=192):
    magic = data[:2]
    if magic not in (b"P1", b"P2", b"P3", b"P4", b"P5", b"P6"):
        raise ImageError("not a PNM file")
    need = 2 if magic in (b"P1", b"P4") else 3
    tokens, pos = _pnm_tokens(data, 2, need)
    try:
        width = int(tokens[0])
        height = int(tokens[1])
        maxval = int(tokens[2]) if need == 3 else 1
    except ValueError:
        raise ImageError("bad PNM header")
    if width <= 0 or height <= 0 or maxval <= 0 or maxval > 65535:
        raise ImageError("bad PNM dimensions or maxval")
    if width * height > 80_000_000:
        raise ImageError("PNM is too large to decode safely")
    ds = _BoxDownscaler(width, height, max_side)

    if magic in (b"P1", b"P2", b"P3"):
        # Strip comments from the body before splitting.
        body_lines = []
        for ln in data[pos:].split(b"\n"):
            h = ln.find(b"#")
            body_lines.append(ln if h < 0 else ln[:h])
        vals = b" ".join(body_lines).split()
        per_px = 3 if magic == b"P3" else 1
        if len(vals) < width * height * per_px:
            raise ImageError("PNM pixel data is truncated")
        k = 0
        for y in range(height):
            row = [0] * width
            for x in range(width):
                if magic == b"P3":
                    r, g, b = int(vals[k]), int(vals[k + 1]), int(vals[k + 2])
                    row[x] = _luma(r, g, b) * 255 // maxval
                elif magic == b"P1":
                    row[x] = 0 if int(vals[k]) else 255
                else:
                    row[x] = int(vals[k]) * 255 // maxval
                k += per_px
            ds.add_row(y, row)
        return ds.finish()

    pos += 1  # single whitespace byte after header
    raster = data[pos:]
    if magic == b"P4":
        stride = (width + 7) // 8
        if len(raster) < stride * height:
            raise ImageError("PBM pixel data is truncated")
        for y in range(height):
            line = raster[y * stride:(y + 1) * stride]
            row = [0] * width
            for x in range(width):
                bit = (line[x >> 3] >> (7 - (x & 7))) & 1
                row[x] = 0 if bit else 255
            ds.add_row(y, row)
        return ds.finish()

    sample_bytes = 2 if maxval > 255 else 1
    per_px = 3 if magic == b"P6" else 1
    stride = width * per_px * sample_bytes
    if len(raster) < stride * height:
        raise ImageError("PNM pixel data is truncated")
    for y in range(height):
        line = raster[y * stride:(y + 1) * stride]
        row = [0] * width
        for x in range(width):
            i = x * per_px * sample_bytes
            if per_px == 1:
                v = line[i] if sample_bytes == 1 else (line[i] << 8 | line[i + 1])
                row[x] = min(255, v * 255 // maxval)
            else:
                if sample_bytes == 1:
                    r, g, b = line[i], line[i + 1], line[i + 2]
                else:
                    r = line[i] << 8 | line[i + 1]
                    g = line[i + 2] << 8 | line[i + 3]
                    b = line[i + 4] << 8 | line[i + 5]
                row[x] = min(255, _luma(r, g, b) * 255 // maxval)
        ds.add_row(y, row)
    return ds.finish()


# --------------------------------------------------------------------------
# BMP
# --------------------------------------------------------------------------

def decode_bmp(data, max_side=192):
    if data[:2] != b"BM" or len(data) < 54:
        raise ImageError("not a BMP file")
    pixel_offset = struct.unpack("<I", data[10:14])[0]
    dib_size = struct.unpack("<I", data[14:18])[0]
    if dib_size < 40:
        raise ImageError("old-style BMP (OS/2 core header) is not supported; save as PNG")
    width, height = struct.unpack("<ii", data[18:26])
    bpp = struct.unpack("<H", data[28:30])[0]
    compression = struct.unpack("<I", data[30:34])[0]
    top_down = height < 0
    height = abs(height)
    if width <= 0 or height <= 0:
        raise ImageError("bad BMP dimensions")
    if compression == 3 and bpp in (16, 32):
        pass  # BI_BITFIELDS: assume the usual 5-6-5 / BGRA layout
    elif compression != 0:
        raise ImageError("compressed BMP is not supported; save as PNG")
    if bpp not in (1, 4, 8, 16, 24, 32):
        raise ImageError("unsupported BMP bit depth %d" % bpp)
    palette = []
    if bpp <= 8:
        pal_start = 14 + dib_size
        count = (pixel_offset - pal_start) // 4
        for i in range(max(0, count)):
            b, g, r = data[pal_start + i * 4: pal_start + i * 4 + 3]
            palette.append(_luma(r, g, b))
    stride = ((width * bpp + 31) // 32) * 4
    if len(data) < pixel_offset + stride * height:
        raise ImageError("BMP pixel data is truncated")
    ds = _BoxDownscaler(width, height, max_side)
    for y in range(height):
        src_y = y if top_down else height - 1 - y
        line = data[pixel_offset + src_y * stride: pixel_offset + (src_y + 1) * stride]
        row = [0] * width
        if bpp == 24:
            for x in range(width):
                i = x * 3
                row[x] = _luma(line[i + 2], line[i + 1], line[i])
        elif bpp == 32:
            for x in range(width):
                i = x * 4
                row[x] = _luma(line[i + 2], line[i + 1], line[i])
        elif bpp == 16:
            for x in range(width):
                v = line[x * 2] | (line[x * 2 + 1] << 8)
                r = ((v >> 11) & 31) * 255 // 31
                g = ((v >> 5) & 63) * 255 // 63
                b = (v & 31) * 255 // 31
                row[x] = _luma(r, g, b)
        elif bpp == 8:
            for x in range(width):
                idx = line[x]
                row[x] = palette[idx] if idx < len(palette) else 0
        elif bpp == 4:
            for x in range(width):
                byte = line[x >> 1]
                idx = (byte >> 4) if (x & 1) == 0 else (byte & 0x0F)
                row[x] = palette[idx] if idx < len(palette) else 0
        else:
            for x in range(width):
                bit = (line[x >> 3] >> (7 - (x & 7))) & 1
                row[x] = palette[bit] if bit < len(palette) else (255 if bit else 0)
        ds.add_row(y, row)
    return ds.finish()


# --------------------------------------------------------------------------
# Writers used by tests and previews
# --------------------------------------------------------------------------

def write_pgm(path, img):
    with open(path, "wb") as fh:
        fh.write(b"P5\n%d %d\n255\n" % (img.width, img.height))
        fh.write(bytes(img.pixels))


def encode_png_gray(img):
    """Encode a GrayImage as an 8-bit grayscale PNG (used for tests/fixtures)."""
    def chunk(tag, body):
        return (struct.pack(">I", len(body)) + tag + body +
                struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF))
    raw = bytearray()
    for y in range(img.height):
        raw.append(0)
        raw += img.pixels[y * img.width:(y + 1) * img.width]
    ihdr = struct.pack(">IIBBBBB", img.width, img.height, 8, 0, 0, 0, 0)
    return (PNG_SIGNATURE + chunk(b"IHDR", ihdr) +
            chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))
