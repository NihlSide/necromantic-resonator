"""Sigil tracing: threshold a drawn sigil, skeletonise it, and turn its
geometry (line angles, line lengths, junctions, crossings) into a
deterministic set of frequency ratios for the resonance engine.

Also provides a preset/seed mode that draws a procedural sigil from a text
seed and runs it through the same tracing pipeline, so no image is needed.
"""

import hashlib
import math
import random
from collections import deque

from nr_image import GrayImage

# Just-intonation steps across two octaves. Traced angles are quantised onto
# these so the resulting drones stay consonant.
JUST_RATIOS = (
    (1, 1), (16, 15), (9, 8), (6, 5), (5, 4), (4, 3), (7, 5), (3, 2),
    (8, 5), (5, 3), (7, 4), (15, 8), (2, 1), (32, 15), (9, 4), (12, 5),
    (5, 2), (8, 3), (14, 5), (3, 1), (16, 5), (10, 3), (7, 2), (15, 4), (4, 1),
)

MIN_ROOT_HZ = 82.0
MAX_ROOT_HZ = 98.0
MIN_VOICE_HZ = 40.0     # nothing below this is ever synthesised
MAX_VOICE_HZ = 2400.0


class TraceError(Exception):
    pass


# --------------------------------------------------------------------------
# Thresholding
# --------------------------------------------------------------------------

def otsu_threshold(pixels):
    hist = [0] * 256
    for p in pixels:
        hist[p] += 1
    total = len(pixels)
    sum_all = sum(i * hist[i] for i in range(256))
    sum_b = 0.0
    w_b = 0
    best = -1.0
    threshold = 127
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        between = w_b * w_f * (m_b - m_f) ** 2
        if between > best:
            best = between
            threshold = t
    return threshold


def _box_mean(pixels, w, h, radius):
    """Mean filter via an integral image."""
    iw = w + 1
    integ = [0] * (iw * (h + 1))
    for y in range(h):
        row_sum = 0
        base = y * w
        ibase = (y + 1) * iw
        pbase = y * iw
        for x in range(w):
            row_sum += pixels[base + x]
            integ[ibase + x + 1] = integ[pbase + x + 1] + row_sum
    out = [0.0] * (w * h)
    for y in range(h):
        y0 = max(0, y - radius)
        y1 = min(h - 1, y + radius)
        for x in range(w):
            x0 = max(0, x - radius)
            x1 = min(w - 1, x + radius)
            s = (integ[(y1 + 1) * iw + x1 + 1] - integ[y0 * iw + x1 + 1]
                 - integ[(y1 + 1) * iw + x0] + integ[y0 * iw + x0])
            out[y * w + x] = s / float((y1 - y0 + 1) * (x1 - x0 + 1))
    return out


def binarize(img, polarity="auto"):
    """Return (mask, polarity_used, info).

    mask is a bytearray with 1 for ink (the drawn lines) and 0 for background.
    Handles dark ink on light paper and light ink on a dark background.
    """
    w, h = img.width, img.height
    px = img.pixels
    if w < 3 or h < 3:
        raise TraceError("image is too small to trace")

    # Illumination flattening: compare each pixel with its local mean so that
    # shadows and uneven lighting in a phone photo do not swamp the ink.
    radius = max(3, max(w, h) // 12)
    local = _box_mean(px, w, h, radius)
    flat = bytearray(w * h)
    for i in range(w * h):
        v = px[i] - local[i] + 128.0
        flat[i] = 0 if v < 0 else (255 if v > 255 else int(v))

    t = otsu_threshold(flat)
    dark = bytearray(1 if v <= t else 0 for v in flat)
    light = bytearray(1 - d for d in dark)

    # Decide which class is ink: the background touches the image border.
    border = []
    for x in range(w):
        border.append(x)
        border.append((h - 1) * w + x)
    for y in range(h):
        border.append(y * w)
        border.append(y * w + w - 1)
    border_dark = sum(dark[i] for i in border) / float(len(border))

    dark_frac = sum(dark) / float(w * h)
    if polarity == "dark-on-light":
        used = "dark-on-light"
    elif polarity == "light-on-dark":
        used = "light-on-dark"
    else:
        if border_dark < 0.5:
            used = "dark-on-light"
        else:
            used = "light-on-dark"
        # If the chosen ink covers most of the image, it is probably the
        # background (e.g. a sigil drawn inside a filled frame): flip.
        ink_frac = dark_frac if used == "dark-on-light" else 1 - dark_frac
        if ink_frac > 0.6:
            used = "light-on-dark" if used == "dark-on-light" else "dark-on-light"
    mask = dark if used == "dark-on-light" else light
    ink_frac = sum(mask) / float(w * h)
    info = {"threshold": t, "ink_fraction": round(ink_frac, 4)}
    if ink_frac < 0.002:
        raise TraceError("no sigil lines found after thresholding (image looks blank)")
    if ink_frac > 0.85:
        raise TraceError("image is almost entirely ink after thresholding; try --polarity")
    return mask, used, info


def remove_specks(mask, w, h, min_size):
    """Drop 8-connected ink components smaller than min_size pixels."""
    seen = bytearray(w * h)
    out = bytearray(mask)
    for start in range(w * h):
        if not mask[start] or seen[start]:
            continue
        comp = [start]
        seen[start] = 1
        q = deque([start])
        while q:
            i = q.popleft()
            x = i % w
            y = i // w
            for dy in (-1, 0, 1):
                yy = y + dy
                if yy < 0 or yy >= h:
                    continue
                for dx in (-1, 0, 1):
                    xx = x + dx
                    if xx < 0 or xx >= w or (dx == 0 and dy == 0):
                        continue
                    j = yy * w + xx
                    if mask[j] and not seen[j]:
                        seen[j] = 1
                        comp.append(j)
                        q.append(j)
        if len(comp) < min_size:
            for j in comp:
                out[j] = 0
    return out


# --------------------------------------------------------------------------
# Zhang-Suen thinning
# --------------------------------------------------------------------------

def thin(mask, w, h, max_iter=200):
    img = bytearray(mask)
    # Pad with a zero border by bounds checks.
    def nb(x, y):
        def p(xx, yy):
            if xx < 0 or yy < 0 or xx >= w or yy >= h:
                return 0
            return img[yy * w + xx]
        return (p(x, y - 1), p(x + 1, y - 1), p(x + 1, y), p(x + 1, y + 1),
                p(x, y + 1), p(x - 1, y + 1), p(x - 1, y), p(x - 1, y - 1))

    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            to_clear = []
            for y in range(h):
                row = y * w
                for x in range(w):
                    if not img[row + x]:
                        continue
                    P = nb(x, y)
                    B = sum(P)
                    if B < 2 or B > 6:
                        continue
                    A = 0
                    for k in range(8):
                        if P[k] == 0 and P[(k + 1) % 8] == 1:
                            A += 1
                    if A != 1:
                        continue
                    p2, p3, p4, p5, p6, p7, p8, p9 = P
                    if step == 0:
                        if p2 * p4 * p6 != 0 or p4 * p6 * p8 != 0:
                            continue
                    else:
                        if p2 * p4 * p8 != 0 or p2 * p6 * p8 != 0:
                            continue
                    to_clear.append(row + x)
            if to_clear:
                changed = True
                for i in to_clear:
                    img[i] = 0
        if not changed:
            break
    return img


# --------------------------------------------------------------------------
# Skeleton graph analysis
# --------------------------------------------------------------------------

_OFFSETS = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))


def _neighbors(skel, w, h, i):
    x = i % w
    y = i // w
    res = []
    for dx, dy in _OFFSETS:
        xx = x + dx
        yy = y + dy
        if 0 <= xx < w and 0 <= yy < h and skel[yy * w + xx]:
            res.append(yy * w + xx)
    return res


def _crossing_number(skel, w, h, i):
    x = i % w
    y = i // w
    vals = []
    for dx, dy in _OFFSETS:
        xx = x + dx
        yy = y + dy
        vals.append(1 if (0 <= xx < w and 0 <= yy < h and skel[yy * w + xx]) else 0)
    transitions = 0
    for k in range(8):
        if vals[k] == 0 and vals[(k + 1) % 8] == 1:
            transitions += 1
    return transitions


def _components(nodes, adjacency):
    seen = set()
    comps = []
    for n in nodes:
        if n in seen:
            continue
        comp = [n]
        seen.add(n)
        q = deque([n])
        while q:
            c = q.popleft()
            for m in adjacency.get(c, ()):
                if m not in seen:
                    seen.add(m)
                    comp.append(m)
                    q.append(m)
        comps.append(comp)
    return comps


def analyze_skeleton(skel, w, h):
    """Return dict with segments, junctions, endpoints, crossings, skeleton size."""
    pixels = [i for i in range(w * h) if skel[i]]
    nbrs = dict((i, _neighbors(skel, w, h, i)) for i in pixels)
    cn = dict((i, _crossing_number(skel, w, h, i)) for i in pixels)

    junction_px = set(i for i in pixels if cn[i] >= 3)
    endpoint_px = [i for i in pixels if cn[i] == 1]

    # Cluster adjacent junction pixels into single junction nodes.
    jadj = dict((j, [m for m in nbrs[j] if m in junction_px]) for j in junction_px)
    clusters = _components(sorted(junction_px), jadj)
    cluster_of = {}
    for ci, comp in enumerate(clusters):
        for p in comp:
            cluster_of[p] = ci

    path_px = set(i for i in pixels if i not in junction_px)

    # Walk branches: sequences of path pixels connecting junctions/endpoints,
    # plus closed loops that touch no junction.
    branches = []
    visited = set()

    def walk(start, prev_cluster):
        chain = [start]
        visited.add(start)
        prev = None
        cur = start
        end_cluster = None
        while True:
            nxt = None
            for m in nbrs[cur]:
                if m in junction_px:
                    if cluster_of[m] != prev_cluster or prev is not None:
                        end_cluster = cluster_of[m]
                    continue
                if m != prev and m not in chain[-2:-1]:
                    if m not in visited or (len(chain) > 2 and m == start):
                        nxt = m
                        break
            if nxt is None or nxt in visited:
                break
            chain.append(nxt)
            visited.add(nxt)
            prev = cur
            cur = nxt
        return chain, end_cluster

    # Branches starting from junctions.
    for ci, comp in enumerate(clusters):
        for jp in comp:
            for m in nbrs[jp]:
                if m in path_px and m not in visited:
                    chain, end_c = walk(m, ci)
                    branches.append((chain, ci, end_c))
    # Remaining path pixels: isolated strokes and closed loops.
    for p in sorted(path_px):
        if p in visited:
            continue
        start = p
        # Prefer an endpoint as the start of an open stroke.
        comp_nodes = [p]
        seen = set([p])
        q = deque([p])
        while q:
            c = q.popleft()
            for m in nbrs[c]:
                if m in path_px and m not in seen:
                    seen.add(m)
                    comp_nodes.append(m)
                    q.append(m)
        for c in comp_nodes:
            if cn[c] == 1:
                start = c
                break
        chain, _ = walk(start, None)
        for c in comp_nodes:
            visited.add(c)
        branches.append((chain, None, None))

    segments = []
    for chain, c_start, c_end in branches:
        segments.extend(_split_branch(chain, w))

    junctions = len(clusters)
    crossings = sum(1 for comp in clusters
                    if max(cn[p] for p in comp) >= 4)
    return {
        "segments": segments,
        "junctions": junctions,
        "crossings": crossings,
        "endpoints": len(endpoint_px),
        "skeleton_pixels": len(pixels),
        "branches": len(branches),
    }


def _split_branch(chain, w, chunk=9):
    """Split a pixel chain into pieces and fit a line angle to each piece."""
    pts = [(i % w, i // w) for i in chain]
    n = len(pts)
    if n < 3:
        return []
    out = []
    if n <= chunk + 2:
        pieces = [pts]
    else:
        pieces = []
        k = 0
        while k < n - 1:
            piece = pts[k:k + chunk + 1]
            if len(piece) >= 3:
                pieces.append(piece)
            k += chunk
    for piece in pieces:
        ang, length, straightness = _fit_angle(piece)
        if length >= 2.0:
            # Curved pieces (circles, hooks) carry less angular information
            # than straight strokes, so weight them down.
            wgt = length * max(0.0, (straightness - 0.8) / 0.2) ** 2
            out.append({"angle": ang, "length": length, "weight": wgt,
                        "straightness": straightness})
    return out


def _fit_angle(pts):
    n = len(pts)
    mx = sum(p[0] for p in pts) / float(n)
    my = sum(p[1] for p in pts) / float(n)
    sxx = syy = sxy = 0.0
    for x, y in pts:
        dx = x - mx
        dy = y - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    # Principal axis angle. Image y grows downward; flip so angles are
    # measured counter-clockwise as on paper.
    theta = 0.5 * math.atan2(-2.0 * sxy, sxx - syy)
    deg = math.degrees(theta) % 180.0
    # Length: extent of points projected on the principal axis.
    ct = math.cos(theta)
    st = math.sin(theta)
    proj = [(x - mx) * ct - (y - my) * st for x, y in pts]
    length = max(proj) - min(proj) + 1.0
    total = sxx + syy
    if total <= 0:
        straightness = 0.0
    else:
        diff = math.sqrt((sxx - syy) ** 2 + 4 * sxy * sxy)
        lam1 = (total + diff) / 2
        straightness = lam1 / total
    return deg, length, straightness


# --------------------------------------------------------------------------
# Geometry -> frequency ratios
# --------------------------------------------------------------------------

def _ratio_value(r):
    return r[0] / float(r[1])


def angle_to_ratio(angle):
    """Map an undirected line angle in [0, 180) to a just ratio in [1, 4]."""
    a = angle % 180.0
    idx = int(round(a / 180.0 * (len(JUST_RATIOS) - 1)))
    idx = max(0, min(len(JUST_RATIOS) - 1, idx))
    return JUST_RATIOS[idx]


def geometry_to_spectrum(geo, source_label):
    segments = geo["segments"]
    if not segments:
        raise TraceError("could not find any traceable lines in the sigil")
    total_len = sum(s["weight"] for s in segments)
    if total_len <= 0:
        # Only curves: fall back to raw lengths.
        for s in segments:
            s["weight"] = s["length"]
        total_len = sum(s["length"] for s in segments)

    # Length-weighted angle histogram over the just-ratio grid.
    weights = [0.0] * len(JUST_RATIOS)
    hist36 = [0.0] * 36
    for s in segments:
        r = angle_to_ratio(s["angle"])
        weights[JUST_RATIOS.index(r)] += s["weight"]
        hist36[int(s["angle"] // 5) % 36] += s["weight"]

    # Orientation entropy (0 = all lines parallel, 1 = evenly spread).
    entropy = 0.0
    for v in hist36:
        if v > 0:
            p = v / total_len
            entropy -= p * math.log(p)
    entropy /= math.log(36)

    skel_len = max(1, geo["skeleton_pixels"])
    junction_density = geo["junctions"] * 100.0 / skel_len
    crossing_density = geo["crossings"] * 100.0 / skel_len

    # Root pitch from the density of junctions: denser sigils sit slightly lower.
    d = min(1.0, junction_density / 8.0)
    root = MAX_ROOT_HZ - (MAX_ROOT_HZ - MIN_ROOT_HZ) * d
    root = round(root, 2)

    order = sorted(range(len(weights)), key=lambda i: (-weights[i], i))
    voices = []
    for i in order:
        if weights[i] <= 0 or len(voices) >= 6:
            break
        num, den = JUST_RATIOS[i]
        voices.append({
            "ratio": "%d/%d" % (num, den),
            "value": round(num / float(den), 6),
            "weight": round(weights[i] / total_len, 4),
        })
    # Normalise voice weights so the strongest is 1.
    top = voices[0]["weight"] or 1.0
    for v in voices:
        v["gain"] = round(max(0.25, v["weight"] / top), 4)

    # Signature: hash of the quantised geometry, used for deterministic
    # per-sigil details such as stereo placement and slow modulation rates.
    sig_src = ";".join("%s:%.3f" % (v["ratio"], v["weight"]) for v in voices)
    sig_src += "|%d|%d|%d" % (geo["junctions"], geo["crossings"], geo["endpoints"])
    signature = hashlib.sha256(sig_src.encode("ascii")).hexdigest()[:16]

    return {
        "source": source_label,
        "root_hz": root,
        "voices": voices,
        "junctions": geo["junctions"],
        "crossings": geo["crossings"],
        "endpoints": geo["endpoints"],
        "branches": geo["branches"],
        "segments": len(segments),
        "skeleton_pixels": geo["skeleton_pixels"],
        "junction_density": round(junction_density, 4),
        "crossing_density": round(crossing_density, 4),
        "orientation_entropy": round(entropy, 4),
        "signature": signature,
    }


def trace_image(img, polarity="auto", source_label="image"):
    w, h = img.width, img.height
    mask, used, info = binarize(img, polarity)
    mask = remove_specks(mask, w, h, max(4, (w * h) // 1500))
    if sum(mask) == 0:
        raise TraceError("no sigil lines left after noise removal")
    skel = thin(mask, w, h)
    geo = analyze_skeleton(skel, w, h)
    spec = geometry_to_spectrum(geo, source_label)
    spec["polarity"] = used
    spec["ink_fraction"] = info["ink_fraction"]
    spec["traced_size"] = [w, h]
    return spec, mask, skel


# --------------------------------------------------------------------------
# Preset / seed mode: procedural sigil
# --------------------------------------------------------------------------

def _seed_int(seed):
    if isinstance(seed, int):
        return seed
    digest = hashlib.sha256(str(seed).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _draw_line(mask, w, h, x0, y0, x1, y1, thickness=1):
    x0 = int(round(x0)); y0 = int(round(y0)); x1 = int(round(x1)); y1 = int(round(y1))
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        for oy in range(thickness):
            for ox in range(thickness):
                xx = x0 + ox
                yy = y0 + oy
                if 0 <= xx < w and 0 <= yy < h:
                    mask[yy * w + xx] = 1
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def _draw_circle(mask, w, h, cx, cy, r):
    steps = max(24, int(2 * math.pi * r * 1.5))
    px = py = None
    for k in range(steps + 1):
        a = 2 * math.pi * k / steps
        x = cx + r * math.cos(a)
        y = cy + r * math.sin(a)
        if px is not None:
            _draw_line(mask, w, h, px, py, x, y)
        px, py = x, y


def procedural_sigil(seed="necromantic", size=160):
    """Draw a deterministic sigil (dark ink on light background) from a seed."""
    rng = random.Random(_seed_int(seed))
    w = h = size
    mask = bytearray(w * h)
    cx = cy = size / 2.0
    radius = size * 0.40
    n_points = rng.randint(5, 9)
    rot = rng.uniform(0, 2 * math.pi)
    pts = []
    for k in range(n_points):
        a = rot + 2 * math.pi * k / n_points
        rr = radius * rng.uniform(0.75, 1.0)
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    # A path visiting the points in a seeded order, like a classic sigil.
    order = list(range(n_points))
    rng.shuffle(order)
    for a, b in zip(order, order[1:]):
        _draw_line(mask, w, h, pts[a][0], pts[a][1], pts[b][0], pts[b][1])
    # Extra chords create crossings.
    for _ in range(rng.randint(1, 3)):
        a, b = rng.sample(range(n_points), 2)
        _draw_line(mask, w, h, pts[a][0], pts[a][1], pts[b][0], pts[b][1])
    if rng.random() < 0.6:
        _draw_circle(mask, w, h, cx, cy, radius * rng.uniform(1.02, 1.15))
    # Small terminal marks.
    for k in order[:rng.randint(1, 3)]:
        x, y = pts[k]
        _draw_circle(mask, w, h, x, y, rng.uniform(2.0, 4.0))
    pixels = bytearray(0 if m else 255 for m in mask)
    return GrayImage(w, h, pixels)


def trace_seed(seed="necromantic"):
    img = procedural_sigil(seed)
    spec, mask, skel = trace_image(img, "dark-on-light", "seed:%s" % seed)
    return spec, img, mask, skel


def mask_to_ascii(mask, w, h, cols=64):
    rows = max(1, int(round(h * cols / float(w) * 0.5)))
    lines = []
    for ry in range(rows):
        y0 = ry * h // rows
        y1 = max(y0 + 1, (ry + 1) * h // rows)
        line = []
        for rx in range(cols):
            x0 = rx * w // cols
            x1 = max(x0 + 1, (rx + 1) * w // cols)
            hit = False
            for y in range(y0, y1):
                for x in range(x0, x1):
                    if mask[y * w + x]:
                        hit = True
                        break
                if hit:
                    break
            line.append("#" if hit else ".")
        lines.append("".join(line))
    return "\n".join(lines)
