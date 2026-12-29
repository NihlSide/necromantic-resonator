"""Standing-wave altar layer.

Estimates axial room modes between two opposite walls,

    f_n = n * c / (2 * L)      (c = 343 m/s by default)

and picks the mode whose pressure antinode (pressure maximum) lies closest
to a given altar position. The layer is rendered as stereo: left = the
transducer on the wall at position 0, right = the transducer on the opposite
wall.

Relative phase: the axial pressure shape is p(x) = cos(n*pi*x/L). At x = 0,
p = +1; at x = L, p = cos(n*pi) = (-1)^n. So the two walls are in phase for
EVEN n and in opposite phase for ODD n. (Both walls are always pressure
antinodes; only the sign differs.)

These are estimates for an ideal rectangular room with rigid walls. Real
rooms, furniture, openings, temperature and transducer placement shift the
modes and the antinode positions.
"""

import math

SPEED_OF_SOUND = 343.0
MIN_MODE_HZ = 30.0      # never generate tones below this
MAX_MODE_HZ = 400.0     # keep the layer in the low/low-mid range
AXES = ("length", "width", "height")


class RoomError(Exception):
    pass


def axial_frequency(n, span, c=SPEED_OF_SOUND):
    if n < 1:
        raise RoomError("mode number must be >= 1")
    if span <= 0:
        raise RoomError("room dimension must be positive")
    return n * c / (2.0 * span)


def pressure_antinodes(n, span):
    """Positions (m) of pressure maxima for axial mode n: x = k*L/n."""
    return [k * span / n for k in range(n + 1)]


def wall_phase_sign(n):
    """+1 if the two opposite walls are in phase for mode n, -1 if inverted."""
    return 1 if n % 2 == 0 else -1


def nearest_antinode(n, span, position):
    best = None
    for x in pressure_antinodes(n, span):
        d = abs(x - position)
        if best is None or d < best[1] - 1e-12:
            best = (x, d)
    return best


def candidate_modes(span, c=SPEED_OF_SOUND, min_hz=MIN_MODE_HZ, max_hz=MAX_MODE_HZ):
    modes = []
    n = 1
    while True:
        f = axial_frequency(n, span, c)
        if f > max_hz:
            break
        if f >= min_hz:
            modes.append((n, f))
        n += 1
        if n > 10000:
            break
    return modes


def choose_mode(span, altar, spec, thickness, c=SPEED_OF_SOUND,
               min_hz=MIN_MODE_HZ, max_hz=MAX_MODE_HZ):
    """Pick an axial mode for the altar.

    Primary criterion: distance from the altar to the mode's nearest pressure
    antinode. The sigil ratios and thickness break near-ties: each mode is
    compared with target frequencies root*ratio derived from the sigil, and
    higher thickness favours lower modes (more low-frequency weight).
    """
    if span <= 0:
        raise RoomError("room dimension must be positive")
    if not (0.0 <= altar <= span):
        raise RoomError("altar position must be between 0 and the wall spacing (%.2f m)" % span)
    thickness = max(0.0, min(1.0, thickness))
    modes = candidate_modes(span, c, min_hz, max_hz)
    if not modes:
        raise RoomError("no axial mode between %.0f and %.0f Hz for a %.2f m span" % (min_hz, max_hz, span))

    root = spec.get("root_hz", 90.0)
    targets = [root]
    for v in spec.get("voices", []):
        targets.append(root * v["value"])
        targets.append(root * v["value"] / 2.0)
    targets = [t for t in targets if t >= min_hz]

    rows = []
    for n, f in modes:
        x, d = nearest_antinode(n, span, altar)
        rows.append({"n": n, "frequency": f, "antinode": x, "distance": d})

    # Modes within 5% of the span (or 10 cm) of the best antinode match are
    # treated as near-ties and ranked by sigil/thickness preference.
    best_d = min(r["distance"] for r in rows)
    tol = max(0.10, 0.05 * span)
    ties = [r for r in rows if r["distance"] <= best_d + tol]

    def preference(r):
        f = r["frequency"]
        mismatch = min(abs(math.log(f / t)) for t in targets) if targets else 0.0
        low_bias = thickness * (f / max_hz)
        return (mismatch + low_bias, r["distance"], r["n"])

    chosen = min(ties, key=preference)
    chosen = dict(chosen)
    chosen["candidates"] = len(modes)
    chosen["near_ties"] = len(ties)
    chosen["wall_phase"] = "in phase" if wall_phase_sign(chosen["n"]) > 0 else "inverted"
    chosen["span"] = span
    chosen["altar"] = altar
    chosen["speed_of_sound"] = c
    return chosen


def mode_harmonics(chosen, thickness, sample_rate, max_hz=MAX_MODE_HZ * 2):
    """Harmonics of the chosen mode (multiples k*f_n, i.e. mode numbers k*n).

    Returns list of (mode_number, frequency, amplitude, right_channel_sign).
    """
    thickness = max(0.0, min(1.0, thickness))
    count = 1 + int(round(thickness * 3))  # 1..4
    n = chosen["n"]
    f = chosen["frequency"]
    out = []
    nyq = 0.45 * sample_rate
    for k in range(1, count + 1):
        fk = f * k
        if fk > min(max_hz, nyq):
            break
        m = n * k
        out.append((m, fk, 1.0 / k, wall_phase_sign(m)))
    return out


def altar_partials(harmonics):
    """Convert harmonics to (freq, amp, pan) plus per-partial right sign."""
    partials = []
    signs = []
    for m, f, amp, sign in harmonics:
        if f < MIN_MODE_HZ:
            continue
        partials.append((f, 0.6 * amp, 0.0))
        signs.append(sign)
    return partials, signs


def describe(chosen, harmonics, axis):
    lines = []
    lines.append("Altar standing-wave estimate (ideal rectangular room; real rooms, furniture,")
    lines.append("  and transducer placement shift modes and antinodes, so treat this as an estimate)")
    lines.append("  axis: %s, wall spacing %.2f m, altar %.2f m from the left/first wall, c=%.1f m/s" % (
        axis, chosen["span"], chosen["altar"], chosen["speed_of_sound"]))
    lines.append("  chosen axial mode n=%d: %.2f Hz" % (chosen["n"], chosen["frequency"]))
    lines.append("  nearest pressure maximum: %.2f m from the first wall (%.2f m from the altar)" % (
        chosen["antinode"], chosen["distance"]))
    lines.append("  opposite-wall transducers: %s for n=%d" % (chosen["wall_phase"], chosen["n"]))
    lines.append("  mode harmonics: %s" % ", ".join(
        "n=%d %.2f Hz (%s)" % (m, f, "in phase" if s > 0 else "inverted") for m, f, a, s in harmonics))
    return "\n".join(lines)
