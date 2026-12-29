"""Resonance engine and session renderer.

Efficiency approach (important on iSH, which emulates x86 and is slow):

* Every oscillator is periodic. The drone bed is rendered ONCE into a loop
  whose length is an exact whole number of cycles for every partial (all
  frequencies are quantised to multiples of 1/loop_length). The loop is
  seamless, and rendering a 15-minute session then only costs one pass that
  copies loop samples, applies envelopes and writes 16-bit frames.
* When the binaural offset or monaural beat changes during the session, the
  beat is quantised to small steps and loops are cached per step, so only a
  handful of loops are ever synthesised. Loop changes are crossfaded.
* Oscillators use an integer-indexed sine wavetable.
* Audio is written to disk in chunks; memory stays flat regardless of length.
"""

import array
import math
import sys
import time
import wave

TABLE_BITS = 12
TABLE_SIZE = 1 << TABLE_BITS
TABLE_MASK = TABLE_SIZE - 1
SINE = [math.sin(2.0 * math.pi * i / TABLE_SIZE) for i in range(TABLE_SIZE)]

MIN_SYNTH_HZ = 40.0      # nothing below this is generated (no infrasound)
MAX_PEAK = 0.89          # hard ceiling (~ -1 dBFS) for the peak-normalisation target
DEFAULT_PEAK = 0.70      # ~ -3 dBFS

PULSE_MODES = ("isochronic", "monaural", "binaural", "binaural-ramp", "altar", "none")


class SynthError(Exception):
    pass


# --------------------------------------------------------------------------
# Session timeline
# --------------------------------------------------------------------------

def _smooth(x):
    x = 0.0 if x < 0 else (1.0 if x > 1 else x)
    return x * x * (3.0 - 2.0 * x)


def pulse_rate_at(t, duration, theta=6.0, start_rate=12.0):
    """Beat/pulse rate in Hz at time t.

    0-8%: hold start_rate; 8-38%: glide down to theta; 38-68%: hold theta;
    68-92%: glide back up to start_rate; 92-100%: hold start_rate.
    """
    if duration <= 0:
        return start_rate
    u = t / duration
    if u < 0.08:
        return start_rate
    if u < 0.38:
        return start_rate + (theta - start_rate) * _smooth((u - 0.08) / 0.30)
    if u < 0.68:
        return theta
    if u < 0.92:
        return theta + (start_rate - theta) * _smooth((u - 0.68) / 0.24)
    return start_rate


def alpha_theta_ramp_at(t, duration, alpha=10.0, theta=6.0, ramp_fraction=1.0):
    """One-way beat ramp from alpha down to theta.

    The beat starts at alpha and glides smoothly (smoothstep) down to theta
    over ramp_fraction of the session, then holds theta until the end.
    """
    if duration <= 0:
        return alpha
    ramp_fraction = max(0.01, min(1.0, ramp_fraction))
    u = (t / duration) / ramp_fraction
    return alpha + (theta - alpha) * _smooth(u)


def session_stage(t, duration):
    u = t / duration if duration > 0 else 0
    if u < 0.08:
        return "settle"
    if u < 0.38:
        return "descent"
    if u < 0.68:
        return "theta hold"
    if u < 0.92:
        return "return"
    return "close"


def fade_gain(t, duration, fade_in, fade_out):
    g = 1.0
    if fade_in > 0 and t < fade_in:
        g *= 0.5 - 0.5 * math.cos(math.pi * t / fade_in)
    remaining = duration - t
    if fade_out > 0 and remaining < fade_out:
        g *= 0.5 - 0.5 * math.cos(math.pi * max(0.0, remaining) / fade_out)
    return g


# --------------------------------------------------------------------------
# Partial design
# --------------------------------------------------------------------------

def _sig_unit(signature, salt):
    h = 0
    for ch in signature + salt:
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    return h / 4294967295.0


def reduce_low_partials(partials, cutoff=120.0, floor_gain=0.25):
    """Apartment/quiet preset: attenuate partials below cutoff progressively."""
    out = []
    for f, a, p in partials:
        if f < cutoff:
            g = floor_gain + (1.0 - floor_gain) * (f / cutoff) ** 2
            a = a * g
        out.append((f, a, p))
    return out


def design_partials(spec, thickness, sample_rate, max_voices=None):
    """Return a list of (freq_hz, amplitude, pan) partials.

    pan is -1 (left) .. +1 (right), a subtle static spread.
    """
    thickness = max(0.0, min(1.0, thickness))
    root = spec["root_hz"]
    nyquist_limit = 0.45 * sample_rate
    voices = spec["voices"]
    if max_voices is None:
        max_voices = 3 + int(round(3 * thickness))
    voices = voices[:max(1, max_voices)]

    partials = []
    # Root drone and its octave.
    partials.append((root, 0.55, 0.0))
    partials.append((root * 2.0, 0.22, 0.0))

    n_harm = 1 + int(round(thickness * 5))  # harmonics per voice: 1..6
    rolloff = 1.35 - 0.6 * thickness        # thicker = slower decay of upper harmonics
    for vi, v in enumerate(voices):
        base = root * v["value"]
        gain = v["gain"]
        pan = ((vi % 3) - 1) * 0.35
        for k in range(1, n_harm + 1):
            f = base * k
            if f > nyquist_limit:
                break
            if f < MIN_SYNTH_HZ:
                continue
            amp = 0.32 * gain / (k ** rolloff)
            partials.append((f, amp, pan if k == 1 else pan * 0.5))

    # Sub-bass undertone: an octave below the root, kept >= 40 Hz.
    if not spec.get("_no_sub"):
        sub = root / 2.0
        while sub < MIN_SYNTH_HZ:
            sub *= 2.0
        sub_amp = 0.12 + 0.68 * thickness
        partials.append((sub, sub_amp, 0.0))
    if thickness > 0.5 and not spec.get("_no_sub"):
        # Extra low fifth-below-octave colour, still above the floor.
        low = root * 0.75
        if low >= MIN_SYNTH_HZ:
            partials.append((low, 0.25 * (thickness - 0.5) * 2.0, 0.0))

    # Intersection density adds a quiet beating pair near the root.
    dens = min(1.0, spec.get("junction_density", 0.0) / 6.0)
    if dens > 0.05:
        partials.append((root + 0.4 + 1.2 * dens, 0.10 + 0.10 * dens, 0.0))

    return [(f, a, p) for (f, a, p) in partials if MIN_SYNTH_HZ <= f <= nyquist_limit]


# --------------------------------------------------------------------------
# Loop rendering
# --------------------------------------------------------------------------

def choose_loop_length(sample_rate, target_seconds=6.0):
    n = int(round(sample_rate * target_seconds))
    return max(sample_rate, n)


def _render_tone(buf, length, cycles, amp):
    """Add amp*sin(2*pi*cycles*n/length) into buf (cycles is an integer).

    Uses the two-step recurrence s[n] = 2*cos(w)*s[n-1] - s[n-2], which needs
    two multiplies/adds per sample and stays accurate to ~1e-10 over a loop.
    """
    if amp == 0.0 or cycles <= 0:
        return
    w = 2.0 * math.pi * cycles / length
    c = 2.0 * math.cos(w)
    s1 = math.sin(-w) * amp       # sample at n = -1, pre-scaled
    s2 = math.sin(-2.0 * w) * amp  # sample at n = -2, pre-scaled
    for n in range(length):
        s0 = c * s1 - s2
        buf[n] += s0
        s2 = s1
        s1 = s0


def render_loop(partials, sample_rate, length, mode, beat_hz, right_signs=None):
    """Render one seamless stereo loop. Returns (left, right) lists.

    right_signs, if given, is a list parallel to partials holding +1 or -1;
    -1 inverts that partial in the right channel (used by the altar layer so
    opposite-wall transducers get the phase the chosen room mode needs).
    """
    left = [0.0] * length
    right = [0.0] * length
    unit = float(sample_rate) / length  # frequency resolution

    def cycles_for(f):
        return int(round(f / unit))

    beat_cycles = int(round(beat_hz / unit)) if beat_hz else 0

    for pi, (f, amp, pan) in enumerate(partials):
        gl = amp * math.sqrt(0.5 * (1.0 - pan))
        gr = amp * math.sqrt(0.5 * (1.0 + pan))
        c = cycles_for(f)
        if mode in ("binaural", "binaural-ramp"):
            _render_tone(left, length, c, gl * 1.41421)
            _render_tone(right, length, c + beat_cycles, gr * 1.41421)
        elif mode == "monaural":
            # Both tones present in both ears; the beating is acoustic.
            _render_tone(left, length, c, gl * 0.72)
            _render_tone(left, length, c + beat_cycles, gl * 0.72)
            _render_tone(right, length, c, gr * 0.72)
            _render_tone(right, length, c + beat_cycles, gr * 0.72)
        elif mode == "altar":
            sign = right_signs[pi] if right_signs is not None else 1
            _render_tone(left, length, c, amp)
            _render_tone(right, length, c, amp * sign)
        else:
            _render_tone(left, length, c, gl * 1.41421)
            _render_tone(right, length, c, gr * 1.41421)
    return left, right


# --------------------------------------------------------------------------
# Whisper placement
# --------------------------------------------------------------------------

def whisper_schedule(whisper_len, sample_rate, duration, repeats=None):
    """Start times (in samples) for whisper repetitions inside the session.

    Whispers are placed between 12% and 90% of the session, spaced evenly.
    """
    if whisper_len <= 0:
        return []
    wsec = whisper_len / float(sample_rate)
    start = 0.12 * duration
    end = 0.90 * duration
    window = end - start
    if wsec >= window:
        return [int(start * sample_rate)]
    if repeats is None:
        gap = max(4.0, wsec * 0.75)
        repeats = int((window + gap) // (wsec + gap))
        repeats = max(1, min(repeats, 12))
    starts = []
    if repeats == 1:
        starts.append(start + (window - wsec) / 2.0)
    else:
        span = window - wsec
        for k in range(repeats):
            starts.append(start + span * k / (repeats - 1))
    return [int(s * sample_rate) for s in starts]


# --------------------------------------------------------------------------
# Full render
# --------------------------------------------------------------------------

class RenderReport(object):
    def __init__(self):
        self.frames = 0
        self.sample_rate = 0
        self.peak = 0.0
        self.clipped = 0
        self.loops_rendered = 0
        self.elapsed = 0.0
        self.rms = 0.0
        self.partials = []
        self.min_partial_hz = 0.0


def render_session(path, spec, duration, sample_rate=16000, thickness=0.5,
                   mode="isochronic", theta=6.0, start_rate=12.0,
                   pulse_depth=0.6, am_depth=0.25, whisper=None,
                   whisper_level=0.22, whisper_repeats=None,
                   peak_target=DEFAULT_PEAK, progress=True, block_seconds=1.0,
                   loop_seconds=6.0, ramp_fraction=1.0, partials_override=None,
                   right_signs=None, reduce_bass=False):
    if mode not in PULSE_MODES:
        raise SynthError("unknown pulse mode %r" % mode)
    if duration < 1.0:
        raise SynthError("duration must be at least 1 second")
    if sample_rate < 8000 or sample_rate > 48000:
        raise SynthError("sample rate must be between 8000 and 48000")
    if not (4.0 <= theta <= 8.0):
        raise SynthError("theta target must be within 4-8 Hz")
    if start_rate <= theta:
        raise SynthError("start pulse rate must be above the theta target")
    peak_target = min(MAX_PEAK, max(0.05, peak_target))
    thickness = max(0.0, min(1.0, thickness))

    t0 = time.time()
    report = RenderReport()
    report.sample_rate = sample_rate
    total = int(round(duration * sample_rate))
    report.frames = total

    if partials_override is not None:
        partials = list(partials_override)
    else:
        partials = design_partials(spec, thickness, sample_rate)
    if reduce_bass:
        partials = reduce_low_partials(partials)
    if not partials:
        raise SynthError("no partials to render")
    report.partials = partials
    report.min_partial_hz = min(p[0] for p in partials)

    length = choose_loop_length(sample_rate, loop_seconds)
    cache = {}

    def beat_at(t):
        if mode == "binaural-ramp":
            return alpha_theta_ramp_at(t, duration, start_rate, theta, ramp_fraction)
        return pulse_rate_at(t, duration, theta, start_rate)

    def get_loop(beat):
        if mode in ("isochronic", "none", "altar"):
            key = 0.0
        else:
            key = round(beat * 2.0) / 2.0  # 0.5 Hz steps
        lp = cache.get(key)
        if lp is None:
            lp = render_loop(partials, sample_rate, length, mode, key,
                             right_signs if mode == "altar" else None)
            cache[key] = lp
            report.loops_rendered += 1
            if progress:
                sys.stdout.write("  prepared drone loop %d (%.2fs)\n" %
                                 (report.loops_rendered, time.time() - t0))
                sys.stdout.flush()
        return lp

    # Normalisation: find the loudest loop peak across the beat range used.
    beats = set()
    if mode in ("binaural", "monaural", "binaural-ramp"):
        # Pre-render every beat step the session will use so the true maximum
        # loop peak is known before writing (keeps the peak target reliable).
        b = theta
        while b <= start_rate + 1e-9:
            beats.add(round(b * 2.0) / 2.0)
            b += 0.5
        beats.add(round(start_rate * 2.0) / 2.0)
    else:
        beats.add(0.0)
    max_loop_peak = 0.0
    for b in sorted(beats):
        l, r = get_loop(b)
        max_loop_peak = max(max_loop_peak, max(abs(v) for v in l), max(abs(v) for v in r))
    whisper_peak = max((abs(v) for v in whisper), default=0.0) if whisper else 0.0
    denom = max_loop_peak + whisper_level * whisper_peak
    norm = peak_target / denom if denom > 0 else 1.0

    # Slow amplitude modulation (breathing), rate derived from the signature.
    sig = spec.get("signature", "0")
    am_rate = 0.04 + 0.06 * _sig_unit(sig, "am")
    am_depth = max(0.0, min(0.8, am_depth))

    fade_in = min(8.0, max(0.5, duration * 0.04))
    fade_out = min(12.0, max(0.8, duration * 0.06))

    starts = whisper_schedule(len(whisper), sample_rate, duration, whisper_repeats) if whisper else []
    wlen = len(whisper) if whisper else 0
    wfade = int(0.4 * sample_rate)

    block = max(256, int(block_seconds * sample_rate))
    two_pi = 2.0 * math.pi
    pulse_phase = 0.0
    inv_rate = 1.0 / sample_rate

    peak = 0.0
    clipped = 0
    sum_sq = 0.0
    next_progress = 0.0

    wf = wave.open(path, "wb")
    try:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        n = 0
        cur_key = None
        prev_loop = None
        xfade_len = int(0.25 * sample_rate)
        xfade_pos = 0
        while n < total:
            count = min(block, total - n)
            out = array.array("h", bytes(4 * count))
            for i in range(count):
                idx = n + i
                t = idx * inv_rate
                beat = beat_at(t)

                if mode in ("binaural", "monaural", "binaural-ramp"):
                    key = round(beat * 2.0) / 2.0
                else:
                    key = 0.0
                if key != cur_key:
                    if cur_key is not None:
                        prev_loop = cache[cur_key]
                        xfade_pos = 0
                    cur_key = key
                loop_l, loop_r = cache[key] if key in cache else get_loop(key)
                pos = idx % length
                lv = loop_l[pos]
                rv = loop_r[pos]
                if prev_loop is not None:
                    if xfade_pos < xfade_len:
                        a = xfade_pos / float(xfade_len)
                        lv = prev_loop[0][pos] * (1.0 - a) + lv * a
                        rv = prev_loop[1][pos] * (1.0 - a) + rv * a
                        xfade_pos += 1
                    else:
                        prev_loop = None

                g = fade_gain(t, duration, fade_in, fade_out)
                g *= 1.0 - am_depth * 0.5 * (1.0 + math.sin(two_pi * am_rate * t))
                if mode == "isochronic":
                    pulse_phase += beat * inv_rate
                    if pulse_phase >= 1.0:
                        pulse_phase -= 1.0
                    pg = 0.5 - 0.5 * math.cos(two_pi * pulse_phase)
                    g *= (1.0 - pulse_depth) + pulse_depth * pg

                lv *= g * norm
                rv *= g * norm

                if wlen:
                    wv = 0.0
                    for s in starts:
                        if s <= idx < s + wlen:
                            k = idx - s
                            wg = 1.0
                            if k < wfade:
                                wg = k / float(wfade)
                            elif k > wlen - wfade:
                                wg = (wlen - k) / float(wfade)
                            wv += whisper[k] * wg
                    if wv != 0.0:
                        wv *= whisper_level * norm * fade_gain(t, duration, fade_in, fade_out)
                        # Whisper sits slightly off-centre and swaps sides per repeat.
                        lv += wv * 0.95
                        rv += wv * 0.95

                al = abs(lv)
                ar = abs(rv)
                if al > peak:
                    peak = al
                if ar > peak:
                    peak = ar
                sum_sq += lv * lv + rv * rv
                il = int(lv * 32767.0)
                ir = int(rv * 32767.0)
                if il > 32767:
                    il = 32767
                    clipped += 1
                elif il < -32767:
                    il = -32767
                    clipped += 1
                if ir > 32767:
                    ir = 32767
                    clipped += 1
                elif ir < -32767:
                    ir = -32767
                    clipped += 1
                out[2 * i] = il
                out[2 * i + 1] = ir
            if sys.byteorder != "little":
                out.byteswap()
            wf.writeframes(out.tobytes())
            n += count
            frac = n / float(total)
            if progress and (frac >= next_progress or n >= total):
                el = time.time() - t0
                eta = el / frac - el if frac > 0 else 0
                sys.stdout.write("  render %5.1f%%  %s  elapsed %.1fs  eta %.1fs\n" %
                                 (100.0 * frac, session_stage(t, duration), el, eta))
                sys.stdout.flush()
                next_progress = frac + 0.05
    finally:
        wf.close()

    report.peak = peak
    report.clipped = clipped
    report.rms = math.sqrt(sum_sq / (2.0 * total)) if total else 0.0
    report.elapsed = time.time() - t0
    report.whisper_starts = [s / float(sample_rate) for s in starts]
    return report
