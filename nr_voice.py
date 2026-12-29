"""Incantation / whisper layers.

Sources, in order of preference:
  1. A user-recorded WAV file (--incantation-wav). Best quality.
  2. Text spoken by espeak-ng or espeak, if one of them is installed.
  3. A pure-stdlib "murmur" fallback that turns text into breathy,
     syllable-timed noise. It is NOT intelligible speech; it only gives a
     whispered texture whose rhythm follows the text.

All sources get the same whisper treatment: removal of low frequencies,
emphasis of breath noise, soft compression and a gentle fade.
"""

import math
import os
import random
import shutil
import struct
import subprocess
import tempfile
import wave


class VoiceError(Exception):
    pass


# --------------------------------------------------------------------------
# WAV reading (PCM 8/16/24/32-bit and 32-bit float, mono or multi-channel)
# --------------------------------------------------------------------------

def read_wav(path):
    """Return (samples_mono_float_list, sample_rate)."""
    try:
        with open(path, "rb") as fh:
            header = fh.read(12)
    except OSError as exc:
        raise VoiceError("cannot read %s: %s" % (path, exc))
    if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        if header[:4] == b"caff":
            raise VoiceError("%s is a CAF file. Export or convert the recording to WAV (PCM)." % path)
        if header[4:8] == b"ftyp":
            raise VoiceError("%s is an MP4/M4A file. Convert the recording to WAV (PCM)." % path)
        raise VoiceError("%s is not a WAV file" % path)

    # Parse chunks manually so WAVE_FORMAT_EXTENSIBLE also works.
    with open(path, "rb") as fh:
        data = fh.read()
    pos = 12
    fmt = None
    pcm = None
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            pcm = body
        pos += 8 + size + (size & 1)
    if fmt is None or pcm is None or len(fmt) < 16:
        raise VoiceError("WAV file is missing fmt or data chunk")
    audio_format, channels, rate, _, _, bits = struct.unpack("<HHIIHH", fmt[:16])
    if audio_format == 0xFFFE and len(fmt) >= 26:
        audio_format = struct.unpack("<H", fmt[24:26])[0]
    if channels < 1 or rate < 1000:
        raise VoiceError("WAV file has invalid channel count or sample rate")

    out = []
    if audio_format == 1 and bits == 16:
        vals = struct.unpack("<%dh" % (len(pcm) // 2), pcm[:len(pcm) // 2 * 2])
        scale = 1.0 / 32768.0
        frames = [v * scale for v in vals]
    elif audio_format == 1 and bits == 8:
        frames = [(b - 128) / 128.0 for b in pcm]
    elif audio_format == 1 and bits == 24:
        frames = []
        for i in range(0, len(pcm) - 2, 3):
            v = pcm[i] | (pcm[i + 1] << 8) | (pcm[i + 2] << 16)
            if v & 0x800000:
                v -= 0x1000000
            frames.append(v / 8388608.0)
    elif audio_format == 1 and bits == 32:
        vals = struct.unpack("<%di" % (len(pcm) // 4), pcm[:len(pcm) // 4 * 4])
        frames = [v / 2147483648.0 for v in vals]
    elif audio_format == 3 and bits == 32:
        vals = struct.unpack("<%df" % (len(pcm) // 4), pcm[:len(pcm) // 4 * 4])
        frames = [max(-1.0, min(1.0, v)) for v in vals]
    else:
        raise VoiceError("unsupported WAV encoding (format %d, %d-bit). Use uncompressed PCM WAV."
                         % (audio_format, bits))

    if channels == 1:
        out = frames
    else:
        n = len(frames) // channels
        out = [sum(frames[i * channels:(i + 1) * channels]) / channels for i in range(n)]
    if not out:
        raise VoiceError("WAV file contains no audio")
    return out, rate


def resample(samples, src_rate, dst_rate):
    if src_rate == dst_rate or not samples:
        return list(samples)
    ratio = src_rate / float(dst_rate)
    n_out = int(len(samples) / ratio)
    out = [0.0] * n_out
    last = len(samples) - 1
    for i in range(n_out):
        pos = i * ratio
        j = int(pos)
        frac = pos - j
        a = samples[j]
        b = samples[j + 1] if j < last else a
        out[i] = a + (b - a) * frac
    return out


# --------------------------------------------------------------------------
# Whisper treatment
# --------------------------------------------------------------------------

def _one_pole_lowpass(x, rate, cutoff):
    a = math.exp(-2.0 * math.pi * cutoff / rate)
    y = 0.0
    out = [0.0] * len(x)
    for i, v in enumerate(x):
        y = (1 - a) * v + a * y
        out[i] = y
    return out


def _highpass(x, rate, cutoff):
    lp = _one_pole_lowpass(x, rate, cutoff)
    return [a - b for a, b in zip(x, lp)]


def whisperize(samples, rate, seed=0, breath=0.55):
    """Turn a voice recording into a breathy whisper.

    Voiced low frequencies are removed, the amplitude envelope drives a layer
    of high-passed noise (breath), and the result is softly compressed.
    """
    if not samples:
        return []
    x = _highpass(samples, rate, 500.0)
    x = _highpass(x, rate, 500.0)
    # Envelope follower on the rectified signal.
    env = _one_pole_lowpass([abs(v) for v in x], rate, 18.0)
    rng = random.Random(seed)
    noise = [rng.uniform(-1.0, 1.0) for _ in range(len(x))]
    noise = _highpass(noise, rate, 1500.0)
    peak_env = max(env) or 1.0
    out = [0.0] * len(x)
    for i in range(len(x)):
        e = env[i] / peak_env
        out[i] = (1.0 - breath) * x[i] * 2.0 + breath * noise[i] * e * 2.2
    # Soft compression.
    peak = max(abs(v) for v in out) or 1.0
    for i, v in enumerate(out):
        v = v / peak
        out[i] = math.tanh(1.6 * v) / math.tanh(1.6)
    _fade_edges(out, rate, 0.05)
    return out


def _fade_edges(buf, rate, seconds):
    n = min(len(buf) // 2, int(seconds * rate))
    for i in range(n):
        g = 0.5 - 0.5 * math.cos(math.pi * i / n)
        buf[i] *= g
        buf[len(buf) - 1 - i] *= g


def normalize_peak(buf, peak=0.9):
    m = max((abs(v) for v in buf), default=0.0)
    if m <= 0:
        return buf
    g = peak / m
    return [v * g for v in buf]


def trim_silence(buf, threshold=0.02):
    if not buf:
        return buf
    peak = max(abs(v) for v in buf) or 1.0
    t = threshold * peak
    start = 0
    end = len(buf)
    while start < end and abs(buf[start]) < t:
        start += 1
    while end > start and abs(buf[end - 1]) < t:
        end -= 1
    return buf[start:end]


# --------------------------------------------------------------------------
# Text to audio
# --------------------------------------------------------------------------

def find_espeak():
    for name in ("espeak-ng", "espeak"):
        path = shutil.which(name)
        if path:
            return path
    return None


def espeak_to_wav(text, exe=None):
    exe = exe or find_espeak()
    if not exe:
        raise VoiceError("espeak-ng/espeak is not installed")
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="nr_espeak_")
    os.close(fd)
    try:
        cmd = [exe, "-w", path, "-s", "120", "-p", "25", "-a", "120", "--", text]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
        if proc.returncode != 0 or not os.path.exists(path) or os.path.getsize(path) < 44:
            # Older espeak builds may not accept '--'.
            cmd = [exe, "-w", path, "-s", "120", "-p", "25", text]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
        if proc.returncode != 0:
            raise VoiceError("espeak failed: %s" % proc.stderr.decode("utf-8", "replace").strip())
        return read_wav(path)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


_VOWELS = set("aeiouyAEIOUYaeiouyàáâäèéêëìíîïòóôöùúûü")
_SIBILANTS = set("sSzZfFvVxXcC")


def murmur_from_text(text, rate, seed=0):
    """Pure-stdlib fallback: breathy, syllable-timed noise shaped by the text.

    Not intelligible speech. Vowels become soft breath pulses, sibilants
    become brighter hiss, and spaces/punctuation become short pauses.
    """
    rng = random.Random(seed)
    out = []
    text = text.strip()
    if not text:
        raise VoiceError("incantation text is empty")

    def noise_burst(dur, bright, amp, attack=0.03, release=0.05):
        n = max(1, int(dur * rate))
        buf = [rng.uniform(-1.0, 1.0) for _ in range(n)]
        if bright:
            buf = _highpass(buf, rate, 3000.0)
        else:
            buf = _highpass(buf, rate, 700.0)
            buf = _one_pole_lowpass(buf, rate, 3500.0)
        na = max(1, int(attack * rate))
        nr = max(1, int(release * rate))
        for i in range(n):
            g = 1.0
            if i < na:
                g *= i / float(na)
            if i > n - nr:
                g *= max(0.0, (n - i) / float(nr))
            # Slight tremolo to suggest whispered articulation.
            g *= 0.85 + 0.15 * math.sin(2 * math.pi * 7.0 * i / rate)
            buf[i] *= g * amp
        return buf

    for ch in text:
        if ch.isspace():
            out.extend([0.0] * int(0.16 * rate))
        elif ch in ",.;:!?":
            out.extend([0.0] * int(0.32 * rate))
        elif ch in _VOWELS:
            out.extend(noise_burst(rng.uniform(0.13, 0.2), False, 0.9))
        elif ch in _SIBILANTS:
            out.extend(noise_burst(rng.uniform(0.09, 0.14), True, 0.7, 0.01, 0.03))
        elif ch.isalpha():
            out.extend(noise_burst(rng.uniform(0.04, 0.07), True, 0.45, 0.008, 0.02))
        else:
            out.extend([0.0] * int(0.05 * rate))
    return normalize_peak(out, 0.9)


def load_incantation(rate, wav_path=None, text=None, prefer_espeak=True, seed=0):
    """Return (whisper_samples_at_rate, description)."""
    if wav_path:
        samples, src_rate = read_wav(wav_path)
        samples = trim_silence(samples)
        samples = resample(samples, src_rate, rate)
        return whisperize(samples, rate, seed), "recorded WAV (%s), whisper-treated" % os.path.basename(wav_path)
    if text:
        exe = find_espeak() if prefer_espeak else None
        if exe:
            samples, src_rate = espeak_to_wav(text, exe)
            samples = trim_silence(samples)
            samples = resample(samples, src_rate, rate)
            return whisperize(samples, rate, seed), "text spoken by %s, whisper-treated" % os.path.basename(exe)
        samples = murmur_from_text(text, rate, seed)
        return samples, ("stdlib murmur fallback (breathy syllable rhythm, not intelligible speech); "
                         "install espeak-ng or supply --incantation-wav for spoken words")
    return None, None
