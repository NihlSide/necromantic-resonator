"""Unit tests for necromantic-resonator. Run: python3 -m unittest discover -s tests -v"""

import array
import math
import os
import struct
import sys
import tempfile
import unittest
import wave
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import nr_image  # noqa: E402
import nr_synth  # noqa: E402
from nr_image import GrayImage, ImageError, decode_bmp, decode_png, decode_pnm, encode_png_gray, load_image  # noqa: E402
from nr_sigil import TraceError, binarize, procedural_sigil, trace_image, trace_seed  # noqa: E402
from nr_synth import design_partials, pulse_rate_at, render_session  # noqa: E402
from nr_voice import VoiceError, murmur_from_text, read_wav, whisperize  # noqa: E402


def invert(img):
    return GrayImage(img.width, img.height, bytearray(255 - p for p in img.pixels))


def png_rgb(img, color_type=2, filters=True):
    """Encode grayscale content as an RGB (or RGBA) PNG, optionally using all filter types."""
    ch = 3 if color_type == 2 else 4
    rows = []
    for y in range(img.height):
        row = bytearray()
        for x in range(img.width):
            v = img.pixels[y * img.width + x]
            row += bytes((v, v, v))
            if ch == 4:
                row.append(255)
        rows.append(row)
    stride = img.width * ch
    raw = bytearray()
    prev = bytearray(stride)
    for y, row in enumerate(rows):
        ft = (y % 5) if filters else 0
        enc = bytearray(row)
        if ft == 1:
            for i in range(stride - 1, ch - 1, -1):
                enc[i] = (row[i] - row[i - ch]) & 0xFF
        elif ft == 2:
            for i in range(stride):
                enc[i] = (row[i] - prev[i]) & 0xFF
        elif ft == 3:
            for i in range(stride):
                left = row[i - ch] if i >= ch else 0
                enc[i] = (row[i] - ((left + prev[i]) >> 1)) & 0xFF
        elif ft == 4:
            for i in range(stride):
                a = row[i - ch] if i >= ch else 0
                b = prev[i]
                c = prev[i - ch] if i >= ch else 0
                enc[i] = (row[i] - nr_image._paeth(a, b, c)) & 0xFF
        raw.append(ft)
        raw += enc
        prev = row

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", img.width, img.height, 8, color_type, 0, 0, 0)
    return nr_image.PNG_SIGNATURE + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")


def bmp24(img):
    w, h = img.width, img.height
    stride = ((w * 3 + 3) // 4) * 4
    pixels = bytearray()
    for y in range(h - 1, -1, -1):
        row = bytearray()
        for x in range(w):
            v = img.pixels[y * w + x]
            row += bytes((v, v, v))
        row += bytes(stride - len(row))
        pixels += row
    offset = 54
    header = b"BM" + struct.pack("<IHHI", offset + len(pixels), 0, 0, offset)
    dib = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(pixels), 2835, 2835, 0, 0)
    return header + dib + bytes(pixels)


def read_samples(path):
    with wave.open(path, "rb") as wf:
        params = wf.getparams()
        raw = wf.readframes(wf.getnframes())
    a = array.array("h")
    a.frombytes(raw)
    if sys.byteorder != "little":
        a.byteswap()
    return params, a


class ImageTests(unittest.TestCase):
    def setUp(self):
        self.sig = procedural_sigil("test-sigil", size=120)

    def test_png_gray_roundtrip(self):
        data = encode_png_gray(self.sig)
        img = decode_png(data, max_side=1000)
        self.assertEqual((img.width, img.height), (120, 120))
        self.assertEqual(bytes(img.pixels), bytes(self.sig.pixels))

    def test_png_rgb_all_filters_and_rgba(self):
        for ct in (2, 6):
            img = decode_png(png_rgb(self.sig, ct, filters=True), max_side=1000)
            self.assertEqual(bytes(img.pixels), bytes(self.sig.pixels), "colour type %d" % ct)

    def test_png_downscale(self):
        img = decode_png(encode_png_gray(self.sig), max_side=48)
        self.assertEqual(max(img.width, img.height), 48)

    def test_pgm_and_ppm(self):
        w, h = self.sig.width, self.sig.height
        pgm = b"P5\n# comment\n%d %d\n255\n" % (w, h) + bytes(self.sig.pixels)
        img = decode_pnm(pgm, max_side=1000)
        self.assertEqual(bytes(img.pixels), bytes(self.sig.pixels))
        ppm = b"P6\n%d %d\n255\n" % (w, h) + b"".join(bytes((v, v, v)) for v in self.sig.pixels)
        img = decode_pnm(ppm, max_side=1000)
        self.assertEqual(bytes(img.pixels), bytes(self.sig.pixels))
        ascii_pgm = b"P2\n%d %d\n255\n" % (w, h) + b" ".join(str(v).encode() for v in self.sig.pixels)
        img = decode_pnm(ascii_pgm, max_side=1000)
        self.assertEqual(bytes(img.pixels), bytes(self.sig.pixels))

    def test_bmp(self):
        img = decode_bmp(bmp24(self.sig), max_side=1000)
        self.assertEqual(bytes(img.pixels), bytes(self.sig.pixels))

    def test_jpeg_and_heic_rejected_with_hint(self):
        with tempfile.TemporaryDirectory() as d:
            jp = os.path.join(d, "photo.jpg")
            with open(jp, "wb") as fh:
                fh.write(b"\xff\xd8\xff\xe0" + b"\x00" * 20)
            with self.assertRaises(ImageError) as cm:
                load_image(jp)
            self.assertIn("Convert Image", str(cm.exception))
            hp = os.path.join(d, "photo.heic")
            with open(hp, "wb") as fh:
                fh.write(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 20)
            with self.assertRaises(ImageError) as cm:
                load_image(hp)
            self.assertIn("HEIC", str(cm.exception))


class TraceTests(unittest.TestCase):
    def test_polarity_detection(self):
        sig = procedural_sigil("polarity", size=140)
        mask_a, pol_a, _ = binarize(sig)
        mask_b, pol_b, _ = binarize(invert(sig))
        self.assertEqual(pol_a, "dark-on-light")
        self.assertEqual(pol_b, "light-on-dark")
        agree = sum(1 for a, b in zip(mask_a, mask_b) if a == b) / float(len(mask_a))
        self.assertGreater(agree, 0.98)

    def test_polarity_override(self):
        sig = procedural_sigil("polarity", size=100)
        # Forcing the wrong polarity makes the background count as ink.
        with self.assertRaises(TraceError):
            binarize(invert(sig), "dark-on-light")
        _, pol, _ = binarize(invert(sig), "light-on-dark")
        self.assertEqual(pol, "light-on-dark")

    def test_deterministic(self):
        a, _, _, _ = trace_seed("same")
        b, _, _, _ = trace_seed("same")
        self.assertEqual(a, b)

    def test_different_seeds_differ(self):
        sigs = set(trace_seed(s)[0]["signature"] for s in ("a", "b", "c", "d", "e"))
        self.assertGreater(len(sigs), 1)

    def test_image_and_seed_share_pipeline(self):
        img = procedural_sigil("shared", size=160)
        a, _, _ = trace_image(img, "auto", "img")
        b, _, _, _ = trace_seed("shared")
        self.assertEqual([v["ratio"] for v in a["voices"]], [v["ratio"] for v in b["voices"]])

    def test_blank_image_errors(self):
        blank = GrayImage(64, 64, bytearray([255] * 4096))
        with self.assertRaises(TraceError):
            trace_image(blank)

    def test_angles_map_to_ratios(self):
        # A drawing of horizontal and vertical strokes should yield ratios
        # from both ends of the angle range.
        w = h = 120
        px = bytearray([255] * (w * h))
        for x in range(15, 105):
            for t in range(2):
                px[(30 + t) * w + x] = 0
                px[(90 + t) * w + x] = 0
        for y in range(15, 105):
            for t in range(2):
                px[y * w + 40 + t] = 0
                px[y * w + 80 + t] = 0
        spec, _, _ = trace_image(GrayImage(w, h, px))
        ratios = [v["ratio"] for v in spec["voices"]]
        self.assertIn("1/1", ratios)
        # 90 degrees (vertical) falls in the middle of the 0-180 degree
        # mapping, which is the 2/1 ratio.
        self.assertIn("2/1", ratios)
        self.assertGreaterEqual(spec["junctions"], 4)


class SessionTests(unittest.TestCase):
    def test_pulse_curve_reaches_theta_and_returns(self):
        d = 900.0
        self.assertAlmostEqual(pulse_rate_at(0, d, 6.0, 12.0), 12.0)
        self.assertAlmostEqual(pulse_rate_at(d * 0.5, d, 6.0, 12.0), 6.0)
        self.assertAlmostEqual(pulse_rate_at(d, d, 6.0, 12.0), 12.0)
        mid_descent = pulse_rate_at(d * 0.23, d, 6.0, 12.0)
        self.assertTrue(6.0 < mid_descent < 12.0)
        prev = None
        for k in range(0, 39):
            v = pulse_rate_at(d * k / 100.0, d, 6.0, 12.0)
            if prev is not None:
                self.assertLessEqual(v, prev + 1e-9)
            prev = v

    def test_partials_respect_floor_and_thickness(self):
        spec, _, _, _ = trace_seed("thickness")
        thin = design_partials(spec, 0.0, 16000)
        thick = design_partials(spec, 1.0, 16000)
        self.assertGreater(len(thick), len(thin))
        for f, _, _ in thick + thin:
            self.assertGreaterEqual(f, nr_synth.MIN_SYNTH_HZ)
        low_thin = sum(a for f, a, _ in thin if f < 100)
        low_thick = sum(a for f, a, _ in thick if f < 100)
        self.assertGreater(low_thick, low_thin)

    def _render(self, name, **kw):
        spec, _, _, _ = trace_seed("render")
        d = tempfile.mkdtemp()
        path = os.path.join(d, name)
        args = dict(sample_rate=8000, progress=False)
        args.update(kw)
        rep = render_session(path, spec, args.pop("duration", 8.0), **args)
        return path, rep

    def test_wav_format_peak_fades_and_content(self):
        for mode in ("isochronic", "binaural", "monaural", "none"):
            path, rep = self._render(mode + ".wav", mode=mode, thickness=0.8)
            params, a = read_samples(path)
            self.assertEqual(params.nchannels, 2)
            self.assertEqual(params.sampwidth, 2)
            self.assertEqual(params.framerate, 8000)
            self.assertEqual(params.nframes, 8 * 8000)
            peak = max(abs(v) for v in a) / 32768.0
            self.assertLessEqual(peak, 0.89)
            self.assertGreater(peak, 0.3)
            self.assertEqual(rep.clipped, 0)
            self.assertLess(max(abs(v) for v in a[:20]), 200, "fade-in should start near silence")
            self.assertLess(max(abs(v) for v in a[-20:]), 200, "fade-out should end near silence")
            mid = a[len(a) // 2 - 8000: len(a) // 2 + 8000]
            rms = math.sqrt(sum(v * v for v in mid) / len(mid)) / 32768.0
            self.assertGreater(rms, 0.02, "middle of session should not be silent")

    def test_binaural_channels_differ(self):
        path, _ = self._render("bin.wav", mode="binaural")
        _, a = read_samples(path)
        left = a[0::2]
        right = a[1::2]
        self.assertNotEqual(list(left), list(right))
        path, _ = self._render("iso.wav", mode="isochronic")
        _, a = read_samples(path)
        # Isochronic keeps both channels essentially the same apart from subtle panning.
        diff = sum(abs(l - r) for l, r in zip(a[0::2], a[1::2]))
        total = sum(abs(l) for l in a[0::2]) or 1
        self.assertLess(diff / total, 0.6)

    def test_loop_is_seamless(self):
        spec, _, _, _ = trace_seed("seam")
        partials = design_partials(spec, 0.6, 8000)
        length = nr_synth.choose_loop_length(8000, 4.0)
        left, right = nr_synth.render_loop(partials, 8000, length, "binaural", 6.0)
        for ch in (left, right):
            step = max(abs(ch[i + 1] - ch[i]) for i in range(0, 2000))
            wrap = abs(ch[0] - ch[-1])
            self.assertLessEqual(wrap, step * 1.5 + 1e-6)

    def test_whisper_layer_mixes_without_clipping(self):
        rate = 8000
        murmur = murmur_from_text("ash and ember, hollow bell", rate, seed=3)
        self.assertGreater(len(murmur), rate // 2)
        path, rep = self._render("wh.wav", whisper=murmur, duration=12.0)
        _, a = read_samples(path)
        self.assertEqual(rep.clipped, 0)
        self.assertLessEqual(max(abs(v) for v in a) / 32768.0, 0.89)
        self.assertTrue(rep.whisper_starts)

    def test_invalid_options(self):
        spec, _, _, _ = trace_seed("bad")
        with self.assertRaises(nr_synth.SynthError):
            render_session(os.devnull, spec, 5, theta=3.0, progress=False)
        with self.assertRaises(nr_synth.SynthError):
            render_session(os.devnull, spec, 5, mode="weird", progress=False)


class VoiceTests(unittest.TestCase):
    def test_read_wav_and_whisperize(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "voice.wav")
            rate = 22050
            frames = array.array("h")
            for n in range(rate):
                t = n / float(rate)
                env = 0.5 + 0.5 * math.sin(2 * math.pi * 3 * t)
                v = env * (0.5 * math.sin(2 * math.pi * 140 * t) + 0.2 * math.sin(2 * math.pi * 280 * t))
                s = int(v * 30000)
                frames.append(s)
                frames.append(s // 2)
            with wave.open(p, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(rate)
                wf.writeframes(frames.tobytes())
            samples, sr = read_wav(p)
            self.assertEqual(sr, rate)
            self.assertEqual(len(samples), rate)
            w = whisperize(samples, sr)
            self.assertEqual(len(w), len(samples))
            self.assertLessEqual(max(abs(v) for v in w), 1.0)
            # Low-frequency energy should be reduced relative to the original.
            def low_ratio(x):
                lp = nr_voice_lowpass(x, sr, 300.0)
                return sum(v * v for v in lp) / (sum(v * v for v in x) or 1)
            self.assertLess(low_ratio(w), low_ratio(samples))

    def test_non_wav_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.m4a")
            with open(p, "wb") as fh:
                fh.write(b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 16)
            with self.assertRaises(VoiceError):
                read_wav(p)


def nr_voice_lowpass(x, rate, cutoff):
    from nr_voice import _one_pole_lowpass
    return _one_pole_lowpass(x, rate, cutoff)


if __name__ == "__main__":
    unittest.main()
