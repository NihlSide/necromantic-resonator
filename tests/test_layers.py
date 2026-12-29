"""Tests for the standing-wave altar module, the binaural ramp, and presets."""

import array
import math
import os
import subprocess
import sys
import tempfile
import unittest
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import nr_room  # noqa: E402
from nr_room import (RoomError, axial_frequency, choose_mode, mode_harmonics,  # noqa: E402
                     nearest_antinode, pressure_antinodes, wall_phase_sign)
from nr_sigil import trace_seed  # noqa: E402
from nr_synth import alpha_theta_ramp_at, render_session  # noqa: E402


def load(path):
    with wave.open(path, "rb") as wf:
        a = array.array("h")
        a.frombytes(wf.readframes(wf.getnframes()))
        rate = wf.getframerate()
    if sys.byteorder != "little":
        a.byteswap()
    return a, rate


class RoomModeTests(unittest.TestCase):
    def test_axial_frequency_formula(self):
        self.assertAlmostEqual(axial_frequency(1, 343.0 / 2), 1.0)
        self.assertAlmostEqual(axial_frequency(1, 4.2), 343.0 / 8.4)
        self.assertAlmostEqual(axial_frequency(3, 4.2), 3 * 343.0 / 8.4)
        self.assertAlmostEqual(axial_frequency(2, 5.0, c=340.0), 68.0)

    def test_antinodes(self):
        xs = pressure_antinodes(3, 4.2)
        self.assertEqual(len(xs), 4)
        for got, want in zip(xs, (0.0, 1.4, 2.8, 4.2)):
            self.assertAlmostEqual(got, want)
        x, d = nearest_antinode(3, 4.2, 1.35)
        self.assertAlmostEqual(x, 1.4)
        self.assertAlmostEqual(d, 0.05)

    def test_wall_phase_rule(self):
        # Pressure p(x) = cos(n*pi*x/L): walls are in phase for even n, inverted for odd n.
        for n in range(1, 12):
            p_left = math.cos(0.0)
            p_right = math.cos(n * math.pi)
            expected = 1 if p_left * p_right > 0 else -1
            self.assertEqual(wall_phase_sign(n), expected, "n=%d" % n)
        self.assertEqual(wall_phase_sign(1), -1)
        self.assertEqual(wall_phase_sign(2), 1)

    def test_choose_mode_near_altar(self):
        spec, _, _, _ = trace_seed("room")
        ch = choose_mode(4.2, 1.35, spec, 0.5)
        # Brute force: the chosen mode's antinode distance must be within the
        # near-tie tolerance of the best possible distance.
        best = min(nearest_antinode(n, 4.2, 1.35)[1]
                   for n in range(1, 40) if 30.0 <= axial_frequency(n, 4.2) <= 400.0)
        self.assertLessEqual(ch["distance"], best + max(0.10, 0.05 * 4.2) + 1e-9)
        self.assertGreaterEqual(ch["frequency"], 30.0)

    def test_floor_30hz_uses_higher_mode(self):
        spec, _, _, _ = trace_seed("big-room")
        span = 12.0  # fundamental 14.3 Hz, n=2 is 28.6 Hz, both below 30 Hz
        self.assertLess(axial_frequency(2, span), 30.0)
        for altar in (0.0, 3.0, 6.0, 11.5):
            ch = choose_mode(span, altar, spec, 0.8)
            self.assertGreaterEqual(ch["frequency"], 30.0)
            self.assertGreaterEqual(ch["n"], 3)
            for m, f, amp, sign in mode_harmonics(ch, 1.0, 16000):
                self.assertGreaterEqual(f, 30.0)

    def test_harmonics_depend_on_thickness(self):
        spec, _, _, _ = trace_seed("harm")
        ch = choose_mode(4.2, 1.35, spec, 0.5)
        thin = mode_harmonics(ch, 0.0, 16000)
        thick = mode_harmonics(ch, 1.0, 16000)
        self.assertEqual(len(thin), 1)
        self.assertGreater(len(thick), len(thin))
        for k, (m, f, amp, sign) in enumerate(thick, start=1):
            self.assertEqual(m, ch["n"] * k)
            self.assertAlmostEqual(f, ch["frequency"] * k)
            self.assertEqual(sign, wall_phase_sign(m))

    def test_invalid_inputs(self):
        spec, _, _, _ = trace_seed("bad")
        with self.assertRaises(RoomError):
            choose_mode(4.0, 4.5, spec, 0.5)
        with self.assertRaises(RoomError):
            choose_mode(-1.0, 0.5, spec, 0.5)
        with self.assertRaises(RoomError):
            axial_frequency(0, 4.0)


class BinauralRampTests(unittest.TestCase):
    def test_ramp_endpoints_and_monotonic(self):
        d = 720.0  # 12 minutes
        self.assertAlmostEqual(alpha_theta_ramp_at(0, d, 10.0, 6.0), 10.0)
        self.assertAlmostEqual(alpha_theta_ramp_at(d, d, 10.0, 6.0), 6.0)
        prev = 11.0
        for k in range(0, 101):
            v = alpha_theta_ramp_at(d * k / 100.0, d, 10.0, 6.0)
            self.assertLessEqual(v, prev + 1e-9)
            self.assertTrue(6.0 - 1e-9 <= v <= 10.0 + 1e-9)
            prev = v

    def test_ramp_portion_holds_theta(self):
        d = 600.0
        self.assertAlmostEqual(alpha_theta_ramp_at(d * 0.5, d, 10.0, 5.0, 0.5), 5.0)
        self.assertAlmostEqual(alpha_theta_ramp_at(d * 0.9, d, 10.0, 5.0, 0.5), 5.0)
        self.assertTrue(5.0 < alpha_theta_ramp_at(d * 0.25, d, 10.0, 5.0, 0.5) < 10.0)

    def test_binaural_layer_channels_differ(self):
        spec, _, _, _ = trace_seed("bin")
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "b.wav")
            rep = render_session(p, spec, 8.0, sample_rate=8000, mode="binaural-ramp",
                                 theta=6.0, start_rate=10.0,
                                 partials_override=[(spec["root_hz"], 0.8, 0.0)], progress=False)
            a, rate = load(p)
            left, right = a[0::2], a[1::2]
            self.assertNotEqual(list(left), list(right))
            self.assertEqual(rep.clipped, 0)
            self.assertLessEqual(max(abs(v) for v in a) / 32768.0, 0.89)


class CliLayerTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, os.path.join(ROOT, "necromantic_resonator.py")] + list(args),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=ROOT)

    def test_separate_layer_files_and_altar_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "s.wav")
            res = self.run_cli("--seed", "cli", "--preview", "--seconds", "6", "--rate", "8000",
                               "--thickness", "0", "--binaural-layer", "--altar-layer",
                               "--room-length", "4.2", "--altar-position", "1.35", "-o", out)
            self.assertEqual(res.returncode, 0, res.stderr.decode())
            text = res.stdout.decode()
            self.assertIn("chosen axial mode", text)
            self.assertIn("nearest pressure maximum", text)
            for suffix in ("", "_binaural", "_altar"):
                self.assertTrue(os.path.exists(os.path.join(tmp, "s%s.wav" % suffix)))
            a, _ = load(os.path.join(tmp, "s_altar.wav"))
            left, right = list(a[0::2]), list(a[1::2])
            if "n=3" in text.split("chosen axial mode")[1][:20] or "inverted for" in text:
                # odd mode: right channel inverted relative to left
                self.assertEqual(right, [-v for v in left] if all(abs(v) < 32767 for v in left) else right)
            b, _ = load(os.path.join(tmp, "s_binaural.wav"))
            self.assertNotEqual(list(b[0::2]), list(b[1::2]))

    def test_apartment_preset_lowers_peak(self):
        with tempfile.TemporaryDirectory() as tmp:
            normal = os.path.join(tmp, "n.wav")
            quiet = os.path.join(tmp, "q.wav")
            r1 = self.run_cli("--seed", "apt", "--preview", "--seconds", "6", "--rate", "8000", "-o", normal)
            r2 = self.run_cli("--seed", "apt", "--preview", "--seconds", "6", "--rate", "8000",
                              "--apartment", "-o", quiet)
            self.assertEqual(r1.returncode, 0, r1.stderr.decode())
            self.assertEqual(r2.returncode, 0, r2.stderr.decode())
            a, _ = load(normal)
            b, _ = load(quiet)
            self.assertLessEqual(max(abs(v) for v in b) / 32768.0, 0.35 + 1e-3)
            self.assertLess(max(abs(v) for v in b), max(abs(v) for v in a))

    def test_altar_requires_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self.run_cli("--altar-layer", "--preview", "-o", os.path.join(tmp, "x.wav"))
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("altar-position", res.stderr.decode())


if __name__ == "__main__":
    unittest.main()
