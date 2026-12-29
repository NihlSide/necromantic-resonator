#!/usr/bin/env python3
"""necromantic-resonator: atmospheric dark-ambient sound design from sigil geometry.

Traces a drawn sigil (PNG/PNM/BMP) or a seeded procedural sigil, maps its line
angles and intersection density to frequency ratios, and renders a layered
drone session as a 16-bit stereo WAV. Standard library only; Python 3.9+.
"""

import argparse
import json
import os
import sys
import wave

from nr_image import ImageError, encode_png_gray, load_image, write_pgm
from nr_sigil import TraceError, mask_to_ascii, procedural_sigil, trace_image, trace_seed
from nr_room import AXES, RoomError, altar_partials, choose_mode, describe, mode_harmonics
from nr_synth import SynthError, render_session
from nr_voice import VoiceError, find_espeak, load_incantation

VERSION = "1.0.0"


def build_parser():
    p = argparse.ArgumentParser(
        prog="necromantic_resonator.py",
        description="Atmospheric dark-ambient drone generator driven by sigil geometry. "
                    "Pure Python standard library.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = p.add_argument_group("sigil source")
    src.add_argument("--image", help="sigil image: PNG, PNM (PBM/PGM/PPM) or BMP")
    src.add_argument("--seed", default=None,
                     help="seed for a procedural sigil when no --image is given (default: 'necromantic')")
    src.add_argument("--polarity", choices=("auto", "dark-on-light", "light-on-dark"), default="auto",
                     help="ink polarity of the drawing")
    src.add_argument("--trace-size", type=int, default=192,
                     help="longest side in pixels after downscaling for tracing")
    src.add_argument("--analyze", action="store_true",
                     help="trace the sigil, print the geometry and ratios, and exit without rendering")
    src.add_argument("--save-trace", metavar="PREFIX",
                     help="save the thresholded mask and skeleton as PREFIX_mask.pgm / PREFIX_skeleton.pgm")
    src.add_argument("--save-sigil", metavar="PNG",
                     help="save the procedural sigil (seed mode) as a PNG")
    src.add_argument("--show-trace", action="store_true", help="print an ASCII view of the traced skeleton")
    src.add_argument("--ratios-json", metavar="FILE", help="write the traced spectrum to a JSON file")

    ses = p.add_argument_group("session")
    ses.add_argument("--minutes", type=float, default=15.0,
                     help="session length in minutes (protocol is designed for 10-20)")
    ses.add_argument("--seconds", type=float, default=None,
                     help="session length in seconds (overrides --minutes; handy for previews)")
    ses.add_argument("--preview", action="store_true",
                     help="short preview: 45 seconds unless --seconds is given")
    ses.add_argument("--rate", type=int, default=16000, choices=(8000, 11025, 16000, 22050, 44100),
                     help="output sample rate; lower is faster to render")
    ses.add_argument("--thickness", type=float, default=0.5,
                     help="0.0-1.0: raises harmonic density and low-frequency weight")
    ses.add_argument("--pulse", choices=("isochronic", "monaural", "binaural", "none"), default="isochronic",
                     help="entrainment-style pulse: isochronic (amplitude pulses, works on speakers and "
                          "bone conduction), monaural (acoustic beats), binaural (needs stereo "
                          "headphones), or none")
    ses.add_argument("--theta", type=float, default=6.0, help="lowest pulse rate in Hz (4-8, theta range)")
    ses.add_argument("--start-rate", type=float, default=12.0,
                     help="pulse rate in Hz at the start and end of the session")
    ses.add_argument("--pulse-depth", type=float, default=0.6,
                     help="0-1 depth of the isochronic amplitude pulse")
    ses.add_argument("--am-depth", type=float, default=0.25,
                     help="0-0.8 depth of the slow breathing amplitude modulation")
    ses.add_argument("--sub-bass", dest="sub_bass", action="store_true", default=True,
                     help="include the low undertone (default)")
    ses.add_argument("--no-sub-bass", dest="sub_bass", action="store_false",
                     help="remove the low undertone")
    ses.add_argument("--peak", type=float, default=None,
                     help="peak normalisation target, 0.05-0.89 (default 0.70, about -3 dBFS; "
                          "apartment preset default 0.35)")
    ses.add_argument("--apartment", action="store_true",
                     help="quiet/apartment preset: lower output ceiling (0.35), reduced bass, no sub "
                          "undertone. It lowers level and bass; it does not make playback inaudible "
                          "to neighbours.")
    ses.add_argument("--drone", dest="drone", action="store_true", default=True,
                     help="render the main drone file (default)")
    ses.add_argument("--no-drone", dest="drone", action="store_false",
                     help="skip the main drone file (render only the extra layers)")

    bl = p.add_argument_group("binaural layer (separate file for stereo headphones)")
    bl.add_argument("--binaural-layer", action="store_true",
                    help="also render a separate binaural file: one sigil-derived carrier tone per ear, "
                         "beat ramping from alpha down into theta")
    bl.add_argument("--binaural-output", default=None,
                    help="path for the binaural layer (default: OUTPUT with _binaural suffix)")
    bl.add_argument("--alpha", type=float, default=10.0,
                    help="binaural beat at the start of the ramp, Hz (alpha, around 10)")
    bl.add_argument("--binaural-theta", type=float, default=6.0,
                    help="binaural beat at the end of the ramp, Hz (theta, 4-7)")
    bl.add_argument("--ramp-portion", type=float, default=1.0,
                    help="fraction of the session spent gliding from alpha to theta (1.0 = whole session)")
    bl.add_argument("--binaural-carrier", type=float, default=None,
                    help="carrier frequency in Hz (default: the sigil root, about 82-98 Hz)")

    al = p.add_argument_group("standing-wave altar layer (separate file for two opposite-wall transducers)")
    al.add_argument("--altar-layer", action="store_true",
                    help="also render a separate stereo altar file from axial room modes")
    al.add_argument("--altar-output", default=None,
                    help="path for the altar layer (default: OUTPUT with _altar suffix)")
    al.add_argument("--room-length", type=float, default=None, help="room length in metres")
    al.add_argument("--room-width", type=float, default=None, help="room width in metres")
    al.add_argument("--room-height", type=float, default=None, help="room height in metres")
    al.add_argument("--altar-axis", choices=AXES, default="length",
                    help="which pair of opposite walls the transducers are on")
    al.add_argument("--altar-position", type=float, default=None,
                    help="altar distance in metres from the first wall along --altar-axis")
    al.add_argument("--speed-of-sound", type=float, default=343.0, help="speed of sound in m/s")

    inc = p.add_argument_group("incantation")
    inc.add_argument("--incantation-wav", help="your own recording (PCM WAV) to weave in as a whisper layer")
    inc.add_argument("--incantation-text", help="text to speak with espeak-ng/espeak if installed, "
                                               "otherwise rendered as a non-intelligible breathy murmur")
    inc.add_argument("--incantation-file", help="read incantation text from a UTF-8 text file")
    inc.add_argument("--no-espeak", action="store_true", help="do not use espeak even if installed")
    inc.add_argument("--whisper-level", type=float, default=0.22,
                     help="whisper layer level relative to the drone (0-1)")
    inc.add_argument("--whisper-repeats", type=int, default=None,
                     help="how many times to repeat the whisper (default: automatic)")

    out = p.add_argument_group("output")
    out.add_argument("-o", "--output", default="resonator_session.wav", help="output WAV path")
    out.add_argument("--quiet", action="store_true", help="suppress progress output")
    out.add_argument("--version", action="version", version="necromantic-resonator " + VERSION)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    log = (lambda *a: None) if args.quiet else (lambda *a: print(*a))

    if not (0.0 <= args.thickness <= 1.0):
        print("error: --thickness must be between 0 and 1", file=sys.stderr)
        return 2
    if args.trace_size < 32 or args.trace_size > 1024:
        print("error: --trace-size must be between 32 and 1024", file=sys.stderr)
        return 2

    # ---- trace the sigil -------------------------------------------------
    try:
        if args.image:
            img = load_image(args.image, max_side=args.trace_size)
            spec, mask, skel = trace_image(img, args.polarity, os.path.basename(args.image))
        else:
            seed = args.seed if args.seed is not None else "necromantic"
            img = procedural_sigil(seed, size=min(args.trace_size, 256))
            spec, mask, skel = trace_image(img, "dark-on-light", "seed:%s" % seed)
            if args.save_sigil:
                with open(args.save_sigil, "wb") as fh:
                    fh.write(encode_png_gray(img))
    except (ImageError, TraceError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1

    if args.save_trace:
        from nr_image import GrayImage
        w, h = img.width, img.height
        write_pgm(args.save_trace + "_mask.pgm", GrayImage(w, h, bytearray(0 if m else 255 for m in mask)))
        write_pgm(args.save_trace + "_skeleton.pgm", GrayImage(w, h, bytearray(0 if m else 255 for m in skel)))
    if args.ratios_json:
        with open(args.ratios_json, "w") as fh:
            json.dump(spec, fh, indent=2)

    log("Sigil source: %s" % spec["source"])
    log("  traced at %dx%d, polarity %s, ink %.1f%%" % (
        spec["traced_size"][0], spec["traced_size"][1], spec["polarity"], 100 * spec["ink_fraction"]))
    log("  junctions %d (crossings %d), endpoints %d, line segments %d" % (
        spec["junctions"], spec["crossings"], spec["endpoints"], spec["segments"]))
    log("  junction density %.2f per 100 skeleton px, orientation entropy %.2f" % (
        spec["junction_density"], spec["orientation_entropy"]))
    log("  root %.2f Hz, signature %s" % (spec["root_hz"], spec["signature"]))
    log("  ratios from line angles: %s" % ", ".join(
        "%s (%.0f%%)" % (v["ratio"], 100 * v["weight"]) for v in spec["voices"]))
    if args.show_trace:
        log(mask_to_ascii(skel, img.width, img.height))
    if args.analyze:
        if args.quiet:
            print(json.dumps(spec, indent=2))
        return 0

    # ---- duration --------------------------------------------------------
    if args.seconds is not None:
        duration = args.seconds
    elif args.preview:
        duration = 45.0
    else:
        duration = args.minutes * 60.0
    if duration < 1.0:
        print("error: duration must be at least 1 second", file=sys.stderr)
        return 2
    if not args.preview and args.seconds is None and not (10.0 <= args.minutes <= 20.0):
        log("note: the session protocol is designed for 10-20 minutes; rendering %.1f minutes anyway."
            % args.minutes)

    # ---- sub-bass toggle -------------------------------------------------
    if not args.sub_bass:
        spec = dict(spec)
        spec["_no_sub"] = True

    # ---- incantation -----------------------------------------------------
    whisper = None
    text = args.incantation_text
    if args.incantation_file:
        try:
            with open(args.incantation_file, "r", encoding="utf-8") as fh:
                text = fh.read()
        except OSError as exc:
            print("error: cannot read %s: %s" % (args.incantation_file, exc), file=sys.stderr)
            return 1
    if args.incantation_wav or text:
        try:
            seed_int = int(spec["signature"][:8], 16)
            whisper, desc = load_incantation(args.rate, args.incantation_wav, text,
                                             prefer_espeak=not args.no_espeak, seed=seed_int)
        except VoiceError as exc:
            print("error: %s" % exc, file=sys.stderr)
            return 1
        log("Incantation: %s (%.1fs)" % (desc, len(whisper) / float(args.rate)))
    elif not args.no_espeak and find_espeak() is None:
        pass

    # ---- presets and output paths ----------------------------------------
    peak = args.peak
    reduce_bass = False
    if args.apartment:
        reduce_bass = True
        if peak is None:
            peak = 0.35
        spec = dict(spec)
        spec["_no_sub"] = True
        log("Apartment preset: peak ceiling %.2f, reduced bass, no sub undertone. "
            "This lowers level and bass but does not make playback inaudible to neighbours." % peak)
    if peak is None:
        peak = 0.70

    base, ext = os.path.splitext(args.output)
    ext = ext or ".wav"
    binaural_path = args.binaural_output or (base + "_binaural" + ext)
    altar_path = args.altar_output or (base + "_altar" + ext)

    if not (args.drone or args.binaural_layer or args.altar_layer):
        print("error: nothing to render (--no-drone without --binaural-layer or --altar-layer)",
              file=sys.stderr)
        return 2

    altar_info = None
    if args.altar_layer:
        dims = {"length": args.room_length, "width": args.room_width, "height": args.room_height}
        span = dims[args.altar_axis]
        if span is None or args.altar_position is None:
            print("error: --altar-layer needs --room-%s and --altar-position" % args.altar_axis,
                  file=sys.stderr)
            return 2
        for name, val in dims.items():
            if val is not None and not (0.5 <= val <= 100.0):
                print("error: --room-%s must be between 0.5 and 100 metres" % name, file=sys.stderr)
                return 2
        try:
            chosen = choose_mode(span, args.altar_position, spec, args.thickness, c=args.speed_of_sound)
        except RoomError as exc:
            print("error: %s" % exc, file=sys.stderr)
            return 2
        harmonics = mode_harmonics(chosen, args.thickness, args.rate)
        altar_info = (chosen, harmonics)
        print(describe(chosen, harmonics, args.altar_axis))

    if args.binaural_layer:
        if not (4.0 <= args.binaural_theta <= 7.0):
            print("error: --binaural-theta must be within 4-7 Hz", file=sys.stderr)
            return 2
        if args.alpha <= args.binaural_theta:
            print("error: --alpha must be above --binaural-theta", file=sys.stderr)
            return 2
        if not (0.05 <= args.ramp_portion <= 1.0):
            print("error: --ramp-portion must be between 0.05 and 1.0", file=sys.stderr)
            return 2

    # ---- render ----------------------------------------------------------
    import math

    def summarise(path, report, label):
        with wave.open(path, "rb") as wf:
            frames = wf.getnframes()
        size_mb = os.path.getsize(path) / 1048576.0
        speed = duration / report.elapsed if report.elapsed > 0 else 0
        log("Done (%s): %s (%.1fs, %d frames, %.1f MB)" % (
            label, path, frames / float(args.rate), frames, size_mb))
        log("  peak %.3f (%.1f dBFS), RMS %.3f, clipped samples %d, lowest partial %.1f Hz" % (
            report.peak, 20 * math.log10(max(report.peak, 1e-9)), report.rms,
            report.clipped, report.min_partial_hz))
        log("  rendered in %.1fs (%.1fx real time), loops synthesised: %d" % (
            report.elapsed, speed, report.loops_rendered))
        if report.whisper_starts:
            log("  whisper layer starts at: %s s" % ", ".join("%.1f" % x for x in report.whisper_starts))

    try:
        if args.drone:
            log("Rendering drone %.1fs at %d Hz, pulse=%s, thickness=%.2f, theta=%.1f Hz -> %s" % (
                duration, args.rate, args.pulse, args.thickness, args.theta, args.output))
            report = render_session(
                args.output, spec, duration, sample_rate=args.rate, thickness=args.thickness,
                mode=args.pulse, theta=args.theta, start_rate=args.start_rate,
                pulse_depth=max(0.0, min(1.0, args.pulse_depth)), am_depth=args.am_depth,
                whisper=whisper, whisper_level=max(0.0, min(1.0, args.whisper_level)),
                whisper_repeats=args.whisper_repeats, peak_target=peak,
                progress=not args.quiet, reduce_bass=reduce_bass)
            summarise(args.output, report, "drone")
            log("  pulse rate: %.1f Hz -> %.1f Hz (theta) -> %.1f Hz" % (
                args.start_rate, args.theta if args.pulse != "none" else args.start_rate, args.start_rate))

        if args.binaural_layer:
            carrier = args.binaural_carrier if args.binaural_carrier else spec["root_hz"]
            if carrier < 30.0:
                print("error: binaural carrier must be at least 30 Hz", file=sys.stderr)
                return 2
            log("Rendering binaural layer: carrier %.2f Hz, beat %.1f Hz -> %.1f Hz over %.0f%% of "
                "%.1fs -> %s" % (carrier, args.alpha, args.binaural_theta, 100 * args.ramp_portion,
                                 duration, binaural_path))
            log("  Binaural beats need stereo headphones. They do not work well through speakers or "
                "wall-mounted transducers.")
            report = render_session(
                binaural_path, spec, duration, sample_rate=args.rate, thickness=args.thickness,
                mode="binaural-ramp", theta=args.binaural_theta, start_rate=args.alpha,
                am_depth=args.am_depth, whisper=whisper,
                whisper_level=max(0.0, min(1.0, args.whisper_level)),
                whisper_repeats=args.whisper_repeats, peak_target=peak,
                progress=not args.quiet, ramp_fraction=args.ramp_portion,
                partials_override=[(carrier, 0.8, 0.0)], reduce_bass=False)
            summarise(binaural_path, report, "binaural, headphones")

        if altar_info is not None:
            chosen, harmonics = altar_info
            partials, signs = altar_partials(harmonics)
            log("Rendering altar layer -> %s (left = first wall transducer, right = opposite wall)"
                % altar_path)
            report = render_session(
                altar_path, spec, duration, sample_rate=args.rate, thickness=args.thickness,
                mode="altar", theta=args.theta, start_rate=args.start_rate,
                am_depth=args.am_depth * 0.5, peak_target=peak, progress=not args.quiet,
                partials_override=partials, right_signs=signs, reduce_bass=reduce_bass)
            summarise(altar_path, report, "altar, opposite-wall transducers")
    except SynthError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    log("Start playback at low volume. Do not listen while driving or operating machinery.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
