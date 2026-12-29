# necromantic-resonator

An atmospheric **dark-ambient sound design tool** written in pure Python 3
(standard library only, no pip packages). It traces the geometry of a drawn
sigil, turns the line angles and intersection density into frequency ratios,
and renders layered drones as a 16-bit stereo WAV.

It is built to run on Alpine Linux inside **iSH on iPhone/iPad**, and it also
runs on any desktop with Python 3.9 or newer.

> This tool generates sound. It does not amplify supernatural energy, and it
> does not reliably induce altered states. Research on binaural beats and
> brainwave entrainment is mixed, with studies reporting both small effects
> and no effect. Treat the output as dark-ambient music and sound design.

## Features

- **Photo-to-sigil tracing.** Loads a PNG, PNM (PBM/PGM/PPM) or BMP image of a
  drawn sigil, flattens uneven lighting, thresholds it (dark ink on light
  paper or light ink on a dark background, detected automatically), thins the
  lines to a skeleton, and measures line angles, junctions and crossings.
- **Geometry to frequency ratios.** Line angles are mapped deterministically
  onto just-intonation ratios; junction density sets the root pitch
  (about 82-98 Hz). The same image always gives the same ratios.
- **Seed mode.** Without an image, a procedural sigil is drawn from a text
  seed and traced through the same pipeline.
- **Resonance engine.** Layered drone harmonics from those ratios, a low
  undertone, slow breathing amplitude modulation, and an optional pulse.
- **Thickness control** (`--thickness 0..1`) raises harmonic density and
  low-frequency weight.
- **Session protocol.** A 10-20 minute session (default 15) whose pulse rate
  starts around 12 Hz, glides down into the theta range (4-8 Hz), holds, and
  glides back up. `--preview` renders a short 45-second version.
- **Pulse styles.** `isochronic` (amplitude pulses, default), `monaural`
  (both tones in both channels), `binaural` (one tone per ear), or `none`.
- **Separate binaural layer** (`--binaural-layer`): its own file for stereo
  headphones, with a sigil-derived carrier and a slow one-way ramp from alpha
  (about 10 Hz) down into theta (4-7 Hz).
- **Standing-wave altar layer** (`--altar-layer`): its own stereo file for two
  transducers on opposite walls, based on estimated axial room modes.
- **Whispered incantation.** Your own recording (PCM WAV) is given a whisper
  treatment and woven in under the drone. Text can be spoken by
  `espeak-ng`/`espeak` if installed.
- **Apartment preset** (`--apartment`): lower output ceiling and reduced bass.
- Fades in and out, peak-normalised output with headroom, no clipping, and no
  generated tone below 30 Hz.

## Install on iSH (iPhone/iPad)

```sh
apk update
apk add python3 git
git clone https://github.com/NihlSide/necromantic-resonator.git
cd necromantic-resonator
python3 --version    # 3.9 or newer
```

If `git` is not wanted, download the repository ZIP from GitHub in Safari,
unzip it in the Files app, and copy the folder into iSH (see below).

Optional, only for spoken text incantations:

```sh
apk add espeak-ng    # optional; without it, text becomes a breathy murmur
```

## Getting images and audio in and out of iSH

Mount a folder from the Files app:

```sh
mkdir -p /mnt/files
mount -t ios . /mnt/files     # iOS shows a folder picker; choose a folder
cp /mnt/files/sigil.png .
# ... render ...
cp session.wav /mnt/files/    # now visible in the Files app
```

You can also browse iSH's own files directly in the Files app under
**On My iPhone > iSH** (or On My iPad).

### Converting an iPhone photo (HEIC/JPEG) to PNG

The standard library cannot decode JPEG or HEIC, so the tool rejects them
with a reminder. Convert first with the Shortcuts app:

1. Open **Shortcuts** and create a new shortcut.
2. Add **Select Photos** (or **Take Photo**).
3. Add **Convert Image**, and set the format to **PNG**.
4. Add **Save File**.
5. Run it, then copy the PNG into iSH as shown above.

For the cleanest trace, photograph the sigil straight on, in even light, with
the drawing filling most of the frame.

## Usage

Trace only (prints ratios, no audio):

```sh
python3 necromantic_resonator.py --image sigil.png --analyze --show-trace
python3 necromantic_resonator.py --seed "my sigil" --analyze
```

Short preview (45 s):

```sh
python3 necromantic_resonator.py --image sigil.png --preview -o preview.wav
```

Full 15-minute session:

```sh
python3 necromantic_resonator.py --image sigil.png --minutes 15 --thickness 0.7 -o session.wav
```

Faster rendering on iSH (lower sample rate):

```sh
python3 necromantic_resonator.py --seed ritual --minutes 15 --rate 8000 -o session.wav
```

With your own recorded incantation:

```sh
python3 necromantic_resonator.py --image sigil.png --incantation-wav incantation.wav -o session.wav
```

Separate layers for different devices:

```sh
python3 necromantic_resonator.py --image sigil.png --minutes 12 \
    --binaural-layer \
    --altar-layer --room-length 4.2 --room-width 3.4 --room-height 2.5 \
    --altar-axis length --altar-position 1.35 \
    -o session.wav
```

This writes `session.wav` (drone), `session_binaural.wav` (headphones) and
`session_altar.wav` (opposite-wall transducers). Use `--no-drone` to skip the
main drone file.

Apartment preset:

```sh
python3 necromantic_resonator.py --seed ritual --apartment -o quiet.wav
```

Run `python3 necromantic_resonator.py --help` for every option.

## How the sigil becomes sound

1. The image is downscaled (longest side 192 px by default) and converted to
   grayscale.
2. Local illumination is flattened, then Otsu's method picks a threshold.
   The polarity (dark-on-light or light-on-dark) is chosen from the image
   border; override with `--polarity`.
3. The ink is thinned to a one-pixel skeleton (Zhang-Suen).
4. The skeleton is split into line pieces at junctions. Each piece gets an
   angle from 0 to 180 degrees, and angles are quantised onto 25
   just-intonation ratios from 1/1 to 4/1. Straight strokes count more than
   curves.
5. Junction density lowers the root slightly within 82-98 Hz and adds a quiet
   beating pair.

## Layers and output devices

| File | Intended playback | Notes |
| --- | --- | --- |
| `OUTPUT` (drone) | Speakers, headphones, bone conduction | Default isochronic pulse works when channels are mixed or heard together. |
| `OUTPUT_binaural.wav` | Stereo headphones only | One carrier tone per ear. Does not work well through speakers or wall transducers. |
| `OUTPUT_altar.wav` | Two transducers on opposite walls | Left channel = first wall, right channel = opposite wall. Needs a stereo output split to the two transducers. |

The output is a standard 16-bit stereo PCM WAV. It plays through any normal
audio output, including bone conduction headphones or transducers connected
by 3.5 mm or USB-C. No special drivers are needed.

**Binaural vs. bone conduction.** A binaural beat only exists if each ear
receives its own tone. Bone conduction transducers can leak vibration through
the skull from one side to the other, and speakers mix in the air, so use the
isochronic or monaural pulse in those cases.

### Binaural layer

`--binaural-layer` renders a separate file. The left ear gets the carrier
(the sigil root by default, or `--binaural-carrier`), and the right ear gets
the carrier plus the beat. The beat starts at `--alpha` (default 10 Hz) and
glides down to `--binaural-theta` (default 6 Hz, allowed 4-7 Hz), reaching it
at the end of the session or after `--ramp-portion` of it, then holds.
The beat changes in 0.5 Hz steps with short crossfades.

### Standing-wave altar layer

Given the room dimensions and the altar's distance from one wall along
`--altar-axis`, the tool computes axial modes between that pair of walls:

```
f_n = n * c / (2 * L)        c = 343 m/s by default
```

Pressure maxima for mode n sit at `x = k * L / n`. The tool picks the mode
whose nearest pressure maximum is closest to the altar. Modes whose antinode
distance is nearly as good are treated as ties, and the sigil ratios and
thickness decide between them (higher thickness favours lower modes). Modes
below 30 Hz are skipped, so a higher-order mode is used when needed.
Thickness also sets how many harmonics of the chosen mode are included
(1 to 4).

Relative phase: the axial pressure shape is `cos(n*pi*x/L)`. Both walls are
pressure maxima, but the far wall has the opposite sign for odd n and the
same sign for even n. The right channel is therefore inverted for odd modes
and in phase for even modes. Each harmonic uses the phase of its own mode
number.

The tool prints the chosen mode, its frequency, where the nearest maximum
falls, and the wall phase. **These are estimates for an ideal rectangular
room with rigid walls.** Real rooms, furniture, openings, temperature and
transducer placement shift the modes and antinode positions.

## Whispered incantations

- `--incantation-wav FILE`: best quality. Use an uncompressed PCM WAV
  (8/16/24/32-bit integer or 32-bit float). Voice Memos on iPhone records
  M4A, so convert or export to WAV first.
- `--incantation-text "..."` or `--incantation-file FILE`: if `espeak-ng` or
  `espeak` is installed, the text is spoken by it and then whisper-treated.
- Without espeak, the standard-library fallback turns the text into a
  **breathy, syllable-timed murmur**. It follows the rhythm of the text but
  is **not intelligible speech**.

The whisper treatment removes low frequencies, adds breath noise shaped by
the voice envelope, and softens the level. Whispers are placed between 12%
and 90% of the session.

## Performance on iSH

iSH emulates an x86 CPU, so it is much slower than a desktop. To keep renders
practical:

- The drone is synthesised once into a seamless loop (all frequencies are
  quantised so the loop contains whole cycles), then streamed to disk with
  the envelopes applied. Long sessions cost little more than short ones
  beyond writing the file.
- Audio is written in one-second blocks, so memory use stays flat.
- Progress is printed during rendering, with elapsed time and ETA.
- Use `--rate 8000` or `--rate 11025` for faster renders.

Measured on a desktop (Intel Xeon, Python 3.13), for reference:

| Render | Time |
| --- | --- |
| 15 min, 16 kHz, isochronic | about 15.5 s |
| 15 min, 16 kHz, binaural pulse | about 18.6 s |
| 15 min, 8 kHz, isochronic | about 7.6 s |

iSH will be considerably slower; expect renders to take noticeably longer
than on a desktop. Output size is about 3.8 MB per minute at 16 kHz stereo,
and about 1.9 MB per minute at 8 kHz.

## Volume, hearing and neighbours

- Start at low volume and raise it slowly. Loud drones and low frequencies
  can be uncomfortable or harmful over long sessions.
- Do not listen while driving, cycling, or operating machinery.
- Low frequencies and wall-mounted or bass transducers carry through shared
  walls and floors. The apartment preset lowers the level and reduces bass,
  but it does not make playback silent or inaudible to neighbours.
- Masking noise (fans, white noise) adds more sound rather than removing it.
- Headphones, or simply low volume, are the reliable ways to avoid disturbing
  neighbours.

## Limitations

- Images: PNG, PNM and BMP only. JPEG and HEIC must be converted to PNG.
- Tracing assumes the lines are the minority of the image and contrast with
  the background. Very faint pencil lines or heavy shadows can confuse it.
- Speech: no built-in speech synthesis; see above.
- Room modes are estimates (see above).

## Tests

```sh
python3 -m unittest discover -s tests -v
```

## License

MIT
