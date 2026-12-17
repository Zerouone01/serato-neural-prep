# Serato Neural Prep — PyTorch GPU BeatGrid, MP3-Offset Fix & Binary Protocol Toolkit

> **Production audio intelligence & binary tagging toolkit for Serato DJ Pro: PyTorch Apple Silicon GPU downbeat tracking (`beat_this` + `Demucs`), 1 ms STFT spectral-flux calibration (`0.00 ms` median drift), lossless `MP3 → 44.1 kHz AIFF` migration with Hot Cue timestamp compensation, and native binary ID3/GEOB/MP4/Crate codec.**

### The `+47.02 ms` Serato MP3 Decoder Offset (Measured to `0.02 ms`)
When MP3 files encoded by `ffmpeg` / `libmp3lame` contain a `Xing` / `Info` header frame (`Lavf` / `Lavc`), `ffmpeg` and CoreAudio (`afconvert`) strip the priming frames automatically — **Serato DJ Pro does not**:

```text
Serato offset = (1152 [Xing/Info frame] + 576 [LAME enc_delay] + 529 [MDCT]) / sample_rate
              = 2257 samples
```

| MP3 Sample Rate | Exact Serato Shift vs `ffmpeg` / `afconvert` | Measured on Live Serato Waveform |
|---|---|---|
| **48,000 Hz** | **`+47.021 ms`** | `27.008 s − 26.961 s = +47.0 ms` |
| **44,100 Hz** | **`+51.179 ms`** | Matches `2257 / 44100` |

This is why grids generated from `ffmpeg`-decoded audio sit visibly **~47 ms early (to the left of the kick)** inside Serato DJ Pro. Both `calibrate_beatgrids_stft.py` (keeps MP3s, adds exact per-file offset) and `convert_to_aiff.py` (eliminates MP3 delay permanently) solve it cleanly.

### Precision BeatGrid Visual Verification (`0.00 ms` Median Drift)
Verified across 164 tracks (**`0.00 ms` median drift**, **`1.00 ms` p95 drift** from early drop to track end, calibrated directly to Serato's timeline):

![STFT Flux BeatGrid v2 Visual QA](docs/beatgrid_v2_stft_qa.png)

### Key Engineering Highlights
- **Club-Standard `MP3 → 44.1 kHz AIFF` Migrator (`convert_to_aiff.py`):**
  - Parallel `ffmpeg` `soxr` (28-bit) transcode to `pcm_s16be` 44.1 kHz stereo AIFF (`start_time = 0.000000` — zero MP3 offset, native on Serato, Rekordbox, CDJ-2000NXS2 & CDJ-3000)
  - Copies all clean ID3v2.3 metadata (Title, Artist, Album, Key, Cover Art) directly into the AIFF `ID3 ` IFF chunk
  - Strips stale `Serato BeatGrid / Overview / Autotags / TBPM` with `BPMLOCK = False` so Serato analyzes fresh & unlocked
  - **Migrates 100% of existing Hot Cues & Saved Loops** (colors + UTF-8 labels) with exact **`−47 ms` / `−51 ms`** shift so every cue lands on the exact same sample on the clean AIFF timeline
  - Rewrites your binary Serato `.crate` TLV file (`.mp3 → .aiff`) and safely archives originals to `~/Music/_Serato_Backup/`
- **1 ms STFT Spectral-Flux Calibrator (`calibrate_beatgrids_stft.py`):**
  - Uses `180 Hz – 12 kHz` positive STFT flux (`nperseg=512`, `hop=44` ≈ `1 ms`) to snap to sample-0 transient attacks instead of delayed `40–150 Hz` sub-bass
  - Beat-fold first-half vs second-half cross-correlation eliminates tempo drift (`0.00 ms` median) and locks exact studio BPMs
  - Reads each MP3's raw `Xing`/`Info` frame header and injects the exact `+47.02 ms` / `+51.18 ms` offset
- **Native Binary Serato Codec (`serato_prep/tags.py`):** Pure-Python reader/writer for `Serato BeatGrid` (constant & dynamic multi-marker), `Serato Markers_`, `Serato Markers2` (base64 + BPMLOCK + 8 Hot Cues + Saved Loops), `Serato Autotags`, and `.crate` TLV structures
- **Neural Downbeat + Rayleigh Solver (`set_prime_beatgrids.py`):** CP-JKU `beat_this` on Apple Silicon MPS GPU + circular phase coherence (`|mean(exp(2πi·t/P))|`)

### Quick Start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy torch beat-this matplotlib

# Convert an MP3 DJ folder to 44.1 kHz AIFF + migrate Hot Cues & .crate (close Serato first!)
python convert_to_aiff.py "/path/to/MyCrate" --crate ~/Music/_Serato_/Subcrates/MyCrate.crate

# Or calibrate MP3 BeatGrids in place with 1 ms STFT flux + exact MP3 offset compensation
python calibrate_beatgrids_stft.py "/path/to/MyCrate"
```

### License
MIT
