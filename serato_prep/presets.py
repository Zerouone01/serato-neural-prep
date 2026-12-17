"""Genre presets and Hot Cue / Saved Loop color palettes for Serato DJ Pro."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

RGB = tuple[int, int, int]

# Colors aligned with Serato DJ Pro pad convention & existing `house` crate
COLOR_IN: RGB = (0xCC, 0x00, 0x00)       # Red
COLOR_MIX: RGB = (0xCC, 0x88, 0x00)      # Orange
COLOR_VOCAL: RGB = (0xCC, 0x00, 0xCC)    # Magenta
COLOR_DROP1: RGB = (0x00, 0x00, 0xCC)    # Blue
COLOR_QOUT: RGB = (0x00, 0xAA, 0xCC)     # Cyan
COLOR_BREAK: RGB = (0xCC, 0xCC, 0x00)    # Yellow
COLOR_DROP2: RGB = (0x66, 0x00, 0xCC)    # Purple
COLOR_OUT: RGB = (0x00, 0xCC, 0x00)      # Green

COLOR_LOOP_IN: RGB = (0x27, 0xAA, 0xE1)  # Sky blue
COLOR_LOOP_OUT: RGB = (0x00, 0xCC, 0x66) # Mint green


@dataclass(frozen=True)
class GenrePreset:
    """Structural placement parameters expressed in musical bars (4/4)."""

    name: str
    min_drop_sec: float
    min_drop_bars: int
    max_drop_ratio: float
    early_drop_center: float
    preferred_mix_bars: tuple[int, ...]
    quick_out_bars: int
    min_break_after_drop_bars: int
    default_outro_runway_bars: int
    in_loop_bars: int
    out_loop_bars: int
    drop_beat_weight: float
    drop_energy_weight: float
    vocal_threshold: float


PRESETS: dict[str, GenrePreset] = {
    "house": GenrePreset(
        name="house",
        min_drop_sec=40.0,
        min_drop_bars=24,
        max_drop_ratio=0.46,
        early_drop_center=0.30,
        preferred_mix_bars=(16, 32, 8),
        quick_out_bars=32,
        min_break_after_drop_bars=24,
        default_outro_runway_bars=16,
        in_loop_bars=8,
        out_loop_bars=8,
        drop_beat_weight=0.68,
        drop_energy_weight=0.48,
        vocal_threshold=0.26,
    ),
    "pop": GenrePreset(
        name="pop",
        min_drop_sec=26.0,
        min_drop_bars=8,
        max_drop_ratio=0.42,
        early_drop_center=0.28,
        preferred_mix_bars=(8, 16, 4),
        quick_out_bars=16,
        min_break_after_drop_bars=16,
        default_outro_runway_bars=8,
        in_loop_bars=4,
        out_loop_bars=4,
        drop_beat_weight=0.52,
        drop_energy_weight=0.55,
        vocal_threshold=0.22,
    ),
    "trap": GenrePreset(
        name="trap",
        min_drop_sec=14.0,
        min_drop_bars=8,
        max_drop_ratio=0.38,
        early_drop_center=0.20,
        preferred_mix_bars=(8, 4, 16),
        quick_out_bars=16,
        min_break_after_drop_bars=16,
        default_outro_runway_bars=8,
        in_loop_bars=4,
        out_loop_bars=4,
        drop_beat_weight=0.72,
        drop_energy_weight=0.42,
        vocal_threshold=0.22,
    ),
}

_HOUSE_HINTS = ("house", "tech", "afro", "deep", "extended", "club mix", "remix", "bootleg", "vip")
_TRAP_HINTS = ("trap", "drill", "rage", "plugg", "hip-hop", "hiphop", "rap")


def resolve_preset(requested: str, track_path: Path, bpm: float, duration_sec: float) -> GenrePreset:
    """Resolve `auto` preset heuristically from folder/filename, tempo, and length."""
    if requested in PRESETS:
        return PRESETS[requested]
    haystack = f"{track_path.parent.name} {track_path.name}".lower()
    if any(k in haystack for k in _TRAP_HINTS):
        return PRESETS["trap"]
    if any(k in haystack for k in _HOUSE_HINTS) or (118.0 <= bpm <= 134.0 and duration_sec >= 260.0):
        return PRESETS["house"]
    if bpm <= 82.0 or bpm >= 148.0:
        return PRESETS["trap"] if duration_sec < 210.0 else PRESETS["pop"]
    return PRESETS["pop"]
