"""Audio feature extraction (fast FFT & deep Demucs 4-stem) + 8/5 Hot Cue and Saved Loop planner."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyloudnorm as pyln

from .presets import (
    COLOR_BREAK,
    COLOR_DROP1,
    COLOR_DROP2,
    COLOR_IN,
    COLOR_LOOP_IN,
    COLOR_LOOP_OUT,
    COLOR_MIX,
    COLOR_OUT,
    COLOR_QOUT,
    COLOR_VOCAL,
    GenrePreset,
    resolve_preset,
)
from .tags import BeatGrid, CuePoint, SavedLoop, TrackMetadata

FAST_SR = 16000
DEEP_SR = 44100
CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"

_DEMUCS_CACHE: dict[str, Any] = {}


@dataclass
class BarFeatures:
    duration_sec: float
    bpm: float
    bars: list[float]
    anchor_bar: int
    rms: np.ndarray
    drums: np.ndarray
    bass: np.ndarray
    kick: np.ndarray
    vocal: np.ndarray
    high: np.ndarray
    other: np.ndarray
    lufs: float
    energy_1_10: int
    mode: str


@dataclass
class TrackPlan:
    path: Path
    preset: str
    mode: str
    bpm: float
    duration_sec: float
    key_raw: str
    lufs: float
    energy_1_10: int
    cues: list[CuePoint]
    loops: list[SavedLoop]
    skipped: bool = False
    skip_reason: str = ""


def decode_audio(path: Path, sample_rate: int, channels: int) -> np.ndarray:
    """Decode audio with ffmpeg into float32 array without +3 dB mono sum boost."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)]
    if channels == 1:
        cmd.extend(["-af", "pan=mono|c0=0.5*c0+0.5*c1"])
    cmd.extend(["-ac", str(channels), "-ar", str(sample_rate), "-f", "f32le", "-"])
    res = subprocess.run(cmd, capture_output=True, check=True)
    arr = np.frombuffer(res.stdout, dtype=np.float32)
    if channels == 1:
        return arr.copy()
    usable = (len(arr) // channels) * channels
    return arr[:usable].reshape(-1, channels).T.copy()


def _cache_key(path: Path, mode: str, grid: BeatGrid) -> Path:
    st = path.stat()
    sig = f"v1|{path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{mode}|{grid.anchor_sec:.4f}|{grid.primary_bpm:.3f}"
    digest = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"{digest}_{mode}.json"


def _norm90(vec: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return np.zeros_like(vec, dtype=np.float64)
    ref = float(np.percentile(vec[mask], 90))
    return np.clip(vec / max(ref, 1e-9), 0.0, 1.35)


def _compute_energy_score(lufs: float, rms: np.ndarray, kick: np.ndarray, high: np.ndarray, bpm: float) -> int:
    """Map track loudness, rhythmic drive, brightness, and normalized dance tempo onto 1..10."""
    if not len(rms):
        return 5
    eff_bpm = bpm * 2.0 if bpm < 84.0 else (bpm * 0.5 if bpm > 158.0 else bpm)
    loud_norm = np.clip((lufs + 16.0) / 8.5, 0.0, 1.0)
    top_rms = float(np.percentile(rms, 80))
    top_kick = float(np.percentile(kick, 85))
    dyn_kick = np.clip((top_kick / max(top_rms, 1e-6) - 0.15) / 1.15, 0.0, 1.0)
    bright = np.clip((float(np.percentile(high, 80)) / max(top_rms, 1e-6) - 0.05) / 0.85, 0.0, 1.0)
    tempo_norm = np.clip((eff_bpm - 88.0) / 44.0, 0.0, 1.0)
    composite = 0.36 * loud_norm + 0.30 * dyn_kick + 0.12 * bright + 0.22 * tempo_norm
    return int(np.clip(round(1.0 + composite * 9.0), 1, 10))


def _estimate_lufs(mono_or_stereo: np.ndarray, sample_rate: int) -> float:
    meter = pyln.Meter(sample_rate)
    data = mono_or_stereo.T if mono_or_stereo.ndim == 2 else mono_or_stereo
    if len(data) < sample_rate:
        return -24.0
    try:
        val = float(meter.integrated_loudness(data.astype(np.float64)))
        return val if np.isfinite(val) else -24.0
    except ValueError:
        return -24.0


def _extract_fast(path: Path, grid: BeatGrid) -> BarFeatures:
    """Multi-band STFT envelope aligned to exact Serato BeatGrid bars."""
    y = decode_audio(path, FAST_SR, channels=1)
    duration = len(y) / FAST_SR
    bars, anchor_bar = grid.bar_times(duration)
    n_bars = max(0, len(bars) - 1)
    if n_bars < 8:
        raise ValueError(f"Track too short ({n_bars} bars): {path.name}")

    n_sub = 8
    n_fft = 1024
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / FAST_SR)
    win = np.hanning(n_fft)
    m_bass = (freqs >= 35) & (freqs <= 145)
    m_lowmid = (freqs >= 145) & (freqs <= 350)
    m_voc = (freqs >= 350) & (freqs <= 3200)
    m_high = (freqs >= 4000) & (freqs <= 7800)

    rms = np.zeros(n_bars, dtype=np.float64)
    bass = np.zeros(n_bars, dtype=np.float64)
    kick = np.zeros(n_bars, dtype=np.float64)
    drums = np.zeros(n_bars, dtype=np.float64)
    vocal = np.zeros(n_bars, dtype=np.float64)
    other = np.zeros(n_bars, dtype=np.float64)
    high = np.zeros(n_bars, dtype=np.float64)

    for b in range(n_bars):
        s0 = int(round(bars[b] * FAST_SR))
        s1 = min(int(round(bars[b + 1] * FAST_SR)), len(y))
        seg = y[s0:s1]
        if len(seg) < n_fft:
            continue
        rms[b] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        sb = np.zeros(n_sub)
        slm = np.zeros(n_sub)
        sv = np.zeros(n_sub)
        sh = np.zeros(n_sub)
        tonal_v = np.zeros(n_sub)
        step = max(1, (len(seg) - n_fft) // n_sub)
        for k in range(n_sub):
            st = min(k * step, len(seg) - n_fft)
            spec = np.abs(np.fft.rfft(seg[st:st + n_fft] * win))
            pwr = spec * spec + 1e-12
            sb[k] = float(np.sqrt(np.mean(pwr[m_bass])))
            slm[k] = float(np.sqrt(np.mean(pwr[m_lowmid])))
            v_slice = pwr[m_voc]
            sv[k] = float(np.sqrt(np.mean(v_slice)))
            # Vocal proxy favors strong mid presence with lower spectral flatness (harmonic formants)
            geo = float(np.exp(np.mean(np.log(v_slice))))
            flatness = geo / float(np.mean(v_slice))
            tonal_v[k] = sv[k] * (1.0 - np.clip(flatness, 0.0, 1.0))
            sh[k] = float(np.sqrt(np.mean(pwr[m_high])))

        bass[b] = float(np.mean(sb))
        kick[b] = float(np.std(sb) + 0.5 * (np.max(sb) - np.median(sb)))
        hi_pulse = float(np.std(sh) + 0.3 * np.mean(sh))
        drums[b] = 0.68 * kick[b] + 0.32 * hi_pulse
        # Vocal modulation across syllables suppresses flat sustained synth pads
        syl_mod = 0.5 + 0.5 * np.clip(float(np.std(sv)) / max(float(np.mean(sv)), 1e-6), 0.0, 1.0)
        vocal[b] = float(np.mean(tonal_v)) * syl_mod
        other[b] = float(np.mean(slm) + 0.5 * np.mean(sv))
        high[b] = float(np.mean(sh))

    lufs = _estimate_lufs(y, FAST_SR)
    energy = _compute_energy_score(lufs, rms, kick, high, grid.primary_bpm)
    return BarFeatures(duration, grid.primary_bpm, bars[:n_bars + 1], anchor_bar, rms, drums, bass, kick, vocal, high, other, lufs, energy, "fast")


def _load_demucs_model(device: str) -> tuple[Any, str]:
    key = device
    if key in _DEMUCS_CACHE:
        return _DEMUCS_CACHE[key]
    import torch
    from demucs.pretrained import get_model

    chosen = device
    if chosen == "auto":
        chosen = "mps" if torch.backends.mps.is_available() else "cpu"
    model = get_model("htdemucs")
    model.eval()
    model.to(chosen)
    _DEMUCS_CACHE[key] = (model, chosen)
    return model, chosen


def _extract_deep(path: Path, grid: BeatGrid, device: str = "auto") -> BarFeatures:
    """Isolate drums/bass/other/vocals with Demucs `htdemucs` on Apple Silicon MPS."""
    import torch
    from demucs.apply import apply_model

    stereo = decode_audio(path, DEEP_SR, channels=2)
    duration = stereo.shape[1] / DEEP_SR
    bars, anchor_bar = grid.bar_times(duration)
    n_bars = max(0, len(bars) - 1)
    if n_bars < 8:
        raise ValueError(f"Track too short ({n_bars} bars): {path.name}")

    model, chosen = _load_demucs_model(device)
    ref_mean = float(stereo.mean())
    ref_std = float(stereo.std()) + 1e-8
    wav = torch.from_numpy((stereo - ref_mean) / ref_std).unsqueeze(0).to(chosen)
    try:
        with torch.no_grad():
            sources = apply_model(model, wav, shifts=0, split=True, overlap=0.15, progress=False)[0]
    except (NotImplementedError, RuntimeError):
        model_cpu, _ = _load_demucs_model("cpu")
        with torch.no_grad():
            sources = apply_model(model_cpu, wav.to("cpu"), shifts=0, split=True, overlap=0.15, progress=False)[0]

    stems = (sources.cpu().numpy() * ref_std) + ref_mean
    # htdemucs source order: ['drums', 'bass', 'other', 'vocals']
    idx_map = {name: i for i, name in enumerate(model.sources)}
    m_drums = np.mean(stems[idx_map["drums"]], axis=0)
    m_bass = np.mean(stems[idx_map["bass"]], axis=0)
    m_other = np.mean(stems[idx_map["other"]], axis=0)
    m_vocal = np.mean(stems[idx_map["vocals"]], axis=0)
    m_mix = np.mean(stereo, axis=0)

    rms = np.zeros(n_bars, dtype=np.float64)
    drums = np.zeros(n_bars, dtype=np.float64)
    bass = np.zeros(n_bars, dtype=np.float64)
    kick = np.zeros(n_bars, dtype=np.float64)
    vocal = np.zeros(n_bars, dtype=np.float64)
    other = np.zeros(n_bars, dtype=np.float64)
    high = np.zeros(n_bars, dtype=np.float64)

    for b in range(n_bars):
        s0 = int(round(bars[b] * DEEP_SR))
        s1 = min(int(round(bars[b + 1] * DEEP_SR)), len(m_mix))
        if s1 - s0 < 256:
            continue
        rms[b] = float(np.sqrt(np.mean(m_mix[s0:s1] ** 2) + 1e-12))
        d_seg = m_drums[s0:s1]
        drums[b] = float(np.sqrt(np.mean(d_seg ** 2) + 1e-12))
        # Split drums bar into 8 sub-slices for transient punch
        chunks = np.array_split(d_seg, 8)
        sub_e = np.array([np.sqrt(np.mean(c * c) + 1e-12) for c in chunks])
        kick[b] = float(np.std(sub_e) + 0.5 * np.max(sub_e))
        bass[b] = float(np.sqrt(np.mean(m_bass[s0:s1] ** 2) + 1e-12))
        other[b] = float(np.sqrt(np.mean(m_other[s0:s1] ** 2) + 1e-12))
        v_seg = m_vocal[s0:s1]
        vocal[b] = float(np.sqrt(np.mean(v_seg ** 2) + 1e-12))
        # High-frequency energy via first-order difference on full mix
        diff = np.diff(m_mix[s0:s1])
        high[b] = float(np.sqrt(np.mean(diff * diff) + 1e-12))

    lufs = _estimate_lufs(stereo, DEEP_SR)
    energy = _compute_energy_score(lufs, rms, kick, high, grid.primary_bpm)
    return BarFeatures(duration, grid.primary_bpm, bars[:n_bars + 1], anchor_bar, rms, drums, bass, kick, vocal, high, other, lufs, energy, "deep")


def get_bar_features(path: Path, grid: BeatGrid, mode: str = "fast", device: str = "auto", use_cache: bool = True) -> BarFeatures:
    cfile = _cache_key(path, mode, grid)
    if use_cache and cfile.is_file():
        raw = json.loads(cfile.read_text(encoding="utf-8"))
        return BarFeatures(
            duration_sec=raw["duration_sec"],
            bpm=raw["bpm"],
            bars=raw["bars"],
            anchor_bar=raw["anchor_bar"],
            rms=np.array(raw["rms"], dtype=np.float64),
            drums=np.array(raw["drums"], dtype=np.float64),
            bass=np.array(raw["bass"], dtype=np.float64),
            kick=np.array(raw["kick"], dtype=np.float64),
            vocal=np.array(raw["vocal"], dtype=np.float64),
            high=np.array(raw["high"], dtype=np.float64),
            other=np.array(raw["other"], dtype=np.float64),
            lufs=raw["lufs"],
            energy_1_10=raw["energy_1_10"],
            mode=raw["mode"],
        )

    feats = _extract_deep(path, grid, device=device) if mode == "deep" else _extract_fast(path, grid)
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cfile.write_text(
            json.dumps({
                "duration_sec": round(feats.duration_sec, 4),
                "bpm": round(feats.bpm, 4),
                "bars": [round(x, 4) for x in feats.bars],
                "anchor_bar": feats.anchor_bar,
                "rms": [round(float(x), 6) for x in feats.rms],
                "drums": [round(float(x), 6) for x in feats.drums],
                "bass": [round(float(x), 6) for x in feats.bass],
                "kick": [round(float(x), 6) for x in feats.kick],
                "vocal": [round(float(x), 6) for x in feats.vocal],
                "high": [round(float(x), 6) for x in feats.high],
                "other": [round(float(x), 6) for x in feats.other],
                "lufs": round(feats.lufs, 3),
                "energy_1_10": feats.energy_1_10,
                "mode": feats.mode,
            }),
            encoding="utf-8",
        )
    return feats


# ---------- Cue & Saved Loop placement ----------

def _phrase_unit(bpm: float) -> float:
    if bpm < 86.0:
        return 0.5
    if bpm > 152.0:
        return 2.0
    return 1.0


def _mean_win(arr: np.ndarray, a: int, b: int) -> float:
    lo = max(0, min(len(arr), a))
    hi = max(0, min(len(arr), b))
    return float(np.mean(arr[lo:hi])) if hi > lo else 0.0


def _phase_bonus(bar: int, anchor: int, b8: int, b4: int) -> float:
    rel = abs(bar - anchor)
    if rel % b8 == 0:
        return 0.22
    if rel % b4 == 0:
        return 0.12
    b2 = max(1, b4 // 2)
    return 0.03 if rel % b2 == 0 else -0.08


def _to_musical_bars(serato_bars: int, unit: float) -> int:
    return max(1, int(round(serato_bars / unit)))


def _snap_label_bars(musical_bars: int) -> str:
    return f"{musical_bars}b"


def plan_track(
    path: Path,
    meta: TrackMetadata,
    preset_name: str = "auto",
    mode: str = "fast",
    cue_count: int = 8,
    enable_loops: bool = True,
    bar_labels: bool = True,
    skip_existing: bool = True,
    device: str = "auto",
    use_cache: bool = True,
) -> TrackPlan:
    if meta.beatgrid is None:
        raise ValueError("Missing Serato BeatGrid — analyze track in Serato DJ Pro first")

    if skip_existing and (meta.existing_cues or meta.existing_loops):
        return TrackPlan(
            path=path,
            preset=preset_name,
            mode=mode,
            bpm=round(meta.beatgrid.primary_bpm, 2),
            duration_sec=0.0,
            key_raw=meta.key_raw,
            lufs=0.0,
            energy_1_10=0,
            cues=meta.existing_cues,
            loops=meta.existing_loops,
            skipped=True,
            skip_reason=f"already has {len(meta.existing_cues)} cues, {len(meta.existing_loops)} loops",
        )

    feats = get_bar_features(path, meta.beatgrid, mode=mode, device=device, use_cache=use_cache)
    preset: GenrePreset = resolve_preset(preset_name, path, feats.bpm, feats.duration_sec)
    n_bars = len(feats.rms)
    bar_sec = 4.0 * 60.0 / feats.bpm

    active = feats.rms > (0.08 * float(np.max(feats.rms)))
    rms_n = _norm90(feats.rms, active)
    drums_n = _norm90(feats.drums, active)
    bass_n = _norm90(feats.bass, active)
    kick_n = _norm90(feats.kick, active)
    other_n = _norm90(feats.other, active)
    high_n = _norm90(feats.high, active)

    # Keep absolute voice gate for deep mode so purely instrumental tracks stay instrumental
    voc_ratio = float(np.percentile(feats.vocal[active], 90)) / max(float(np.percentile(feats.rms[active], 90)), 1e-6)
    has_vocals = voc_ratio >= (0.14 if feats.mode == "deep" else 0.18)
    vocal_n = _norm90(feats.vocal, active) if has_vocals else np.zeros(n_bars, dtype=np.float64)

    beat_n = 0.40 * drums_n + 0.35 * bass_n + 0.25 * kick_n
    density = 0.30 * rms_n + 0.28 * drums_n + 0.24 * bass_n + 0.10 * other_n + 0.08 * high_n

    u = _phrase_unit(feats.bpm)
    sb = lambda musical: max(1, int(round(musical * u)))
    b2, b4, b8, b16, b32 = sb(2), sb(4), sb(8), sb(16), sb(32)

    active_idx = np.where(rms_n >= 0.07)[0]
    intro_bar = int(active_idx[0]) if len(active_idx) else 0
    if 0 <= feats.anchor_bar - intro_bar <= 1 and rms_n[feats.anchor_bar] >= 0.05:
        intro_bar = feats.anchor_bar

    last_idx = np.where(rms_n >= 0.09)[0]
    last_bar = int(last_idx[-1]) + 1 if len(last_idx) else n_bars
    span = max(8, last_bar - intro_bar)

    # --- DROP 1 ---
    min_sec = preset.min_drop_sec if feats.duration_sec >= 190.0 else min(preset.min_drop_sec, 18.0)
    min_bars_raw = max(sb(preset.min_drop_bars), int(round(min_sec / bar_sec)))
    min_bars_aligned = ((min_bars_raw + b2 - 1) // b2) * b2
    drop_lo = intro_bar + min(min_bars_aligned, max(b4, (int(round(0.22 * span)) // b2) * b2))
    drop_hi = intro_bar + int(round(preset.max_drop_ratio * span))
    drop_hi = max(drop_lo + b2, min(drop_hi, last_bar - 3 * b4))

    d_step = b2 if span >= 8 * b4 else 1
    d_cands = list(range(drop_lo, drop_hi + 1, d_step)) or [intro_bar + max(2, span // 4)]
    a8_arr = np.array([_mean_win(density, c, c + b8) for c in d_cands])
    ab_arr = np.array([_mean_win(beat_n, c, c + b8) for c in d_cands])
    peak8 = max(float(np.max(a8_arr)), 1e-6)
    peakb = max(float(np.max(ab_arr)), 1e-6)

    best_drop, best_sc = d_cands[0], -1e9
    for i, c in enumerate(d_cands):
        a8, ab = float(a8_arr[i]), float(ab_arr[i])
        a4 = _mean_win(density, c, c + b4)
        p4, p2, p8 = _mean_win(density, c - b4, c), _mean_win(density, c - b2, c), _mean_win(density, c - b8, c)
        pb4, pb2 = _mean_win(beat_n, c - b4, c), _mean_win(beat_n, c - b2, c)
        step_e = max(0.0, a8 - p4) + 0.5 * max(0.0, a8 - p8) + 0.55 * max(0.0, a4 - p2)
        step_b = max(0.0, ab - pb4) + 0.55 * max(0.0, _mean_win(beat_n, c, c + b4) - pb2)
        rel = (c - intro_bar) / span
        early = -0.24 * max(0.0, rel - preset.early_drop_center)
        energy_term = preset.drop_energy_weight * (a8 / peak8) + 0.28 * (ab / peakb)
        if a8 < 0.72 * peak8:
            energy_term -= 0.45
        sc = energy_term + 0.46 * step_e + preset.drop_beat_weight * step_b + _phase_bonus(c, intro_bar, b8, b4) + early
        if sc > best_sc:
            best_sc, best_drop = sc, c
    drop1_bar = best_drop

    # --- MIX IN ---
    gap = drop1_bar - intro_bar
    if gap >= 3 * b8:
        mi_cands = list(range(drop1_bar - b8, intro_bar + b8 - 1, -b4))
        pref_set = [sb(x) for x in preset.preferred_mix_bars]
        best_mi, best_mi_sc = max(intro_bar + b4, drop1_bar - pref_set[0]), -1e9
        for c in mi_cands:
            dist = drop1_bar - c
            dist_bonus = 0.28 if dist == pref_set[0] else (0.24 if len(pref_set) > 1 and dist == pref_set[1] else 0.08)
            jump = (
                0.42 * max(0.0, _mean_win(beat_n, c, c + b4) - _mean_win(beat_n, c - b4, c))
                + 0.35 * max(0.0, _mean_win(other_n, c, c + b4) - _mean_win(other_n, c - b4, c))
                + 0.20 * max(0.0, _mean_win(rms_n, c, c + b4) - _mean_win(rms_n, c - b4, c))
            )
            # Slightly prefer starting mix-in where vocals have not slammed in yet
            voc_pen = 0.14 * _mean_win(vocal_n, c, c + b2)
            sc = dist_bonus + jump - voc_pen + 0.45 * _phase_bonus(c, drop1_bar, b8, b4)
            if sc > best_mi_sc:
                best_mi_sc, best_mi = sc, c
        mixin_bar = best_mi
    elif gap >= b8 + b4:
        mixin_bar = drop1_bar - b8
    elif gap >= 2 * b4:
        mixin_bar = drop1_bar - b4
    else:
        mixin_bar = intro_bar + max(1, gap // 2)
    mixin_bar = max(intro_bar + 1, min(mixin_bar, drop1_bar - 1))

    # --- VOCAL (or BUILD on instrumental tracks) ---
    vocal_label_base = "VOCAL"
    vocal_bar: int | None = None
    if has_vocals:
        for b in range(intro_bar, min(last_bar - b2, drop1_bar + b8)):
            if vocal_n[b] >= preset.vocal_threshold and _mean_win(vocal_n, b, b + b2) >= preset.vocal_threshold * 0.85:
                # Snap backward up to 1 bar only if right on a downbeat pickup
                vocal_bar = b
                break
    if vocal_bar is None:
        vocal_label_base = "BUILD"
        vocal_bar = max(intro_bar + 1, drop1_bar - (b8 if gap >= b16 else b4))

    # --- BREAK (main breakdown / bridge valley after DROP 1) ---
    brk_lo = drop1_bar + sb(preset.min_break_after_drop_bars)
    if brk_lo >= last_bar - 2 * b8:
        brk_lo = drop1_bar + b8
    brk_hi = last_bar - (b16 if (last_bar - drop1_bar) >= 3 * b16 else b8)
    if brk_hi <= brk_lo:
        brk_lo = drop1_bar + b4
        brk_hi = max(brk_lo, last_bar - b4)

    brk_cands = list(range(brk_lo, brk_hi + 1, b2 if (brk_hi - brk_lo) >= 2 * b4 else 1)) or [brk_lo]
    best_brk, best_brk_sc = brk_cands[len(brk_cands) // 2], -1e9
    for c in brk_cands:
        a4, a8 = _mean_win(density, c, c + b4), _mean_win(density, c, c + b8)
        ab4 = _mean_win(beat_n, c, c + b4)
        p4, pb4 = _mean_win(density, c - b4, c), _mean_win(beat_n, c - b4, c)
        rebound_wins = [_mean_win(density, t, t + b4) for t in range(c + b4, max(c + b4 + 1, last_bar - b4), b2)]
        rebound = max(0.0, (max(rebound_wins) if rebound_wins else 0.0) - a4)
        drop_in = max(0.0, p4 - a4) + 0.68 * max(0.0, pb4 - ab4)
        quiet = (1.1 - a4) * 0.52 + (1.1 - ab4) * 0.54 + (1.1 - a8) * 0.24
        sc = quiet + 0.45 * drop_in + 0.45 * rebound + _phase_bonus(c, drop1_bar, b8, b4)
        if sc > best_brk_sc:
            best_brk_sc, best_brk = sc, c
    break_bar = max(drop1_bar + 1, min(best_brk, last_bar - 2))

    # --- QUICK OUT (exit right after first chorus/drop for dynamic open-format sets) ---
    qo_target = drop1_bar + sb(preset.quick_out_bars)
    qo_lo = drop1_bar + b8
    qo_hi = max(qo_lo, min(break_bar, drop1_bar + b32 + b8))
    qo_cands = list(range(qo_lo, qo_hi + 1, b4)) or [min(break_bar, qo_target)]
    best_qo, best_qo_sc = min(qo_hi, qo_target), -1e9
    for c in qo_cands:
        step_dn = max(0.0, _mean_win(density, c - b4, c) - _mean_win(density, c, c + b4))
        step_bdn = max(0.0, _mean_win(beat_n, c - b4, c) - _mean_win(beat_n, c, c + b4))
        near = -0.05 * abs(c - qo_target) / max(b4, 1)
        sc = 0.60 * step_dn + 0.50 * step_bdn + 0.5 * _phase_bonus(c, drop1_bar, b8, b4) + near
        if sc > best_qo_sc:
            best_qo_sc, best_qo = sc, c
    qout_bar = max(drop1_bar + 1, min(best_qo, break_bar))

    # --- DROP 2 (main comeback / final chorus after BREAK) ---
    d2_lo = min(last_bar - b8, break_bar + b4)
    d2_hi = max(d2_lo, last_bar - b8 - b4)
    d2_cands = list(range(d2_lo, d2_hi + 1, b2)) or [d2_lo]
    best_d2, best_d2_sc = d2_lo, -1e9
    for c in d2_cands:
        a8 = _mean_win(density, c, c + b8)
        ab8 = _mean_win(beat_n, c, c + b8)
        p4, pb4 = _mean_win(density, c - b4, c), _mean_win(beat_n, c - b4, c)
        sc = 0.55 * a8 + 0.35 * ab8 + 0.55 * max(0.0, a8 - p4) + 0.65 * max(0.0, ab8 - pb4) + _phase_bonus(c, drop1_bar, b8, b4)
        if sc > best_d2_sc:
            best_d2_sc, best_d2 = sc, c
    drop2_bar = max(break_bar + 1, min(best_d2, last_bar - 2))

    # --- OUTRO ---
    out_anchor = drop2_bar if cue_count == 8 else break_bar
    out_lo = max(out_anchor + b8, intro_bar + int(round(0.70 * span)))
    out_hi = last_bar - b8
    if out_hi < out_lo:
        out_lo = max(out_anchor + b4, intro_bar + int(round(0.74 * span)))
        out_hi = last_bar - b4
    if out_hi < out_lo:
        out_lo = min(last_bar - 1, out_anchor + 1)
        out_hi = max(out_lo, last_bar - 1)
    runway = sb(preset.default_outro_runway_bars if span >= 5 * b16 else 8)
    ideal_out = max(out_lo, min(out_hi, last_bar - runway))
    out_cands = list(range(out_lo, out_hi + 1, b2 if (out_hi - out_lo) >= 2 * b4 else 1)) or [ideal_out]
    best_out, best_out_sc = ideal_out, -1e9
    for c in out_cands:
        step_dn = max(0.0, _mean_win(density, c - b4, c) - _mean_win(density, c, c + b4))
        step_bdn = max(0.0, _mean_win(beat_n, c - b4, c) - _mean_win(beat_n, c, c + b4))
        voc_dn = max(0.0, _mean_win(vocal_n, c - b4, c) - _mean_win(vocal_n, c, c + b4))
        dist_p = 0.03 * abs(c - ideal_out) / max(b2, 1)
        sc = 0.65 * step_dn + 0.50 * step_bdn + 0.30 * voc_dn + _phase_bonus(c, drop1_bar, b8, b4) - dist_p
        if sc > best_out_sc:
            best_out_sc, best_out = sc, c
    outro_bar = max(out_anchor + 1, min(best_out, last_bar - 1))

    dur_ms = int(round(feats.duration_sec * 1000.0))

    def bar_ms(idx: int) -> int:
        clamped = max(0, min(idx, len(feats.bars) - 1))
        return max(0, min(int(round(feats.bars[clamped] * 1000.0)), dur_ms - 150))

    mix_dist = _snap_label_bars(_to_musical_bars(drop1_bar - mixin_bar, u))
    out_rem = _snap_label_bars(_to_musical_bars(last_bar - outro_bar, u))
    voc_label = vocal_label_base
    if bar_labels and vocal_bar < drop1_bar:
        voc_label = f"{vocal_label_base} -{_snap_label_bars(_to_musical_bars(drop1_bar - vocal_bar, u))}"

    if cue_count == 5:
        cues = [
            CuePoint(0, bar_ms(intro_bar), COLOR_IN, "IN" if bar_labels else "INTRO"),
            CuePoint(1, bar_ms(mixin_bar), COLOR_MIX, f"MIX -{mix_dist}" if bar_labels else "MIX IN"),
            CuePoint(2, bar_ms(drop1_bar), COLOR_DROP1, "DROP"),
            CuePoint(3, bar_ms(break_bar), COLOR_BREAK, "BREAK"),
            CuePoint(4, bar_ms(outro_bar), COLOR_OUT, f"OUT {out_rem}" if bar_labels else "OUTRO"),
        ]
    else:
        cues = [
            CuePoint(0, bar_ms(intro_bar), COLOR_IN, "IN"),
            CuePoint(1, bar_ms(mixin_bar), COLOR_MIX, f"MIX -{mix_dist}" if bar_labels else "MIX IN"),
            CuePoint(2, bar_ms(vocal_bar), COLOR_VOCAL, voc_label),
            CuePoint(3, bar_ms(drop1_bar), COLOR_DROP1, "DROP 1"),
            CuePoint(4, bar_ms(qout_bar), COLOR_QOUT, "Q-OUT"),
            CuePoint(5, bar_ms(break_bar), COLOR_BREAK, "BREAK"),
            CuePoint(6, bar_ms(drop2_bar), COLOR_DROP2, "DROP 2"),
            CuePoint(7, bar_ms(outro_bar), COLOR_OUT, f"OUT {out_rem}" if bar_labels else "OUTRO"),
        ]

    # --- SAVED LOOPS (vocal-clean instrumental IN LOOP & OUT LOOP) ---
    loops: list[SavedLoop] = []
    if enable_loops:
        in_len = sb(preset.in_loop_bars)
        if drop1_bar - intro_bar < in_len:
            in_len = b4 if (drop1_bar - intro_bar) >= b4 else b2
        in_end_max = max(intro_bar, drop1_bar - in_len)
        in_cands = list(range(intro_bar, in_end_max + 1, b2)) or [intro_bar]
        best_in_lp, best_in_sc = intro_bar, -1e9
        for c in in_cands:
            voc_lvl = _mean_win(vocal_n, c, c + in_len)
            drv = _mean_win(drums_n, c, c + in_len)
            lvl = _mean_win(rms_n, c, c + in_len)
            steadiness = -float(np.std(rms_n[c:c + in_len])) if c + in_len <= n_bars else 0.0
            earliness = -0.04 * (c - intro_bar) / max(b4, 1)
            sc = -1.15 * voc_lvl + 0.55 * drv + 0.30 * min(lvl, 0.9) + 0.35 * steadiness + earliness
            if lvl < 0.14:
                sc -= 0.6
            if sc > best_in_sc:
                best_in_sc, best_in_lp = sc, c
        s_in, e_in = bar_ms(best_in_lp), bar_ms(best_in_lp + in_len)
        if e_in > s_in + 500:
            loops.append(SavedLoop(0, s_in, e_in, COLOR_LOOP_IN, f"IN {_to_musical_bars(in_len, u)}b"))

        out_len = sb(preset.out_loop_bars)
        if last_bar - outro_bar < out_len:
            out_len = b4 if (last_bar - outro_bar) >= b4 else b2
        out_start_min = max(break_bar + b4, outro_bar - b4)
        out_start_max = max(out_start_min, last_bar - out_len)
        out_lp_cands = list(range(out_start_min, out_start_max + 1, b2)) or [min(outro_bar, max(0, last_bar - out_len))]
        best_out_lp, best_out_sc = outro_bar, -1e9
        for c in out_lp_cands:
            voc_lvl = _mean_win(vocal_n, c, c + out_len)
            drv = _mean_win(drums_n, c, c + out_len)
            lvl = _mean_win(rms_n, c, c + out_len)
            steadiness = -float(np.std(rms_n[c:c + out_len])) if c + out_len <= n_bars else 0.0
            sc = -1.20 * voc_lvl + 0.60 * drv + 0.25 * min(lvl, 0.9) + 0.40 * steadiness
            if lvl < 0.14:
                sc -= 0.7
            if sc > best_out_sc:
                best_out_sc, best_out_lp = sc, c
        s_out, e_out = bar_ms(best_out_lp), bar_ms(best_out_lp + out_len)
        if e_out > s_out + 500:
            loops.append(SavedLoop(1, s_out, e_out, COLOR_LOOP_OUT, f"OUT {_to_musical_bars(out_len, u)}b"))

    return TrackPlan(
        path=path,
        preset=preset.name,
        mode=feats.mode,
        bpm=round(feats.bpm, 2),
        duration_sec=round(feats.duration_sec, 2),
        key_raw=meta.key_raw,
        lufs=round(feats.lufs, 1),
        energy_1_10=feats.energy_1_10,
        cues=cues,
        loops=loops,
    )
