"""Pre-gig technical quality audit for Serato crates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyloudnorm as pyln

from .analyzer import decode_audio
from .tags import read_track_metadata

AUDIT_SR = 44100


@dataclass
class TrackAudit:
    path: Path
    ext: str
    duration_sec: float
    bpm: float | None
    key_raw: str
    lufs: float
    sample_peak_dbfs: float
    cutoff_khz: float
    lead_silence_sec: float
    tail_silence_sec: float
    cue_count: int
    loop_count: int
    issues: list[str]


def _estimate_spectral_cutoff_khz(mono: np.ndarray, sr: int) -> float:
    """Estimate upper roll-off frequency across loud frames to catch transcoded fake-320 files."""
    n = len(mono)
    if n < 8192:
        return sr / 2000.0
    n_fft = 4096
    hop = max(n_fft, (n - n_fft) // 48)
    win = np.hanning(n_fft)
    frames = []
    energies = []
    for pos in range(0, n - n_fft, hop):
        seg = mono[pos:pos + n_fft]
        e = float(np.mean(seg * seg))
        frames.append(seg)
        energies.append(e)
    if not frames:
        return sr / 2000.0
    thresh = float(np.percentile(energies, 65))
    specs = [np.abs(np.fft.rfft(seg * win)) ** 2 for seg, e in zip(frames, energies) if e >= thresh]
    avg_db = 10.0 * np.log10(np.mean(specs, axis=0) + 1e-18)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    ref_mask = (freqs >= 6000) & (freqs <= 11000)
    ref_db = float(np.median(avg_db[ref_mask]))
    # Find highest 500 Hz band still within 34 dB of the 6-11 kHz upper-mid shelf
    cutoff = 11.0
    for f_lo in np.arange(11500, 21000, 500):
        band = (freqs >= f_lo) & (freqs < f_lo + 500)
        if np.any(band) and float(np.median(avg_db[band])) >= ref_db - 34.0:
            cutoff = (f_lo + 500) / 1000.0
    return round(float(cutoff), 1)


def audit_track(path: Path) -> TrackAudit:
    meta = read_track_metadata(path)
    stereo = decode_audio(path, AUDIT_SR, channels=2)
    duration = stereo.shape[1] / AUDIT_SR
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    peak_dbfs = round(20.0 * np.log10(max(peak, 1e-9)), 2)

    meter = pyln.Meter(AUDIT_SR)
    try:
        lufs = float(meter.integrated_loudness(stereo.T.astype(np.float64)))
        if not np.isfinite(lufs):
            lufs = -30.0
    except ValueError:
        lufs = -30.0
    lufs = round(lufs, 1)

    y = 0.5 * (stereo[0] + stereo[1]) if stereo.shape[0] == 2 else stereo[0]
    cutoff_khz = _estimate_spectral_cutoff_khz(y, AUDIT_SR)

    # 100 ms RMS envelope for leading/trailing silence (< -48 dBFS)
    win = AUDIT_SR // 10
    n_win = len(y) // win
    if n_win > 0:
        env = np.sqrt(np.mean(y[:n_win * win].reshape(n_win, win) ** 2, axis=1) + 1e-12)
        audible = np.where(env >= 10.0 ** (-48.0 / 20.0))[0]
        lead_sil = round(float(audible[0]) * 0.1, 1) if len(audible) else round(duration, 1)
        tail_sil = round(float(n_win - 1 - audible[-1]) * 0.1, 1) if len(audible) else 0.0
    else:
        lead_sil = tail_sil = 0.0

    bpm = round(meta.beatgrid.primary_bpm, 1) if meta.beatgrid else None
    issues: list[str] = []
    if meta.beatgrid is None:
        issues.append("NO_BEATGRID")
    if not meta.key_raw:
        issues.append("NO_KEY")
    if cutoff_khz <= 16.5:
        issues.append(f"LOW_CUTOFF({cutoff_khz}kHz)")
    if lead_sil >= 2.5:
        issues.append(f"LEAD_SIL({lead_sil}s)")
    if tail_sil >= 8.0:
        issues.append(f"TAIL_SIL({tail_sil}s)")
    if bpm is not None and (bpm < 84.0 or bpm > 158.0):
        hint = round(bpm * 2, 1) if bpm < 84.0 else round(bpm / 2, 1)
        issues.append(f"HALF_DBL_BPM({bpm}->{hint})")
    if lufs <= -13.0:
        issues.append(f"QUIET({lufs} LUFS)")
    elif lufs >= -5.5:
        issues.append(f"VERY_LOUD({lufs} LUFS)")
    if peak_dbfs >= 1.5:
        issues.append(f"CLIP(+{peak_dbfs:.1f}dB)")

    return TrackAudit(
        path=path,
        ext=meta.ext,
        duration_sec=round(duration, 1),
        bpm=bpm,
        key_raw=meta.key_raw,
        lufs=lufs,
        sample_peak_dbfs=peak_dbfs,
        cutoff_khz=cutoff_khz,
        lead_silence_sec=lead_sil,
        tail_silence_sec=tail_sil,
        cue_count=len(meta.existing_cues),
        loop_count=len(meta.existing_loops),
        issues=issues,
    )


def format_audit_markdown(crate_name: str, rows: list[TrackAudit]) -> str:
    lufs_vals = [r.lufs for r in rows]
    flagged = [r for r in rows if r.issues]
    fake320 = [r for r in rows if r.cutoff_khz <= 16.5]
    long_sil = [r for r in rows if r.tail_silence_sec >= 8.0 or r.lead_silence_sec >= 2.5]
    bpm_flags = [r for r in rows if any(i.startswith("HALF_DBL_BPM") for i in r.issues)]

    lines = [
        f"# Pre-Gig Audit: `{crate_name}`",
        "",
        f"- Треков: **{len(rows)}** | С замечаниями: **{len(flagged)}**",
        f"- Громкость LUFS: мин `{min(lufs_vals):.1f}` · медиана `{np.median(lufs_vals):.1f}` · макс `{max(lufs_vals):.1f}`",
        f"- Подозрение на низкий срез (`<= 16.5 kHz` / фейк-320): **{len(fake320)}**",
        f"- Длинная тишина в начале/хвосте: **{len(long_sil)}**",
        f"- Кандидаты на `Alt+↑/↓` (half/double BPM): **{len(bpm_flags)}**",
        "",
    ]
    if flagged:
        lines.extend([
            "| # | Трек | BPM | Key | LUFS | Cutoff | Тишина (вх/вых) | Замечания |",
            "|---|---|---:|---|---:|---:|---|---|",
        ])
        for i, r in enumerate(flagged, 1):
            bpm_s = f"{r.bpm:.1f}" if r.bpm is not None else "—"
            lines.append(
                f"| {i} | {r.path.name} | {bpm_s} | {r.key_raw or '—'} | {r.lufs:.1f} | "
                f"{r.cutoff_khz:.1f} kHz | {r.lead_silence_sec:.1f}s / {r.tail_silence_sec:.1f}s | "
                f"{', '.join(r.issues)} |"
            )
    return "\n".join(lines) + "\n"
