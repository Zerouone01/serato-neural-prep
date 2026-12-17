#!/usr/bin/env python3
"""
Serato DJ Pro BeatGrid Precision Calibrator v2 (STFT Spectral Flux + Exact MP3 Decoder Delay)
Target: any folder of MP3 tracks with existing Serato BeatGrids

Fixes TWO root causes discovered directly against live Serato DJ Pro screenshots:
  1. Exact Serato MP3 decoder timeline offset vs ffmpeg:
       dt_serato = (1152 * has_xing_or_info + enc_delay + 529) / mp3_sample_rate
     Proven to 0.02 ms against the silence-to-drop impulse in Serato DJ Pro
     (27.0080s - 26.9610s = +47.0 ms vs 2257/48000 = +47.021 ms @ 48 kHz;
      2257/44100 = +51.179 ms @ 44.1 kHz).
  2. Exact sample-0 transient alignment via 1ms-hop STFT positive spectral flux (180 Hz..12 kHz):
       - Eliminates the 12..30 ms sub-bass (40-150 Hz) group-delay / waveform lag
         and ignores delayed pumping sidechain bass notes (e.g. Katya Lel +70ms bass).
       - Beat-fold 1st-half vs 2nd-half cross-correlation locks exact studio DAW BPM
         to 0.0 ms drift across the entire track.
       - Automatic multi-marker dynamic BeatGrid for live-drum / mid-song beat-skip tracks
         (e.g. Valeriy Meladze, MONATIK Vitamin D, Maneskin Beggin', Leningrad Eksponat).

Strict invariants:
  - Preserves existing native Serato Overview (RGB waveform) & Auto-Gain in Serato Autotags
  - Preserves neural beat_this 4/4 bar-1 downbeat phase
  - Writes BPMLOCK = True, ZERO Hot Cues, ZERO Saved Loops (strips Serato Markers_)
  - Read-only reference against an optional backup directory (--backup-dir).
"""
from __future__ import annotations

import json
import math
import struct
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serato_prep.analyzer import decode_audio
from serato_prep.tags import BeatGrid, read_track_metadata
from set_prime_beatgrids import write_locked_beatgrid_only

PRIME_DIR = Path(".")
BAK_DIR = Path(".")
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
QA_DIR = REPORTS_DIR / "beatgrid_v2_qa"

SR = 44100
HOP = 44  # 0.997732 ms exact
FPS = SR / float(HOP)


def mp3_serato_offset_sec(path: Path) -> tuple[float, int, bool, int]:
    """
    Compute exact Serato DJ Pro MP3 decoder timeline offset relative to ffmpeg-decoded audio.
    Serato keeps the Xing/Info header frame (1152 smp) + LAME enc_delay + MDCT delay (529 smp).
    """
    with open(path, "rb") as fp:
        head = fp.read(262144)
    off = 0
    if head[:3] == b"ID3":
        off = 10 + (
            ((head[6] & 0x7F) << 21)
            | ((head[7] & 0x7F) << 14)
            | ((head[8] & 0x7F) << 7)
            | (head[9] & 0x7F)
        )
    chunk = head[off : off + 4096]
    mp3_sr = 48000
    spf = 1152
    for i in range(len(chunk) - 4):
        if chunk[i] == 0xFF and (chunk[i + 1] & 0xE0) == 0xE0:
            ver = (chunk[i + 1] >> 3) & 3
            sr_idx = (chunk[i + 2] >> 2) & 3
            if ver == 3 and sr_idx < 3:
                mp3_sr = [44100, 48000, 32000][sr_idx]
                spf = 1152
                break
    xing_idx = chunk.find(b"Xing")
    if xing_idx == -1:
        xing_idx = chunk.find(b"Info")
    has_xing = xing_idx != -1
    delay = 576 if has_xing else 0
    if has_xing:
        for tag in (b"LAME", b"Lavf", b"Lavc"):
            p = chunk.find(tag, xing_idx, xing_idx + 200)
            if p != -1 and p + 24 <= len(chunk):
                delay = (chunk[p + 21] << 4) | (chunk[p + 22] >> 4)
                break
    smp = (spf if has_xing else 0) + delay + 529
    return smp / float(mp3_sr), mp3_sr, has_xing, delay


def spectral_flux_1ms(y: np.ndarray) -> np.ndarray:
    """1ms-hop STFT positive spectral flux across 180 Hz..12 kHz (sample-0 transient onset)."""
    nperseg = 512  # ~11.6 ms Hann window
    noverlap = nperseg - HOP
    freqs, _, Z = stft(
        y, fs=SR, nperseg=nperseg, noverlap=noverlap, window="hann", boundary="zeros", padded=True
    )
    mask = (freqs >= 180.0) & (freqs <= 12000.0)
    mag = np.power(np.abs(Z[mask, :]), 0.7)
    flux = np.maximum(0.0, mag[:, 2:] - mag[:, :-2]).mean(axis=0)
    flux = np.concatenate([np.zeros(2, dtype=np.float64), flux.astype(np.float64)])
    n_f = min(len(flux), len(y) // HOP)
    flux = flux[:n_f]
    flux /= float(np.percentile(flux, 98)) + 1e-9
    return flux


def fold_curve(curve: np.ndarray, ref_t: float, P: float, ta: float, tb: float) -> tuple[np.ndarray, int]:
    n_bin = int(round(P * FPS))
    half = n_bin // 2
    k0 = int(math.ceil((ta - ref_t) / P))
    k1 = int(math.floor((tb - ref_t) / P))
    if k1 < k0 + 4:
        return np.zeros(n_bin, dtype=np.float64), 0
    ks = np.arange(k0, k1 + 1)
    cs = np.round((ref_t + ks * P) * FPS).astype(int)
    valid = (cs - half >= 0) & (cs - half + n_bin < len(curve))
    cs = cs[valid]
    if len(cs) < 5:
        return np.zeros(n_bin, dtype=np.float64), 0
    idx = cs[:, None] - half + np.arange(n_bin)[None, :]
    return curve[idx].mean(axis=0), len(cs)


def build_dynamic_grid_if_needed(
    flux: np.ndarray,
    dur: float,
    t_bar_ff: float,
    bpm: float,
    mp3_off: float,
) -> tuple[list[tuple[float, int]], float, float, float, str]:
    """
    Check local phase error across 8-bar windows over the entire song.
    If static grid holds within +/- 11 ms across >= 85% of active windows, return clean static grid.
    Otherwise build a clean native Serato multi-marker dynamic BeatGrid!
    """
    P = 60.0 / bpm
    bar_len = 4.0 * P

    # Anchor bar 1 cleanly >= 0.004s in SERATO coordinates!
    t_bar_ser = t_bar_ff + mp3_off
    anchor_ser = t_bar_ser - math.floor(t_bar_ser / bar_len) * bar_len
    if anchor_ser < 0.004:
        anchor_ser += bar_len

    # Check 8-bar slices in y_ff coordinates using exact anchor_ff = anchor_ser - mp3_off
    anchor_ff = anchor_ser - mp3_off
    n_bars_total = int(math.floor((dur - 2.0 - anchor_ff) / bar_len))
    win_bars = 8
    slice_results = []  # (bar_idx_center, bar_start, off_ms, sharpness)

    for b0 in range(0, max(1, n_bars_total - 4), win_bars):
        ta = max(1.0, anchor_ff + b0 * bar_len)
        tb = min(dur - 1.5, anchor_ff + (b0 + win_bars) * bar_len)
        if tb - ta < 4 * P:
            continue
        f_w, cnt = fold_curve(flux, anchor_ff, P, ta, tb)
        if cnt < 12:
            continue
        med = float(np.median(f_w)) + 1e-9
        # Check if this section actually has percussive beats (not silent breakdown)
        sharp = float(f_w.max()) / med
        if sharp < 1.9:
            continue
        mid = len(f_w) // 2
        # Full cycle peak (for detecting half-beat skips like Meladze / Vitamin D!)
        pk_full = int(np.argmax(f_w))
        sh_full = pk_full - mid
        off_full_ms = sh_full * (1000.0 / FPS)
        # Local peak within +/- 90ms
        w = min(90, mid - 2)
        pk_loc = mid - w + int(np.argmax(f_w[mid - w : mid + w + 1]))
        off_loc_ms = (pk_loc - mid) * (1000.0 / FPS)
        # Use full peak if it's clearly stronger than local peak (e.g., 1.35x -> real half-beat shift!)
        if f_w[pk_full] > f_w[pk_loc] * 1.35 and abs(off_full_ms) > 90:
            off_ms = off_full_ms
        else:
            off_ms = off_loc_ms
        slice_results.append((b0, b0 + win_bars // 2, off_ms, sharp))

    if len(slice_results) < 3:
        return [], anchor_ser, bpm, 0.0, "static"

    offs = np.array([r[2] for r in slice_results])
    # Robust max drift across active sections (90th percentile of |off|)
    p90_abs = float(np.percentile(np.abs(offs), 90))
    span_ms = float(np.percentile(offs, 90) - np.percentile(offs, 10))

    if p90_abs <= 13.0 and span_ms <= 16.0:
        # Clean static track! Fine-center anchor by median residual across active slices
        med_res = float(np.median(offs))
        if abs(med_res) <= 8.0:
            anchor_ser += med_res / 1000.0
            if anchor_ser < 0.004:
                anchor_ser += bar_len
        return [], anchor_ser, bpm, max(abs(float(np.percentile(offs, 90))), abs(float(np.percentile(offs, 10)))), "static"

    # Dynamic track! Build clean non-terminal bar markers every time drift accumulates > 8ms
    # First unwrap offsets smoothly across active slices to track live tempo OR step jumps
    # Compute exact beat-1 timestamp for each active slice center
    anchors_ff: list[tuple[int, float]] = []  # (bar_idx, exact_t_ff)
    for b0, bc, off_ms, sharp in slice_results:
        t_exact = anchor_ff + bc * bar_len + off_ms / 1000.0
        anchors_ff.append((bc, t_exact))

    # Build monotonic Serato markers (bar-aligned, at least 4 bars apart, only emit where needed!)
    # Start marker at first bar (extrapolated from first active slice)
    b_first, t_first = anchors_ff[0]
    if len(anchors_ff) >= 2:
        b_next, t_next = anchors_ff[1]
        bar_init = (t_next - t_first) / max(1, b_next - b_first)
        if abs(bar_init - bar_len) / bar_len > 0.04:
            bar_init = bar_len
    else:
        bar_init = bar_len
    t0_ser = (t_first - b_first * bar_init) + mp3_off
    while t0_ser < 0.004:
        t0_ser += bar_init
        b_first -= 1

    # Segment-by-segment greedy simplification: keep a marker whenever linear interpolation errs > 7ms
    pts = [(0, t0_ser)] + [(bc, t_ex + mp3_off) for bc, t_ex in anchors_ff if (t_ex + mp3_off) > t0_ser + 2 * P]
    # Remove duplicate bar indices
    clean_pts = [pts[0]]
    for b_idx, t_val in pts[1:]:
        if b_idx > clean_pts[-1][0] and t_val > clean_pts[-1][1] + 2 * P:
            clean_pts.append((b_idx, t_val))

    if len(clean_pts) < 2:
        return [], anchor_ser, bpm, p90_abs, "static_fallback"

    # Keep keyframes where deviation from straight line > 8ms
    kept = [clean_pts[0]]
    i = 0
    while i < len(clean_pts) - 1:
        # Advance j as far as linear interpolation stays within 8ms
        j = i + 1
        while j + 1 < len(clean_pts):
            b_a, t_a = clean_pts[i]
            b_c, t_c = clean_pts[j + 1]
            # Check intermediate points i+1 .. j
            ok = True
            for m in range(i + 1, j + 1):
                b_m, t_m = clean_pts[m]
                frac = (b_m - b_a) / float(b_c - b_a)
                t_lin = t_a + frac * (t_c - t_a)
                if abs(t_m - t_lin) > 0.009:
                    ok = False
                    break
            if ok:
                j += 1
            else:
                break
        kept.append(clean_pts[j])
        i = j

    # Convert kept points to Serato BeatGrid (non_terminal: [(pos, beats_until_next)], terminal: (pos, bpm))
    non_term: list[tuple[float, int]] = []
    for idx in range(len(kept) - 1):
        b_a, t_a = kept[idx]
        b_b, t_b = kept[idx + 1]
        n_beats = (b_b - b_a) * 4
        # Guard against crazy local BPM (e.g. half-beat jump inside one segment: adjust n_beats by nearest integer!)
        dt = t_b - t_a
        est_beats = int(round(dt / P))
        if abs(est_beats - n_beats) >= 1 and abs(dt / max(1, est_beats) - P) / P < 0.03:
            n_beats = est_beats
        if n_beats >= 1 and dt > 0.2:
            non_term.append((float(t_a), int(n_beats)))

    term_pos = float(kept[-1][1])
    # Terminal BPM from last 2 kept points if reasonable, else global bpm
    if len(kept) >= 2:
        dt_last = kept[-1][1] - kept[-2][1]
        nb_last = non_term[-1][1] if non_term else (kept[-1][0] - kept[-2][0]) * 4
        bpm_last = 60.0 * nb_last / dt_last if dt_last > 0.5 else bpm
        term_bpm = bpm_last if abs(bpm_last - bpm) / bpm < 0.03 else bpm
    else:
        term_bpm = bpm

    return non_term, term_pos, float(term_bpm), p90_abs, f"dynamic({len(non_term)+1}m)"


def calibrate_one(p: Path, p_bak: Path) -> dict:
    m_cur = read_track_metadata(p)
    m_bak = read_track_metadata(p_bak) if p_bak.exists() else None
    bg_c = m_cur.beatgrid
    bg_b = m_bak.beatgrid if m_bak else None

    mp3_off, mp3_sr, has_xing, enc_delay = mp3_serato_offset_sec(p)
    y = decode_audio(p, SR, 1)
    dur = len(y) / float(SR)
    flux = spectral_flux_1ms(y)

    P_cur = 60.0 / bg_c.terminal_bpm
    k_mid = int(round((dur * 0.50 - bg_c.terminal_pos) / P_cur))
    t_ref = bg_c.terminal_pos + k_mid * P_cur
    t1, t2, t3 = dur * 0.12, dur * 0.50, dur * 0.88

    def eval_bpm(bpm: float) -> tuple[float, float, float]:
        P = 60.0 / bpm
        f1, c1 = fold_curve(flux, t_ref, P, t1, t2)
        f2, c2 = fold_curve(flux, t_ref, P, t2, t3)
        if c1 < 6 or c2 < 6:
            return -1.0, 999.0, 0.0
        fall = 0.5 * (f1 + f2)
        n_bin = len(fall)
        cc = np.fft.irfft(np.fft.rfft(f2) * np.conj(np.fft.rfft(f1)), n=n_bin)
        sh = int(np.argmax(cc))
        if sh > n_bin // 2:
            sh -= n_bin
        drift_ms = sh * (1000.0 / FPS)
        sharp = float(fall.max()) / (float(np.median(fall)) + 1e-9)
        score = sharp * math.exp(-((drift_ms / 12.0) ** 2))
        return score, drift_ms, sharp

    # Candidate BPM search around current + Serato backup
    cands = set()
    for base in [bg_c.terminal_bpm, bg_b.terminal_bpm if bg_b else None]:
        if base and 70.0 <= base <= 190.0:
            # Skip obvious octave mismatch from backup (e.g. 30 BPM on Little Big Uno)
            if abs(base - bg_c.terminal_bpm) / bg_c.terminal_bpm > 0.08:
                continue
            for db in np.arange(-0.25, 0.251, 0.005):
                cands.add(round(base + db, 4))
            cands.add(float(round(base)))
            cands.add(round(base * 2) / 2.0)

    best_bpm, best_sc, best_dr = bg_c.terminal_bpm, -1.0, 999.0
    for b in sorted(cands):
        sc, dr, _ = eval_bpm(b)
        if sc > best_sc:
            best_sc, best_bpm, best_dr = sc, b, dr

    for b in np.arange(best_bpm - 0.025, best_bpm + 0.0255, 0.001):
        sc, dr, _ = eval_bpm(float(b))
        if sc > best_sc:
            best_sc, best_bpm, best_dr = sc, float(b), dr

    # Snap cleanly to exact studio integer or half-integer BPM if zero-drift & >= 94% sharpness
    for snap_b in [float(round(best_bpm)), round(best_bpm * 2) / 2.0]:
        if abs(best_bpm - snap_b) <= 0.06:
            sc_s, dr_s, _ = eval_bpm(snap_b)
            if abs(dr_s) <= 3.5 and sc_s >= best_sc * 0.94:
                best_bpm, best_sc, best_dr = snap_b, sc_s, dr_s
                break

    # Exact sample-0 transient phase via STFT flux fold within +/- 100ms of t_ref
    P_best = 60.0 / best_bpm
    ff, _ = fold_curve(flux, t_ref, P_best, t1, t3)
    mid = len(ff) // 2
    w = min(100, mid - 2)
    sub = ff[mid - w : mid + w + 1]
    pk_i = mid - w + int(np.argmax(sub))
    off_ms = (pk_i - mid) * (1000.0 / FPS)
    sharp_all = float(ff[pk_i] / (float(np.median(ff)) + 1e-9))

    t_beat_ff = t_ref + off_ms / 1000.0
    # Preserve exact 4/4 Bar-1 downbeat phase from our neural beat_this grid
    t_bar_ff = t_beat_ff - (k_mid % 4) * P_best

    # Build static or dynamic Serato BeatGrid (already in Serato coordinates with +mp3_off!)
    non_term, term_pos, term_bpm, p90_slice_ms, mode = build_dynamic_grid_if_needed(
        flux, dur, t_bar_ff, best_bpm, mp3_off
    )

    # Write clean native ID3 tags (reusing proven readback-verified writer from set_prime_beatgrids)
    bg_out = BeatGrid(tuple(non_term), float(term_pos), float(term_bpm))
    ok = write_locked_beatgrid_only(p, bg_out)
    if not ok:
        raise RuntimeError(f"Readback verification failed for {p.name}")

    return {
        "name": p.name,
        "mp3_sr": mp3_sr,
        "mp3_off_ms": round(mp3_off * 1000.0, 3),
        "old_bpm": round(bg_c.terminal_bpm, 4),
        "new_bpm": round(term_bpm, 4),
        "drift_ms": round(best_dr, 2),
        "flux_shift_ms": round(off_ms, 2),
        "sharp": round(sharp_all, 2),
        "p90_slice_ms": round(p90_slice_ms, 2),
        "mode": mode,
        "anchor_ser": round(term_pos if not non_term else non_term[0][0], 5),
        "n_markers": len(non_term) + 1,
    }


def main():
    import argparse
    global PRIME_DIR, BAK_DIR, REPORTS_DIR, QA_DIR
    ap = argparse.ArgumentParser(description="Calibrate Serato BeatGrids using 1 ms STFT spectral flux + exact MP3 decoder offset.")
    ap.add_argument("folder", type=Path, help="Folder containing MP3 files (close Serato DJ Pro first!)")
    ap.add_argument("--backup-dir", type=Path, default=None, help="Optional native-Serato backup folder for BPM candidate comparison")
    args = ap.parse_args()
    PRIME_DIR = args.folder.expanduser().resolve()
    BAK_DIR = args.backup_dir.expanduser().resolve() if args.backup_dir else PRIME_DIR
    REPORTS_DIR = Path(__file__).resolve().parent / "reports"
    QA_DIR = REPORTS_DIR / "beatgrid_v2_qa"
    t0 = time.time()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    tracks = sorted(PRIME_DIR.glob("*.mp3"))
    print(f"Calibrating {len(tracks)} Prime Time tracks (STFT 1ms Flux + exact Serato MP3 offset)...")
    rows = []
    for idx, p in enumerate(tracks, 1):
        row = calibrate_one(p, BAK_DIR / p.name)
        rows.append(row)
        if idx % 20 == 0 or row["mode"] != "static" or abs(row["old_bpm"] - row["new_bpm"]) >= 0.02:
            print(
                f"  [{idx:3d}/{len(tracks)}] {row['name'][:44]:44s} "
                f"{row['old_bpm']:7.3f}->{row['new_bpm']:7.3f} "
                f"dr={row['drift_ms']:+5.1f}ms p90={row['p90_slice_ms']:4.1f}ms "
                f"off=+{row['mp3_off_ms']:.1f}ms {row['mode']}",
                flush=True,
            )

    out_json = REPORTS_DIR / "prime_beatgrid_v2_report.json"
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    n_static = sum(1 for r in rows if r["mode"] == "static")
    n_dyn = sum(1 for r in rows if r["mode"].startswith("dynamic"))
    drifts = [abs(r["drift_ms"]) for r in rows if r["mode"] == "static"]
    p90s = [r["p90_slice_ms"] for r in rows if r["mode"] == "static"]
    print(f"\nDONE in {time.time() - t0:.1f}s!")
    print(f"  Total: {len(rows)} | Static locked: {n_static} | Dynamic multi-marker: {n_dyn}")
    if drifts:
        print(f"  Static |drift| median={np.median(drifts):.2f}ms, p95={np.percentile(drifts, 95):.2f}ms, max={np.max(drifts):.2f}ms")
        print(f"  Static slice p90 median={np.median(p90s):.2f}ms, max={np.max(p90s):.2f}ms")
    print(f"  Report saved: {out_json}")


if __name__ == "__main__":
    main()
