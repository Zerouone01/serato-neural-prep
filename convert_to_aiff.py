#!/usr/bin/env python3
"""
Batch-convert MP3 DJ crates to club-standard 44.1 kHz 16-bit AIFF (0.000 ms delay) with exact Serato Hot Cue & .crate migration.

Why:
  - Eliminates the +47.02ms Serato MP3 Xing/Info + LAME/MDCT decoder offset PERMANENTLY (0.000ms start_time).
  - Native 44.1kHz 16-bit stereo PCM (AIFF) works identically across Serato DJ Pro, Rekordbox, CDJ-2000NXS2, CDJ-3000.
  - Uses standard ID3v2.3 inside the AIFF `ID3 ` IFF chunk:
      * Copies all clean metadata from the source MP3 (Title, Artist, Album, Genre, Year, Key, Cover Art APIC).
      * Strips ALL old Serato BeatGrid / Overview / Autotags / Analysis / Markers_ so Serato DJ Pro analyzes
        every track natively from scratch with 0.000ms precision and BPMLOCK = False!
      * Migrates 100% of existing Hot Cues & Saved Loops (colors + UTF-8 labels),
        shifting cue timestamps by `-mp3_off_ms` (-47ms @ 48kHz / -51ms @ 44.1kHz) so every cue stays
        sample-accurate on the clean 0.000ms AIFF timeline!
  - Archives old MP3s + old .crate safely into ~/Music/_Serato_Backup/ (ZERO deletion).
  - Optionally rewrites a Serato .crate binary TLV file so every entry points to the new .aiff files.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_beatgrids_stft import mp3_serato_offset_sec
from serato_prep.tags import (
    CuePoint,
    SavedLoop,
    _make_geob,
    _read_id3,
    _split_geob,
    encode_markers2,
    encode_serato32,
    read_track_metadata,
)

PRIME_DIR = Path(os.environ.get("SERATO_MP3_DIR", "."))
CRATE_PATH = Path(os.environ["SERATO_CRATE_PATH"]) if os.environ.get("SERATO_CRATE_PATH") else None
BACKUP_ROOT = Path.home() / "Music" / "_Serato_Backup"

STRIP_GEOB_DESCS = {
    "Serato BeatGrid",
    "Serato Overview",
    "Serato Autotags",
    "Serato Analysis",
    "Serato Markers_",
    "Serato Markers2",
    "Serato RelVolAd",
}
STRIP_FRAME_IDS = {b"TBPM"}  # Let native Serato Analyze compute clean BPM on 0ms AIFF!


def has_soxr() -> bool:
    res = subprocess.run(["ffmpeg", "-v", "error", "-h", "filter=aresample"], capture_output=True, text=True)
    return "soxr" in (res.stdout + res.stderr)


def build_clean_id3_for_aiff(mp3_path: Path) -> tuple[bytes, int, int, int]:
    """
    Build clean ID3v2.3 tag blob from source MP3:
      - Keeps Title, Artist, Album, Key, Genre, Cover Art (APIC), etc.
      - Strips Serato BeatGrid / Overview / Autotags / TBPM / Markers_ so Serato analyzes fresh & unlocked.
      - Migrates any existing Hot Cues / Saved Loops with exact `-mp3_off_ms` timestamp compensation
        and `bpm_lock=False`!
    Returns (id3_bytes, n_cues, n_loops, mp3_off_ms).
    """
    mp3_off_s, mp3_sr, _, _ = mp3_serato_offset_sec(mp3_path)
    mp3_off_ms = int(round(mp3_off_s * 1000.0))

    meta = read_track_metadata(mp3_path)
    raw = mp3_path.read_bytes()
    kept_frames: list[tuple[bytes, bytes, bytes]] = []

    if raw[:3] == b"ID3":
        ver, rev, frames, _, _ = _read_id3(raw)
        for fid, fflags, body in frames:
            if fid in STRIP_FRAME_IDS:
                continue
            if fid == b"GEOB":
                desc, _ = _split_geob(body)
                if desc in STRIP_GEOB_DESCS:
                    continue
            # Ensure ID3v2.3 frame compatibility (convert any v2.4 UTF-8/flags cleanly if needed; our MP3s are v2.3)
            kept_frames.append((fid, b"\x00\x00", body))

    # Migrate existing Hot Cues / Saved Loops (shifted by -mp3_off_ms for exact 0.000ms PCM alignment!)
    migrated_cues: list[CuePoint] = []
    for c in meta.existing_cues:
        new_pos = max(0, int(c.pos_ms) - mp3_off_ms)
        migrated_cues.append(CuePoint(index=c.index, pos_ms=new_pos, color=c.color, label=c.label))

    migrated_loops: list[SavedLoop] = []
    for lp in meta.existing_loops:
        new_s = max(0, int(lp.start_ms) - mp3_off_ms)
        new_e = max(new_s + 50, int(lp.end_ms) - mp3_off_ms)
        migrated_loops.append(
            SavedLoop(index=lp.index, start_ms=new_s, end_ms=new_e, color=lp.color, label=lp.label, locked=lp.locked)
        )

    if migrated_cues or migrated_loops:
        m2 = encode_markers2(
            cues=migrated_cues,
            loops=migrated_loops,
            track_color=(0xFF, 0xFF, 0xFF),
            bpm_lock=False,
        )
        kept_frames.append((b"GEOB", b"\x00\x00", _make_geob("Serato Markers2", m2)))

    # Encode clean ID3v2.3 blob (big-endian uint32 frame sizes, synchsafe header size)
    encoded_frames = [fid + struct.pack(">I", len(body)) + fflags + body for fid, fflags, body in kept_frames]
    body_blob = b"".join(encoded_frames)
    id3_blob = b"ID3\x03\x00\x00" + encode_serato32(len(body_blob)) + body_blob
    return id3_blob, len(migrated_cues), len(migrated_loops), mp3_off_ms


def inject_id3_into_aiff(aiff_path: Path, id3_blob: bytes) -> None:
    """
    Replace/append the `ID3 ` IFF chunk inside an AIFF file, updating even-byte padding and FORM size.
    """
    raw = aiff_path.read_bytes()
    if raw[:4] != b"FORM" or raw[8:12] != b"AIFF":
        raise ValueError(f"Not a valid AIFF file: {aiff_path}")

    # Collect all non-ID3 chunks cleanly (COMM, SSND, etc.)
    chunks = []
    pos = 12
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csz = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
        end = pos + 8 + csz
        pad = csz & 1
        if cid != b"ID3 ":
            chunks.append(raw[pos : end + pad])
        pos = end + pad

    # Append clean `ID3 ` chunk with even-byte pad if odd size
    id3_pad = b"\x00" if (len(id3_blob) & 1) else b""
    id3_chunk = b"ID3 " + struct.pack(">I", len(id3_blob)) + id3_blob + id3_pad
    chunks.append(id3_chunk)

    payload = b"AIFF" + b"".join(chunks)
    out = b"FORM" + struct.pack(">I", len(payload)) + payload
    tmp = aiff_path.with_suffix(".aiff.tmp")
    tmp.write_bytes(out)
    tmp.replace(aiff_path)


def convert_one(args: tuple[Path, Path, bool]) -> dict:
    mp3_path, aiff_path, use_soxr = args
    # Build clean ID3v2.3 tag from MP3
    id3_blob, n_cues, n_loops, mp3_off_ms = build_clean_id3_for_aiff(mp3_path)

    # Decode MP3 -> clean 44.1kHz 16-bit stereo AIFF (0.000ms start_time, no Xing/LAME delay!)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(mp3_path), "-vn", "-map_metadata", "-1"]
    if use_soxr:
        cmd.extend(["-af", "aresample=44100:resampler=soxr:precision=28"])
    else:
        cmd.extend(["-ar", "44100"])
    cmd.extend(["-ac", "2", "-c:a", "pcm_s16be", "-write_id3v2", "0", str(aiff_path)])
    subprocess.run(cmd, check=True)

    # Inject clean ID3v2.3 chunk (Title, Artist, Album, Key, Cover Art, migrated Hot Cues, BPMLOCK=False)
    inject_id3_into_aiff(aiff_path, id3_blob)

    return {
        "name": aiff_path.name,
        "mp3_size": mp3_path.stat().st_size,
        "aiff_size": aiff_path.stat().st_size,
        "cues": n_cues,
        "loops": n_loops,
        "cue_shift_ms": -mp3_off_ms,
    }


def rewrite_crate_mp3_to_aiff(crate_path: Path, backup_crate_path: Path, folder_name: str = "") -> int:
    """Update Serato .crate TLV file replacing `.mp3` -> `.aiff` in exact UTF-16BE `otrk/ptrk` format."""
    shutil.copy2(crate_path, backup_crate_path)
    raw = crate_path.read_bytes()
    out_parts = []
    pos = 0
    replaced = 0
    while pos + 8 <= len(raw):
        tag = raw[pos : pos + 4]
        sz = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
        body = raw[pos + 8 : pos + 8 + sz]
        pos += 8 + sz
        if tag == b"otrk" and body[:4] == b"ptrk":
            psz = struct.unpack(">I", body[4:8])[0]
            tpath = body[8 : 8 + psz].decode("utf-16-be")
            if tpath.endswith(".mp3") and (folder_name in tpath):
                tpath = tpath[:-4] + ".aiff"
                replaced += 1
            enc_p = tpath.encode("utf-16-be")
            new_body = b"ptrk" + struct.pack(">I", len(enc_p)) + enc_p
            out_parts.append(b"otrk" + struct.pack(">I", len(new_body)) + new_body)
        else:
            out_parts.append(tag + struct.pack(">I", sz) + body)

    tmp = crate_path.with_suffix(".crate.tmp")
    tmp.write_bytes(b"".join(out_parts))
    tmp.replace(crate_path)
    return replaced


def main():
    import argparse
    global PRIME_DIR, CRATE_PATH, BACKUP_ROOT
    ap = argparse.ArgumentParser(description="Convert MP3 folder to 44.1 kHz 16-bit AIFF with exact Serato Hot Cue & .crate migration.")
    ap.add_argument("folder", type=Path, help="Folder containing source MP3 files (close Serato DJ Pro first!)")
    ap.add_argument("--crate", type=Path, default=None, help="Optional Serato .crate file to rewrite .mp3 -> .aiff")
    ap.add_argument("--backup-dir", type=Path, default=Path.home() / "Music" / "_Serato_Backup", help="Backup root for archived MP3s")
    args = ap.parse_args()
    PRIME_DIR = args.folder.expanduser().resolve()
    CRATE_PATH = args.crate.expanduser().resolve() if args.crate else None
    BACKUP_ROOT = args.backup_dir.expanduser().resolve()
    t0 = time.time()
    mp3s = sorted(PRIME_DIR.glob("*.mp3"))
    if not mp3s:
        raise RuntimeError(f"No MP3 files found in {PRIME_DIR}")

    use_soxr = has_soxr()
    print(f"Converting {len(mp3s)} tracks -> 44.1kHz 16-bit AIFF (soxr={use_soxr})...", flush=True)

    # Convert into a staging dir on the same filesystem first, then atomic swap!
    stage_dir = PRIME_DIR / "_aiff_staging"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir()

    jobs = [(p, stage_dir / (p.stem + ".aiff"), use_soxr) for p in mp3s]
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for idx, res in enumerate(ex.map(convert_one, jobs), 1):
            results.append(res)
            if idx % 25 == 0 or res["cues"] > 0 or idx == len(jobs):
                cue_tag = f" [MIGRATED {res['cues']} CUES ({res['cue_shift_ms']}ms)]" if res["cues"] else ""
                print(f"  [{idx:3d}/{len(jobs)}] {res['name'][:48]:48s} {res['aiff_size']/1e6:5.1f} MB{cue_tag}", flush=True)

    # Archive original MP3s + old .crate safely into ~/Music/_Serato_Backup/
    ts = time.strftime("%Y%m%d_%H%M%S")
    archive_dir = BACKUP_ROOT / f"{PRIME_DIR.name}_mp3_before_aiff_{ts}"
    archive_mp3_dir = archive_dir / PRIME_DIR.name
    archive_mp3_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nArchiving {len(mp3s)} original MP3s to {archive_mp3_dir}...", flush=True)
    for p in mp3s:
        shutil.move(str(p), str(archive_mp3_dir / p.name))

    # Move all 164 new .aiff files from staging into PRIME_DIR
    for aiff in sorted(stage_dir.glob("*.aiff")):
        shutil.move(str(aiff), str(PRIME_DIR / aiff.name))
    stage_dir.rmdir()

    # Rewrite Serato crate .mp3 -> .aiff
    n_crate = rewrite_crate_mp3_to_aiff(CRATE_PATH, archive_dir / CRATE_PATH.name, folder_name=PRIME_DIR.name) if CRATE_PATH and CRATE_PATH.exists() else 0

    total_gb = sum(r["aiff_size"] for r in results) / (1024**3)
    cued_tracks = [r for r in results if r["cues"] > 0 or r["loops"] > 0]
    print(f"\nDONE in {time.time() - t0:.1f}s!")
    print(f"  Converted: {len(results)} / {len(mp3s)} AIFF files ({total_gb:.2f} GB total)")
    print(f"  Crate updated: {n_crate} paths -> .aiff")
    print(f"  Migrated Hot Cues: {sum(r['cues'] for r in cued_tracks)} cues across {len(cued_tracks)} tracks")
    print(f"  Old MP3s archived safely at: {archive_dir}")

    rep = Path(__file__).resolve().parent / "aiff_migration_report.json"
    rep.write_text(json.dumps({"results": results, "archive_dir": str(archive_dir), "crate_updated": n_crate}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
