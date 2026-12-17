"""Command-line entry point for `serato-prep` (dry-run by default; pass `--go` to write)."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from .analyzer import TrackPlan, get_bar_features, plan_track
from .audit import audit_track, format_audit_markdown
from .setbuilder import SetTrack, fmt_camelot, order_set, to_camelot
from .tags import (
    BACKUP_DIR,
    SUBCRATES_DIR,
    find_crate,
    list_crates,
    read_crate_tracks,
    read_track_metadata,
    restore_raw_markers,
    write_crate_tracks,
    write_track_markers,
)

BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"
LOG_FILE = BASE_DIR / "logs/serato_prep.log"
SUPPORTED_EXTS = {".mp3", ".m4a"}


def _setup_logging() -> logging.Logger:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("serato_prep")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(fh)
    return logger


def _fmt_ms(ms: int) -> str:
    sec = ms / 1000.0
    m, s = divmod(sec, 60.0)
    return f"{int(m)}:{s:04.1f}"


def _resolve_inputs(crate: str | None, folder: str | None) -> tuple[str, list[Path], Path | None]:
    if crate:
        crate_path = find_crate(crate)
        tracks = [p for p in read_crate_tracks(crate_path) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
        return crate_path.stem.strip(), tracks, crate_path
    if folder:
        fdir = Path(folder).expanduser()
        if not fdir.is_dir():
            raise FileNotFoundError(f"Folder not found: {fdir}")
        tracks = sorted(p for p in fdir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
        return fdir.name.strip(), tracks, None
    raise ValueError("Specify either --crate <name> or --folder <path>")


def _safe_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name.strip().lower()).strip("_") or "crate"


def cmd_crates(_args: argparse.Namespace) -> int:
    crates = list_crates(SUBCRATES_DIR)
    if not crates:
        print(f"No crates found in {SUBCRATES_DIR}")
        return 0
    print(f"Serato crates ({len(crates)}):")
    for c in crates:
        count = len(read_crate_tracks(c))
        print(f"  - {c.stem!r:28} ({count:3d} tracks)")
    return 0


def cmd_prep(args: argparse.Namespace, log: logging.Logger) -> int:
    label, tracks, _ = _resolve_inputs(args.crate, args.folder)
    if args.limit:
        tracks = tracks[: args.limit]
    mode = "deep" if args.deep else "fast"
    skip_existing = not args.overwrite
    print(
        f"[serato-prep] target={label!r} tracks={len(tracks)} mode={mode} "
        f"preset={args.preset} cues={args.cues} loops={not args.no_loops} "
        f"skip_existing={skip_existing} dry_run={not args.go}"
    )

    metas = {}
    plans: list[TrackPlan] = []
    errors: list[tuple[str, str]] = []

    def _worker(p: Path) -> tuple[Path, object, TrackPlan]:
        meta = read_track_metadata(p)
        plan = plan_track(
            p,
            meta,
            preset_name=args.preset,
            mode=mode,
            cue_count=args.cues,
            enable_loops=not args.no_loops,
            bar_labels=not args.plain_labels,
            skip_existing=skip_existing,
            device=args.device,
            use_cache=not args.no_cache,
        )
        return p, meta, plan

    # Demucs on MPS runs sequentially cleanly without GPU memory thrashing
    workers = 1 if mode == "deep" else args.workers
    if workers == 1:
        for i, p in enumerate(tracks, 1):
            try:
                tp, meta, plan = _worker(p)
                metas[tp] = meta
                plans.append(plan)
                if mode == "deep" and not plan.skipped:
                    print(f"  [{i:3d}/{len(tracks)}] {p.name[:48]} -> E{plan.energy_1_10} {plan.bpm} BPM")
            except Exception as exc:
                errors.append((p.name, str(exc)))
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [(p, ex.submit(_worker, p)) for p in tracks]
            for p, fut in futs:
                try:
                    tp, meta, plan = fut.result()
                    metas[tp] = meta
                    plans.append(plan)
                except Exception as exc:
                    errors.append((p.name, str(exc)))

    to_write = [pl for pl in plans if not pl.skipped]
    skipped = [pl for pl in plans if pl.skipped]

    for i, pl in enumerate(to_write[: args.show], 1):
        cue_str = " | ".join(f"{c.label}@{_fmt_ms(c.pos_ms)}" for c in pl.cues)
        lp_str = "  loops: " + ", ".join(f"{lp.label}[{_fmt_ms(lp.start_ms)}-{_fmt_ms(lp.end_ms)}]" for lp in pl.loops) if pl.loops else ""
        print(f"{i:3d}. {pl.path.name[:40]:40} [{pl.preset:5} {pl.bpm:5.1f} E{pl.energy_1_10:<2}] {cue_str}{lp_str}")
    if len(to_write) > args.show:
        print(f"  ... ({len(to_write) - args.show} more tracks; pass --show {len(to_write)} to print all)")

    print(f"\nSummary: ready={len(to_write)}, skipped={len(skipped)}, errors={len(errors)}")
    for name, err in errors:
        print(f"  ERROR: {name}: {err}")

    if not args.go:
        print("Dry-run mode — no audio files were modified. Re-run with --go to apply.")
        return 1 if errors else 0

    if not to_write:
        print("Nothing to write (all tracks already marked). Use --overwrite to replace existing cues.")
        return 1 if errors else 0

    # Save backup BEFORE modifying any file
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_file = BACKUP_DIR / f"{_safe_slug(label)}_backup_{ts}.json"
    backup_rows = []
    for pl in to_write:
        meta = metas[pl.path]
        backup_rows.append({
            "path": str(pl.path),
            "ext": meta.ext,
            "raw_m1": base64.b64encode(meta.raw_markers1).decode("ascii") if meta.raw_markers1 is not None else None,
            "raw_m2": base64.b64encode(meta.raw_markers2).decode("ascii") if meta.raw_markers2 is not None else None,
        })
    backup_file.write_text(
        json.dumps({"created_at": datetime.now().isoformat(), "target": label, "files": backup_rows}, ensure_ascii=False),
        encoding="utf-8",
    )

    written = 0
    for pl in to_write:
        try:
            write_track_markers(pl.path, pl.cues, pl.loops, metas[pl.path])
            written += 1
        except Exception as exc:
            errors.append((pl.path.name, f"write failed: {exc}"))

    log.info("prep target=%s mode=%s preset=%s written=%d skipped=%d errors=%d backup=%s", label, mode, args.preset, written, len(skipped), len(errors), backup_file)
    print(f"Written: {written}/{len(to_write)} | Backup: {backup_file}")
    print("Restart Serato DJ Pro (Cmd+Q -> reopen) to reload updated tags.")
    return 1 if errors else 0


def cmd_audit(args: argparse.Namespace, log: logging.Logger) -> int:
    label, tracks, _ = _resolve_inputs(args.crate, args.folder)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(audit_track, tracks))
    md = format_audit_markdown(label, rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / f"audit_{_safe_slug(label)}.md"
    out_path.write_text(md, encoding="utf-8")
    log.info("audit target=%s tracks=%d report=%s", label, len(rows), out_path)
    print(md)
    print(f"Saved report: {out_path}")
    return 0


def cmd_set(args: argparse.Namespace, log: logging.Logger) -> int:
    label, tracks, template = _resolve_inputs(args.crate, args.folder)
    out_name = args.output_name or f"{label} [SET]"
    out_crate = SUBCRATES_DIR / f"{out_name}.crate"

    def _load(p: Path) -> SetTrack | None:
        meta = read_track_metadata(p)
        if meta.beatgrid is None:
            return None
        feats = get_bar_features(p, meta.beatgrid, mode="fast", use_cache=True)
        return SetTrack(
            path=p,
            bpm=round(feats.bpm, 1),
            key_raw=meta.key_raw,
            camelot=to_camelot(meta.key_raw),
            energy=feats.energy_1_10,
            lufs=round(feats.lufs, 1),
        )

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        loaded = [t for t in ex.map(_load, tracks) if t is not None]

    ordered = order_set(loaded, curve=args.curve)
    clashes = sum(1 for _, note in ordered if "clash" in note)
    jumps = sum(1 for _, note in ordered if "jump" in note)

    lines = [
        f"# Set Order: `{out_name}` (curve: `{args.curve}`)",
        "",
        f"- Треков: **{len(ordered)}** | Гармоничных/близких переходов: **{max(0, len(ordered) - 1 - clashes)}/{max(0, len(ordered) - 1)}** | Резких BPM-скачков (>12%): **{jumps}**",
        "",
        "| # | Трек | BPM | Key | Cam | E | Переход |",
        "|---|---|---:|---|---|---:|---|",
    ]
    for i, (st, note) in enumerate(ordered, 1):
        lines.append(f"| {i} | {st.path.name} | {st.bpm:.1f} | {st.key_raw or '—'} | {fmt_camelot(st.camelot)} | {st.energy} | {note} |")
    md = "\n".join(lines) + "\n"

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"set_{_safe_slug(out_name)}.md"
    report_path.write_text(md, encoding="utf-8")

    for line in lines[: min(len(lines), 7 + args.show)]:
        print(line)
    if len(ordered) > args.show:
        print(f"... ({len(ordered) - args.show} more rows in {report_path})")

    if not args.go:
        print(f"\nDry-run mode — crate NOT written (target: {out_crate}). Re-run with --go to save.")
        return 0

    write_crate_tracks(out_crate, [st.path for st, _ in ordered], template_crate=template)
    log.info("set target=%s out=%s tracks=%d curve=%s", label, out_crate, len(ordered), args.curve)
    print(f"\nSaved Serato crate: {out_crate}\nSaved setlist: {report_path}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    label, tracks, _ = _resolve_inputs(args.crate, args.folder)

    def _check(p: Path) -> tuple[str, str | None]:
        try:
            meta = read_track_metadata(p)
            if meta.beatgrid is None:
                return p.name, "missing BeatGrid"
            if args.decode:
                res = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "null", "-"], capture_output=True, text=True)
                if res.returncode != 0 or (meta.ext == ".m4a" and res.stderr.strip()):
                    return p.name, f"ffmpeg: {res.stderr.strip()[:160]}"
            return p.name, None
        except Exception as exc:
            return p.name, str(exc)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_check, tracks))
    fails = [(n, e) for n, e in results if e]
    print(f"Verified {label!r}: {len(results) - len(fails)}/{len(results)} OK, failures={len(fails)}")
    for n, e in fails:
        print(f"  FAIL: {n}: {e}")
    return 1 if fails else 0


def cmd_restore(args: argparse.Namespace, log: logging.Logger) -> int:
    payload = json.loads(args.backup.expanduser().read_text(encoding="utf-8"))
    files = payload["files"]
    if not args.go:
        print(f"Dry-run: would restore {len(files)} files from {args.backup}. Pass --go to apply.")
        return 0
    for row in files:
        p = Path(row["path"])
        m1_b64 = row.get("raw_m1") if "raw_m1" in row else row.get("prev", {}).get("Serato Markers_" if row["ext"] == ".mp3" else "markers")
        m2_b64 = row.get("raw_m2") if "raw_m2" in row else row.get("prev", {}).get("Serato Markers2" if row["ext"] == ".mp3" else "markersv2")
        m1 = base64.b64decode(m1_b64) if m1_b64 else None
        m2 = base64.b64decode(m2_b64) if m2_b64 else None
        restore_raw_markers(p, m1, m2)
    log.info("restore backup=%s count=%d", args.backup, len(files))
    print(f"Restored {len(files)} files from {args.backup}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="serato-prep", description="Serato DJ Pro cue, saved-loop, audit, and harmonic set builder.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("crates", help="List available Serato subcrates.")

    def _add_source(p: argparse.ArgumentParser) -> None:
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument("--crate", help="Serato crate name (or path to .crate file).")
        g.add_argument("--folder", help="Folder containing MP3/M4A tracks.")
        p.add_argument("--workers", type=int, default=8, help="Parallel CPU workers (fast mode / audit).")

    p_prep = sub.add_parser("prep", help="Plan (or write with --go) Hot Cues and Saved Loops.")
    _add_source(p_prep)
    p_prep.add_argument("--preset", choices=("auto", "house", "pop", "trap"), default="auto")
    p_prep.add_argument("--cues", type=int, choices=(5, 8), default=8)
    p_prep.add_argument("--deep", action="store_true", help="Use local Demucs (htdemucs on Apple MPS) 4-stem separation.")
    p_prep.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    p_prep.add_argument("--no-loops", action="store_true", help="Skip Saved Loops (IN/OUT).")
    p_prep.add_argument("--plain-labels", action="store_true", help="Use plain labels without bar counts.")
    p_prep.add_argument("--overwrite", action="store_true", help="Replace existing cues/loops (default skips already marked tracks).")
    p_prep.add_argument("--no-cache", action="store_true", help="Ignore cached bar envelopes.")
    p_prep.add_argument("--limit", type=int, default=0, help="Process only first N tracks.")
    p_prep.add_argument("--show", type=int, default=20, help="Max tracks printed in preview.")
    p_prep.add_argument("--go", action="store_true", help="Actually write tags (with backup). Without this flag runs dry-run.")

    p_audit = sub.add_parser("audit", help="Run pre-gig quality check (fake-320, LUFS, silence, half/double BPM).")
    _add_source(p_audit)

    p_set = sub.add_parser("set", help="Create a new harmonically & energy-ordered Serato `.crate`.")
    _add_source(p_set)
    p_set.add_argument("--curve", choices=("wave", "ramp", "peak"), default="wave")
    p_set.add_argument("--output-name", help="Name for the new subcrate (default: `<crate> [SET]`).")
    p_set.add_argument("--show", type=int, default=25, help="Rows printed in terminal preview.")
    p_set.add_argument("--go", action="store_true", help="Write the new `.crate` into Serato Subcrates.")

    p_ver = sub.add_parser("verify", help="Verify Serato tags (and optional full ffmpeg decode).")
    _add_source(p_ver)
    p_ver.add_argument("--decode", action="store_true", help="Run full ffmpeg decode check on every track.")

    p_res = sub.add_parser("restore", help="Restore original marker bytes from a backup JSON.")
    p_res.add_argument("backup", type=Path, help="Path to backup JSON file.")
    p_res.add_argument("--go", action="store_true", help="Actually overwrite files with backup markers.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log = _setup_logging()
    try:
        if args.cmd == "crates":
            return cmd_crates(args)
        if args.cmd == "prep":
            return cmd_prep(args, log)
        if args.cmd == "audit":
            return cmd_audit(args, log)
        if args.cmd == "set":
            return cmd_set(args, log)
        if args.cmd == "verify":
            return cmd_verify(args)
        if args.cmd == "restore":
            return cmd_restore(args, log)
    except Exception as exc:
        log.exception("Command %s failed", args.cmd)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
