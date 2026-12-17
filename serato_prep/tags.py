"""Binary Serato DJ Pro tag, container (MP3 ID3v2.3/v2.4 & MP4/fMP4), and crate I/O."""

from __future__ import annotations

import base64
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .presets import RGB

SERATO_DIR = Path.home() / "Music/_Serato_"
SUBCRATES_DIR = SERATO_DIR / "Subcrates"
BACKUP_DIR = Path.home() / "Music/_Serato_Backup"

MP4_PREFIX_M1 = b"application/octet-stream\x00\x00Serato Markers_\x00"
MP4_PREFIX_M2 = b"application/octet-stream\x00\x00Serato Markers2\x00"
MP4_PREFIX_BG = b"application/octet-stream\x00\x00Serato BeatGrid\x00"
CRATE_VERSION = "1.0/Serato ScratchLive Crate".encode("utf-16-be")


@dataclass(frozen=True)
class CuePoint:
    index: int
    pos_ms: int
    color: RGB
    label: str


@dataclass(frozen=True)
class SavedLoop:
    index: int
    start_ms: int
    end_ms: int
    color: RGB
    label: str
    locked: bool = False


@dataclass(frozen=True)
class BeatGrid:
    """Supports both constant single-marker and dynamic multi-marker Serato BeatGrids."""

    non_terminal: tuple[tuple[float, int], ...]
    terminal_pos: float
    terminal_bpm: float

    @property
    def primary_bpm(self) -> float:
        return self.terminal_bpm

    @property
    def anchor_sec(self) -> float:
        return self.non_terminal[0][0] if self.non_terminal else self.terminal_pos

    def beat_times(self, duration_sec: float) -> list[float]:
        """Generate ordered beat positions covering [0, duration_sec]."""
        beats: list[float] = []
        if self.non_terminal:
            first_pos, first_count = self.non_terminal[0]
            next_pos = self.non_terminal[1][0] if len(self.non_terminal) > 1 else self.terminal_pos
            head_beat = (next_pos - first_pos) / max(first_count, 1)
        else:
            first_pos = self.terminal_pos
            head_beat = 60.0 / self.terminal_bpm

        # Walk backward strictly in multiples of head_beat so anchor index is preserved
        t = first_pos
        pre: list[float] = []
        if head_beat > 0.1:
            while t - head_beat >= -0.015:
                t -= head_beat
                pre.append(max(0.0, t))
        beats.extend(reversed(pre))

        # Interior dynamic segments
        for i, (start_t, count) in enumerate(self.non_terminal):
            end_t = self.non_terminal[i + 1][0] if i + 1 < len(self.non_terminal) else self.terminal_pos
            if count <= 0:
                continue
            step = (end_t - start_t) / count
            for k in range(count):
                beats.append(start_t + k * step)

        # Terminal constant segment
        tail_beat = 60.0 / self.terminal_bpm
        t = self.terminal_pos
        while t < duration_sec:
            beats.append(t)
            t += tail_beat
        return beats

    def bar_times(self, duration_sec: float) -> tuple[list[float], int]:
        """Return 4/4 bar-start timestamps aligned to `anchor_sec`, plus index of anchor bar."""
        beats = self.beat_times(duration_sec)
        if not beats:
            return [], 0
        anchor_beat_idx = min(range(len(beats)), key=lambda i: abs(beats[i] - self.anchor_sec))
        phase = anchor_beat_idx % 4
        bars = [beats[i] for i in range(phase, len(beats), 4)]
        anchor_bar_idx = anchor_beat_idx // 4
        return bars, anchor_bar_idx


@dataclass
class TrackMetadata:
    ext: str
    beatgrid: BeatGrid | None
    has_overview: bool
    key_raw: str
    bpm_tag: float | None
    track_color: RGB
    bpm_lock: bool
    existing_cues: list[CuePoint]
    existing_loops: list[SavedLoop]
    extra_m2_entries: list[tuple[str, bytes]]
    raw_markers1: bytes | None
    raw_markers2: bytes | None


# ---------- Generic binary utilities ----------

def encode_serato32(value: int) -> bytes:
    return bytes([
        (value >> 21) & 0x7F,
        (value >> 14) & 0x7F,
        (value >> 7) & 0x7F,
        value & 0x7F,
    ])


def decode_serato32(buf: bytes) -> int:
    return ((buf[0] & 0x7F) << 21) | ((buf[1] & 0x7F) << 14) | ((buf[2] & 0x7F) << 7) | (buf[3] & 0x7F)


def wrap_b64_72(raw: bytes, trailing_nl: bool) -> bytes:
    encoded = base64.b64encode(raw)
    chunks = [encoded[i:i + 72] for i in range(0, len(encoded), 72)]
    body = b"\n".join(chunks)
    return body + b"\n" if (trailing_nl and body) else body


def decode_serato_b64(buf: bytes) -> bytes:
    cleaned = buf.replace(b"\n", b"").replace(b"\r", b"").rstrip(b"\x00")
    rem = len(cleaned) % 4
    if rem == 1:
        cleaned += b"A=="
    elif rem:
        cleaned += b"=" * (4 - rem)
    return base64.b64decode(cleaned)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    stat = path.stat()
    fd, tmp_name = tempfile.mkstemp(prefix=".serato_prep_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, stat.st_mode)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _rgb_to_int(rgb: RGB) -> int:
    return (rgb[0] << 16) | (rgb[1] << 8) | rgb[2]


# ---------- Serato Crates ----------

def _parse_tlv(buf: bytes) -> list[tuple[str, bytes]]:
    i = 0
    out: list[tuple[str, bytes]] = []
    limit = len(buf)
    while i + 8 <= limit:
        tag = buf[i:i + 4].decode("latin1")
        length = struct.unpack(">I", buf[i + 4:i + 8])[0]
        out.append((tag, buf[i + 8:i + 8 + length]))
        i += 8 + length
    return out


def _make_tlv(tag: str, payload: bytes) -> bytes:
    return tag.encode("latin1") + struct.pack(">I", len(payload)) + payload


def list_crates(subcrates_dir: Path = SUBCRATES_DIR) -> list[Path]:
    if not subcrates_dir.exists():
        return []
    return sorted(subcrates_dir.glob("*.crate"), key=lambda p: p.stem.lower())


def find_crate(name: str, subcrates_dir: Path = SUBCRATES_DIR) -> Path:
    """Resolve crate by path, exact stem, or stripped case-insensitive stem."""
    direct = Path(name).expanduser()
    if direct.is_file():
        return direct
    target = name.removesuffix(".crate").strip().lower()
    candidates = list_crates(subcrates_dir)
    for crate in candidates:
        if crate.stem == name.removesuffix(".crate"):
            return crate
    for crate in candidates:
        if crate.stem.strip().lower() == target:
            return crate
    available = ", ".join(repr(c.stem) for c in candidates)
    raise FileNotFoundError(f"Crate {name!r} not found. Available: {available}")


def read_crate_tracks(crate_path: Path) -> list[Path]:
    raw = crate_path.read_bytes()
    tracks: list[Path] = []
    for tag, val in _parse_tlv(raw):
        if tag == "otrk":
            for stag, sval in _parse_tlv(val):
                if stag == "ptrk":
                    rel = sval.decode("utf-16-be")
                    p_root = Path("/") / rel
                    tracks.append(p_root)
    return tracks


def write_crate_tracks(
    crate_path: Path,
    tracks: list[Path],
    template_crate: Path | None = None,
) -> None:
    """Write a native Serato `.crate` preserving column layout from `template_crate`."""
    parts: list[bytes] = [_make_tlv("vrsn", CRATE_VERSION)]
    if template_crate and template_crate.is_file():
        for tag, val in _parse_tlv(template_crate.read_bytes()):
            if tag in ("osrt", "ovct"):
                parts.append(_make_tlv(tag, val))
    else:
        for col, width in (("song", "250"), ("artist", "250"), ("bpm", "30"), ("key", "30"), ("length", "250")):
            inner = _make_tlv("tvcn", col.encode("utf-16-be")) + _make_tlv("tvcw", width.encode("utf-16-be"))
            parts.append(_make_tlv("ovct", inner))

    for track in tracks:
        rel = str(track.resolve()).lstrip("/")
        ptrk = _make_tlv("ptrk", rel.encode("utf-16-be"))
        parts.append(_make_tlv("otrk", ptrk))

    crate_path.parent.mkdir(parents=True, exist_ok=True)
    if crate_path.exists():
        atomic_write_bytes(crate_path, b"".join(parts))
    else:
        crate_path.write_bytes(b"".join(parts))


# ---------- Serato BeatGrid / Markers codecs ----------

def parse_beatgrid(raw: bytes) -> BeatGrid:
    if len(raw) < 14 or raw[:2] != b"\x01\x00":
        raise ValueError(f"Invalid Serato BeatGrid header: {raw[:6].hex()}")
    count = struct.unpack(">I", raw[2:6])[0]
    if count < 1 or len(raw) < 6 + count * 8:
        raise ValueError(f"Truncated Serato BeatGrid (count={count}, len={len(raw)})")
    pos = 6
    non_terminal: list[tuple[float, int]] = []
    for _ in range(count - 1):
        sec, beats = struct.unpack(">fI", raw[pos:pos + 8])
        non_terminal.append((float(sec), int(beats)))
        pos += 8
    term_pos, term_bpm = struct.unpack(">ff", raw[pos:pos + 8])
    return BeatGrid(tuple(non_terminal), float(term_pos), float(term_bpm))


def decode_markers2(
    payload: bytes,
) -> tuple[RGB, bool, list[CuePoint], list[SavedLoop], list[tuple[str, bytes]]]:
    if not payload.startswith(b"\x01\x01"):
        raise ValueError("Invalid Serato Markers2 outer header")
    dec = decode_serato_b64(payload[2:])
    if not dec.startswith(b"\x01\x01"):
        raise ValueError("Invalid Serato Markers2 inner header")

    track_color: RGB = (0xFF, 0xFF, 0xFF)
    bpm_lock = False
    cues: list[CuePoint] = []
    loops: list[SavedLoop] = []
    extras: list[tuple[str, bytes]] = []

    i = 2
    n = len(dec)
    while i < n and dec[i] != 0:
        nul = dec.find(b"\x00", i)
        if nul == -1 or nul + 5 > n:
            break
        etype = dec[i:nul].decode("latin1")
        elen = struct.unpack(">I", dec[nul + 1:nul + 5])[0]
        body = dec[nul + 5:nul + 5 + elen]
        i = nul + 5 + elen
        if etype == "COLOR" and len(body) >= 4:
            track_color = (body[1], body[2], body[3])
        elif etype == "BPMLOCK" and len(body) >= 1:
            bpm_lock = bool(body[0])
        elif etype == "CUE" and len(body) >= 13:
            idx = body[1]
            pos_ms = struct.unpack(">I", body[2:6])[0]
            rgb = (body[7], body[8], body[9])
            label = body[12:].partition(b"\x00")[0].decode("utf-8", errors="replace")
            cues.append(CuePoint(idx, pos_ms, rgb, label))
        elif etype == "LOOP" and len(body) >= 21:
            _, idx, start_ms, end_ms, _, argb, _, locked = struct.unpack(">cBII4s4sB?", body[:20])
            label = body[20:].partition(b"\x00")[0].decode("utf-8", errors="replace")
            loops.append(SavedLoop(idx, start_ms, end_ms, (argb[1], argb[2], argb[3]), label, locked))
        else:
            extras.append((etype, body))
    return track_color, bpm_lock, cues, loops, extras


def encode_markers1_mp3(
    cues: list[CuePoint],
    loops: list[SavedLoop],
    track_color: RGB = (0xFF, 0xFF, 0xFF),
) -> bytes:
    """Encode 318-byte ID3 `Serato Markers_` (slots 0..4 cues, slots 5..13 saved loops)."""
    cue_map = {c.index: c for c in cues if 0 <= c.index < 5}
    loop_map = {lp.index: lp for lp in loops if 0 <= lp.index < 9}
    parts = [b"\x02\x05", struct.pack(">I", 14)]
    for slot in range(14):
        if slot < 5:
            cue = cue_map.get(slot)
            if cue is not None:
                entry = (
                    b"\x00" + encode_serato32(cue.pos_ms)
                    + b"\x7f\x7f\x7f\x7f\x7f"
                    + b"\x00\x7f\x7f\x7f\x7f\x7f"
                    + encode_serato32(_rgb_to_int(cue.color))
                    + b"\x01\x00"
                )
            else:
                entry = b"\x7f" * 10 + b"\x00" + b"\x7f" * 5 + b"\x00\x00\x00\x00\x00\x00"
        else:
            loop = loop_map.get(slot - 5)
            if loop is not None:
                entry = (
                    b"\x00" + encode_serato32(loop.start_ms)
                    + b"\x00" + encode_serato32(loop.end_ms)
                    + b"\x00\x7f\x7f\x7f\x7f\x7f"
                    + encode_serato32(_rgb_to_int(loop.color))
                    + b"\x03" + (b"\x01" if loop.locked else b"\x00")
                )
            else:
                entry = b"\x7f" * 10 + b"\x00" + b"\x7f" * 5 + b"\x00\x00\x00\x00\x03\x00"
        parts.append(entry)
    parts.append(encode_serato32(_rgb_to_int(track_color)))
    out = b"".join(parts)
    if len(out) != 318:
        raise AssertionError(f"Expected 318 bytes for MP3 Markers_, got {len(out)}")
    return out


def encode_markers1_mp4_raw(
    cues: list[CuePoint],
    loops: list[SavedLoop],
    track_color: RGB = (0xFF, 0xFF, 0xFF),
) -> bytes:
    """Encode 318-byte MP4 `com.serato.dj:markers` payload (before outer base64)."""
    cue_map = {c.index: c for c in cues if 0 <= c.index < 5}
    loop_map = {lp.index: lp for lp in loops if 0 <= lp.index < 9}
    parts = [MP4_PREFIX_M1, b"\x02\x05", struct.pack(">I", 14)]
    for slot in range(14):
        if slot < 5:
            cue = cue_map.get(slot)
            if cue is not None:
                entry = (
                    struct.pack(">II", cue.pos_ms, 0xFFFFFFFF)
                    + b"\x00"
                    + struct.pack(">II", 0xFFFFFFFF, _rgb_to_int(cue.color))
                    + b"\x01\x00"
                )
            else:
                entry = (
                    struct.pack(">II", 0xFFFFFFFF, 0xFFFFFFFF)
                    + b"\x00"
                    + struct.pack(">II", 0xFFFFFFFF, 0)
                    + b"\x00\x00"
                )
        else:
            loop = loop_map.get(slot - 5)
            if loop is not None:
                entry = (
                    struct.pack(">II", loop.start_ms, loop.end_ms)
                    + b"\x00"
                    + struct.pack(">II", 0xFFFFFFFF, _rgb_to_int(loop.color))
                    + b"\x03" + (b"\x01" if loop.locked else b"\x00")
                )
            else:
                entry = (
                    struct.pack(">II", 0xFFFFFFFF, 0xFFFFFFFF)
                    + b"\x00"
                    + struct.pack(">II", 0xFFFFFFFF, 0)
                    + b"\x03\x00"
                )
        parts.append(entry)
    parts.append(struct.pack(">I", _rgb_to_int(track_color)))
    out = b"".join(parts)
    if len(out) != 318:
        raise AssertionError(f"Expected 318 bytes for MP4 Markers_, got {len(out)}")
    return out


def encode_markers2(
    cues: list[CuePoint],
    loops: list[SavedLoop],
    track_color: RGB = (0xFF, 0xFF, 0xFF),
    bpm_lock: bool = False,
    extras: list[tuple[str, bytes]] | None = None,
) -> bytes:
    """Encode `Serato Markers2` payload supporting up to 8 Hot Cues + Saved Loops."""
    entries: list[bytes] = [
        b"COLOR\x00" + struct.pack(">I", 4) + bytes([0x00, *track_color]),
    ]
    for cue in sorted(cues, key=lambda c: c.index):
        body = (
            bytes([0x00, cue.index])
            + struct.pack(">I", cue.pos_ms)
            + bytes([0x00, *cue.color, 0x00, 0x00])
            + cue.label.encode("utf-8")
            + b"\x00"
        )
        entries.append(b"CUE\x00" + struct.pack(">I", len(body)) + body)

    for loop in sorted(loops, key=lambda lp: lp.index):
        argb = bytes([0x00, *loop.color])
        body = (
            struct.pack(
                ">cBII4s4sB?",
                b"\x00",
                loop.index,
                loop.start_ms,
                loop.end_ms,
                b"\xff\xff\xff\xff",
                argb,
                0,
                loop.locked,
            )
            + loop.label.encode("utf-8")
            + b"\x00"
        )
        entries.append(b"LOOP\x00" + struct.pack(">I", len(body)) + body)

    entries.append(b"BPMLOCK\x00" + struct.pack(">I", 1) + bytes([1 if bpm_lock else 0]))
    for etype, ebody in extras or []:
        entries.append(etype.encode("latin1") + b"\x00" + struct.pack(">I", len(ebody)) + ebody)

    inner = b"\x01\x01" + b"".join(entries)
    raw = b"\x01\x01" + wrap_b64_72(inner, trailing_nl=False)
    target_len = max(470, ((len(raw) + 1 + 63) // 64) * 64) if len(raw) >= 470 else 470
    return raw + b"\x00" * (target_len - len(raw))


# ---------- ID3v2.3 / v2.4 (MP3) ----------

def _decode_id3_text(body: bytes) -> str:
    if not body:
        return ""
    enc = body[0]
    raw = body[1:]
    codec = {0: "latin1", 1: "utf-16", 2: "utf-16-be", 3: "utf-8"}.get(enc, "latin1")
    return raw.decode(codec, errors="replace").strip("\x00 ")


def _read_id3(data: bytes) -> tuple[int, int, list[tuple[bytes, bytes, bytes]], int, int]:
    if data[:3] != b"ID3":
        raise ValueError("Missing ID3v2 tag header")
    ver, rev, flags = data[3], data[4], data[5]
    if ver not in (3, 4):
        raise ValueError(f"Unsupported ID3 version 2.{ver}.{rev}")
    if flags & 0xBF:  # allow extended header (0x40), reject unsync/footer flags
        raise ValueError(f"Unsupported ID3 header flags: 0x{flags:02x}")
    tag_size = decode_serato32(data[6:10])
    pos = 10
    if flags & 0x40:
        ext_sz = decode_serato32(data[pos:pos + 4]) if ver == 4 else 4 + struct.unpack(">I", data[pos:pos + 4])[0]
        pos += ext_sz
    end = 10 + tag_size
    frames: list[tuple[bytes, bytes, bytes]] = []
    while pos + 10 <= end:
        fid = data[pos:pos + 4]
        if fid == b"\x00\x00\x00\x00":
            break
        fsz = decode_serato32(data[pos + 4:pos + 8]) if ver == 4 else struct.unpack(">I", data[pos + 4:pos + 8])[0]
        fflags = data[pos + 8:pos + 10]
        body = data[pos + 10:pos + 10 + fsz]
        if len(body) != fsz:
            raise ValueError(f"Truncated ID3 frame {fid!r}")
        frames.append((fid, fflags, body))
        pos += 10 + fsz
    return ver, rev, frames, end, max(0, end - pos)


def _split_geob(body: bytes) -> tuple[str | None, bytes]:
    if not body or body[0] not in (0, 3):
        return None, b""
    codec = "utf-8" if body[0] == 3 else "latin1"
    parts = body[1:].split(b"\x00", 3)
    if len(parts) < 4:
        return None, b""
    return parts[2].decode(codec, errors="replace"), parts[3]


def _make_geob(desc: str, payload: bytes) -> bytes:
    return b"\x00application/octet-stream\x00\x00" + desc.encode("latin1") + b"\x00" + payload


def _rewrite_mp3(data: bytes, raw_m1: bytes | None, raw_m2: bytes | None) -> bytes:
    ver, rev, frames, audio_offset, old_padding = _read_id3(data)
    kept = []
    for fid, fflags, body in frames:
        if fid == b"GEOB":
            desc, _ = _split_geob(body)
            if desc in ("Serato Markers_", "Serato Markers2"):
                continue
        kept.append((fid, fflags, body))
    if raw_m1 is not None:
        kept.append((b"GEOB", b"\x00\x00", _make_geob("Serato Markers_", raw_m1)))
    if raw_m2 is not None:
        kept.append((b"GEOB", b"\x00\x00", _make_geob("Serato Markers2", raw_m2)))

    encoded = []
    for fid, fflags, body in kept:
        sz_b = encode_serato32(len(body)) if ver == 4 else struct.pack(">I", len(body))
        encoded.append(fid + sz_b + fflags + body)
    blob = b"".join(encoded)
    old_size = audio_offset - 10
    new_size = old_size if len(blob) <= old_size else len(blob) + max(old_padding, 1024)
    header = b"ID3" + bytes([ver, rev, 0]) + encode_serato32(new_size)
    return header + blob + (b"\x00" * (new_size - len(blob))) + data[audio_offset:]


# ---------- MP4 / fragmented MP4 (M4A) ----------

def _iter_boxes(buf: bytes, start: int = 0, end: int | None = None) -> list[tuple[bytes, int, int, int]]:
    limit = len(buf) if end is None else end
    out = []
    pos = start
    while pos + 8 <= limit:
        sz, typ = struct.unpack(">I4s", buf[pos:pos + 8])
        hdr = 8
        if sz == 1:
            sz = struct.unpack(">Q", buf[pos + 8:pos + 16])[0]
            hdr = 16
        elif sz == 0:
            sz = limit - pos
        if sz < hdr or pos + sz > limit:
            raise ValueError(f"Malformed MP4 box {typ!r} at offset {pos}")
        out.append((typ, pos, pos + hdr, pos + sz))
        pos += sz
    if pos != limit:
        raise ValueError(f"Unexpected trailing {limit - pos} bytes inside MP4 container")
    return out


def _make_box(typ: bytes, payload: bytes) -> bytes:
    total = 8 + len(payload)
    if total > 0xFFFFFFFF:
        return struct.pack(">I4sQ", 1, typ, total) + payload
    return struct.pack(">I4s", total, typ) + payload


def _parse_freeform(payload: bytes) -> tuple[bytes, bytes, bytes]:
    mean = name = val = b""
    for typ, _, ds, de in _iter_boxes(payload):
        body = payload[ds:de]
        if typ == b"mean":
            mean = body[4:]
        elif typ == b"name":
            name = body[4:]
        elif typ == b"data":
            val = body[8:]
    return mean, name, val


def _make_freeform(mean: str, name: str, data_bytes: bytes) -> bytes:
    return _make_box(
        b"----",
        _make_box(b"mean", b"\x00\x00\x00\x00" + mean.encode("latin1"))
        + _make_box(b"name", b"\x00\x00\x00\x00" + name.encode("latin1"))
        + _make_box(b"data", struct.pack(">II", 1, 0) + data_bytes),
    )


def _shift_chunk_offsets_in_moov(moov_bytes: bytes, threshold: int, delta: int) -> bytes:
    """Shift stco/co64 entries >= `threshold` inside `moov` when `moov` grows before `mdat`."""
    buf = bytearray(moov_bytes)

    def walk(start: int, end: int) -> None:
        for typ, _, ds, de in _iter_boxes(buf, start, end):
            if typ in (b"moov", b"trak", b"mdia", b"minf", b"stbl"):
                walk(ds, de)
            elif typ == b"stco":
                count = struct.unpack(">I", buf[ds + 4:ds + 8])[0]
                for i in range(count):
                    off_pos = ds + 8 + i * 4
                    val = struct.unpack(">I", buf[off_pos:off_pos + 4])[0]
                    if val >= threshold:
                        updated = val + delta
                        if not (0 <= updated <= 0xFFFFFFFF):
                            raise ValueError("stco 32-bit offset overflow after moov resize")
                        struct.pack_into(">I", buf, off_pos, updated)
            elif typ == b"co64":
                count = struct.unpack(">I", buf[ds + 4:ds + 8])[0]
                for i in range(count):
                    off_pos = ds + 8 + i * 8
                    val = struct.unpack(">Q", buf[off_pos:off_pos + 8])[0]
                    if val >= threshold:
                        struct.pack_into(">Q", buf, off_pos, val + delta)

    walk(0, len(buf))
    return bytes(buf)


def _check_fmp4_safety(data: bytes) -> None:
    for typ, _, ds, de in _iter_boxes(data):
        if typ == b"mfra":
            raise ValueError("Fragmented MP4 contains mfra box with absolute moof offsets")
        if typ == b"moof":
            for bt, _, bds, bde in _iter_boxes(data, ds, de):
                if bt == b"traf":
                    for ct, _, cds, cde in _iter_boxes(data, bds, bde):
                        if ct == b"tfhd":
                            flags = struct.unpack(">I", data[cds:cds + 4])[0] & 0xFFFFFF
                            if flags & 0x000001:
                                raise ValueError("Fragmented MP4 uses tfhd base-data-offset-present")


def _rebuild_meta_box(meta_bytes: bytes | None, raw_m1: bytes | None, raw_m2: bytes | None) -> bytes:
    if meta_bytes is None:
        hdlr = _make_box(b"hdlr", b"\x00\x00\x00\x00\x00\x00\x00\x00mdirappl" + b"\x00" * 9)
        items = []
        if raw_m1 is not None:
            items.append(_make_freeform("com.serato.dj", "markers", raw_m1))
        if raw_m2 is not None:
            items.append(_make_freeform("com.serato.dj", "markersv2", raw_m2))
        return _make_box(b"meta", b"\x00\x00\x00\x00" + hdlr + _make_box(b"ilst", b"".join(items)))

    old_len = len(meta_bytes)
    hdr = 16 if struct.unpack(">I", meta_bytes[:4])[0] == 1 else 8
    ver_flags = meta_bytes[hdr:hdr + 4]
    kept_children: list[bytes] = []
    saw_ilst = False
    for typ, bs, ds, de in _iter_boxes(meta_bytes, hdr + 4, old_len):
        if typ == b"free":
            continue
        if typ != b"ilst":
            kept_children.append(meta_bytes[bs:de])
            continue
        saw_ilst = True
        ilst_items: list[bytes] = []
        for it_typ, ibs, ids, ide in _iter_boxes(meta_bytes, ds, de):
            if it_typ == b"----":
                mean, name, _ = _parse_freeform(meta_bytes[ids:ide])
                if mean == b"com.serato.dj" and name in (b"markers", b"markersv2"):
                    continue
            ilst_items.append(meta_bytes[ibs:ide])
        if raw_m1 is not None:
            ilst_items.append(_make_freeform("com.serato.dj", "markers", raw_m1))
        if raw_m2 is not None:
            ilst_items.append(_make_freeform("com.serato.dj", "markersv2", raw_m2))
        kept_children.append(_make_box(b"ilst", b"".join(ilst_items)))

    if not saw_ilst:
        ilst_items = []
        if raw_m1 is not None:
            ilst_items.append(_make_freeform("com.serato.dj", "markers", raw_m1))
        if raw_m2 is not None:
            ilst_items.append(_make_freeform("com.serato.dj", "markersv2", raw_m2))
        kept_children.append(_make_box(b"ilst", b"".join(ilst_items)))

    core_len = 12 + sum(len(c) for c in kept_children)
    spare = old_len - core_len
    if spare >= 8:
        free_box = _make_box(b"free", b"\x00" * (spare - 8))
    elif spare == 0:
        free_box = b""
    else:
        free_box = _make_box(b"free", b"\x00" * 512)
    return _make_box(b"meta", ver_flags + b"".join(kept_children) + free_box)


def _rewrite_mp4(data: bytes, raw_m1: bytes | None, raw_m2: bytes | None) -> bytes:
    """Rewrite Serato freeform atoms in both standard MP4 (shifting stco/co64) and fMP4."""
    _check_fmp4_safety(data)
    tops = _iter_boxes(data)
    new_tops: list[bytes] = []
    for typ, bs, ds, de in tops:
        if typ != b"moov":
            new_tops.append(data[bs:de])
            continue
        moov_children = []
        saw_udta = False
        for t2, b2s, d2s, d2e in _iter_boxes(data, ds, de):
            if t2 != b"udta":
                moov_children.append(data[b2s:d2e])
                continue
            saw_udta = True
            udta_children = []
            saw_meta = False
            for t3, b3s, _, d3e in _iter_boxes(data, d2s, d2e):
                if t3 != b"meta":
                    udta_children.append(data[b3s:d3e])
                    continue
                saw_meta = True
                udta_children.append(_rebuild_meta_box(data[b3s:d3e], raw_m1, raw_m2))
            if not saw_meta:
                udta_children.append(_rebuild_meta_box(None, raw_m1, raw_m2))
            moov_children.append(_make_box(b"udta", b"".join(udta_children)))
        if not saw_udta:
            moov_children.append(_make_box(b"udta", _rebuild_meta_box(None, raw_m1, raw_m2)))

        new_moov = _make_box(b"moov", b"".join(moov_children))
        delta = len(new_moov) - (de - bs)
        if delta != 0:
            new_moov = _shift_chunk_offsets_in_moov(new_moov, de, delta)
        new_tops.append(new_moov)
    return b"".join(new_tops)


# ---------- Unified public track metadata API ----------

def read_track_metadata(path: Path) -> TrackMetadata:
    ext = path.suffix.lower()
    data = path.read_bytes()
    beatgrid: BeatGrid | None = None
    has_overview = False
    key_raw = ""
    bpm_tag: float | None = None
    raw_m1: bytes | None = None
    raw_m2: bytes | None = None
    m2_payload: bytes | None = None

    if ext == ".mp3":
        if data[:3] == b"ID3":
            _, _, frames, _, _ = _read_id3(data)
            for fid, _, body in frames:
                if fid == b"TKEY":
                    key_raw = _decode_id3_text(body)
                elif fid == b"TBPM":
                    try:
                        bpm_tag = float(_decode_id3_text(body).replace(",", "."))
                    except ValueError:
                        pass
                elif fid == b"GEOB":
                    desc, pl = _split_geob(body)
                    if desc == "Serato BeatGrid":
                        beatgrid = parse_beatgrid(pl)
                    elif desc == "Serato Overview":
                        has_overview = True
                    elif desc == "Serato Markers_":
                        raw_m1 = pl
                    elif desc == "Serato Markers2":
                        raw_m2 = pl
                        m2_payload = pl
    elif ext == ".m4a":
        for typ, _, ds, de in _iter_boxes(data):
            if typ != b"moov":
                continue
            for t2, _, d2s, d2e in _iter_boxes(data, ds, de):
                if t2 != b"udta":
                    continue
                for t3, _, d3s, d3e in _iter_boxes(data, d2s, d2e):
                    if t3 != b"meta":
                        continue
                    for t4, _, d4s, d4e in _iter_boxes(data, d3s + 4, d3e):
                        if t4 != b"ilst":
                            continue
                        for t5, _, d5s, d5e in _iter_boxes(data, d4s, d4e):
                            if t5 == b"tmpo":
                                for st, _, sds, sde in _iter_boxes(data, d5s, d5e):
                                    if st == b"data" and sde - sds >= 10:
                                        bpm_tag = float(struct.unpack(">H", data[sds + 8:sds + 10])[0])
                            elif t5 == b"----":
                                mean, name, val = _parse_freeform(data[d5s:d5e])
                                if mean == b"com.apple.iTunes" and name.lower() == b"initialkey":
                                    key_raw = val.decode("utf-8", errors="replace").strip("\x00 ")
                                elif mean == b"com.serato.dj":
                                    if name == b"beatgrid":
                                        raw_bg = decode_serato_b64(val)
                                        beatgrid = parse_beatgrid(raw_bg.split(b"Serato BeatGrid\x00", 1)[1])
                                    elif name == b"overview":
                                        has_overview = True
                                    elif name == b"markers":
                                        raw_m1 = val
                                    elif name == b"markersv2":
                                        raw_m2 = val
                                        dec_outer = decode_serato_b64(val)
                                        m2_payload = dec_outer.split(b"Serato Markers2\x00", 1)[1]
    else:
        raise ValueError(f"Unsupported audio format: {ext} (supported: .mp3, .m4a)")

    track_color: RGB = (0xFF, 0xFF, 0xFF)
    bpm_lock = False
    cues: list[CuePoint] = []
    loops: list[SavedLoop] = []
    extras: list[tuple[str, bytes]] = []
    if m2_payload is not None:
        track_color, bpm_lock, cues, loops, extras = decode_markers2(m2_payload)

    return TrackMetadata(
        ext=ext,
        beatgrid=beatgrid,
        has_overview=has_overview,
        key_raw=key_raw,
        bpm_tag=bpm_tag,
        track_color=track_color,
        bpm_lock=bpm_lock,
        existing_cues=cues,
        existing_loops=loops,
        extra_m2_entries=extras,
        raw_markers1=raw_m1,
        raw_markers2=raw_m2,
    )


def write_track_markers(
    path: Path,
    cues: list[CuePoint],
    loops: list[SavedLoop],
    meta: TrackMetadata,
) -> None:
    """Write cues and saved loops atomically while preserving track color, BPMLOCK, and flips."""
    data = path.read_bytes()
    m2 = encode_markers2(cues, loops, meta.track_color, meta.bpm_lock, meta.extra_m2_entries)
    if meta.ext == ".mp3":
        m1 = encode_markers1_mp3(cues, loops, meta.track_color)
        updated = _rewrite_mp3(data, m1, m2)
    elif meta.ext == ".m4a":
        m1_b64 = wrap_b64_72(encode_markers1_mp4_raw(cues, loops, meta.track_color), trailing_nl=True)
        m2_b64 = wrap_b64_72(MP4_PREFIX_M2 + m2, trailing_nl=True)
        updated = _rewrite_mp4(data, m1_b64, m2_b64)
    else:
        raise ValueError(f"Unsupported audio format: {meta.ext}")
    atomic_write_bytes(path, updated)


def restore_raw_markers(path: Path, raw_m1: bytes | None, raw_m2: bytes | None) -> None:
    """Restore verbatim raw marker blobs captured in a backup file."""
    data = path.read_bytes()
    ext = path.suffix.lower()
    if ext == ".mp3":
        updated = _rewrite_mp3(data, raw_m1, raw_m2)
    elif ext == ".m4a":
        updated = _rewrite_mp4(data, raw_m1, raw_m2)
    else:
        raise ValueError(f"Unsupported audio format: {ext}")
    atomic_write_bytes(path, updated)
