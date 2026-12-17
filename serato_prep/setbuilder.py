"""Harmonic (Camelot wheel) + BPM bridge + energy-arc DJ set ordering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

Camelot = tuple[int, str]  # (1..12, 'A' minor | 'B' major)

_KEY_TO_CAMELOT: dict[str, Camelot] = {
    # Minor (A)
    "abm": (1, "A"), "g#m": (1, "A"),
    "ebm": (2, "A"), "d#m": (2, "A"),
    "bbm": (3, "A"), "a#m": (3, "A"),
    "fm": (4, "A"),
    "cm": (5, "A"),
    "gm": (6, "A"),
    "dm": (7, "A"),
    "am": (8, "A"),
    "em": (9, "A"),
    "bm": (10, "A"),
    "f#m": (11, "A"), "gbm": (11, "A"),
    "c#m": (12, "A"), "dbm": (12, "A"),
    # Major (B)
    "b": (1, "B"), "cb": (1, "B"),
    "f#": (2, "B"), "gb": (2, "B"),
    "db": (3, "B"), "c#": (3, "B"),
    "ab": (4, "B"), "g#": (4, "B"),
    "eb": (5, "B"), "d#": (5, "B"),
    "bb": (6, "B"), "a#": (6, "B"),
    "f": (7, "B"),
    "c": (8, "B"),
    "g": (9, "B"),
    "d": (10, "B"),
    "a": (11, "B"),
    "e": (12, "B"),
}

_CAMELOT_RE = re.compile(r"^(1[0-2]|[1-9])([ab])$")
_OPENKEY_RE = re.compile(r"^(1[0-2]|[1-9])([md])$")


def to_camelot(raw: str) -> Camelot | None:
    """Convert standard musical key (`Ebm`, `C#m`, `A`), Camelot (`8A`), or Open Key (`1m`) to Camelot."""
    cleaned = raw.strip().lower().replace("♯", "#").replace("♭", "b").replace(" ", "")
    cleaned = cleaned.replace("minor", "m").replace("min", "m").replace("major", "").replace("maj", "")
    if not cleaned:
        return None
    m_cam = _CAMELOT_RE.match(cleaned)
    if m_cam:
        return int(m_cam.group(1)), m_cam.group(2).upper()
    m_ok = _OPENKEY_RE.match(cleaned)
    if m_ok:
        num = ((int(m_ok.group(1)) + 6) % 12) + 1
        return num, ("A" if m_ok.group(2) == "m" else "B")
    return _KEY_TO_CAMELOT.get(cleaned)


def fmt_camelot(cam: Camelot | None) -> str:
    return f"{cam[0]}{cam[1]}" if cam else "—"


def harmonic_cost(a: Camelot | None, b: Camelot | None) -> tuple[float, str]:
    """Lower cost means cleaner harmonic transition."""
    if a is None or b is None:
        return 1.6, "?"
    n1, l1 = a
    n2, l2 = b
    dist = min((n2 - n1) % 12, (n1 - n2) % 12)
    if dist == 0 and l1 == l2:
        return 0.0, "exact"
    if dist == 1 and l1 == l2:
        return 0.25, "+1/-1"
    if dist == 0 and l1 != l2:
        return 0.35, "rel A/B"
    if (n2 - n1) % 12 == 2 and l1 == l2:
        return 0.9, "+2 boost"
    if (n2 - n1) % 12 == 7 and l1 == l2:
        return 1.1, "energy +1st"
    if dist == 2:
        return 1.9, "2-step"
    return 2.6 + 0.25 * dist, "clash"


def bpm_cost(bpm_a: float, bpm_b: float) -> tuple[float, str]:
    """Evaluate pitch shift distance allowing half-time / double-time bridges."""
    candidates = [
        (abs(bpm_b - bpm_a) / max(bpm_a, 1.0), ""),
        (abs(bpm_b * 2.0 - bpm_a) / max(bpm_a, 1.0) + 0.015, "×2"),
        (abs(bpm_b * 0.5 - bpm_a) / max(bpm_a, 1.0) + 0.015, "÷2"),
    ]
    ratio, tag = min(candidates, key=lambda x: x[0])
    pct = ratio * 100.0
    if pct <= 3.5:
        return pct * 0.12, tag
    if pct <= 7.0:
        return 0.42 + (pct - 3.5) * 0.35, tag
    if pct <= 12.0:
        return 1.65 + (pct - 7.0) * 0.70, tag
    return 5.15 + (pct - 12.0) * 0.95, f"{tag}jump"


@dataclass(frozen=True)
class SetTrack:
    path: Path
    bpm: float
    key_raw: str
    camelot: Camelot | None
    energy: int
    lufs: float


def target_energy_curve(pos_ratio: float, curve: str) -> float:
    """Desired energy (1..10) at normalized set progress `pos_ratio` in [0, 1]."""
    if curve == "wave":
        # Warmup (4.5) -> Peak 1 (8.2) -> Breather (5.8) -> Climax (9.4) -> Cooldown (6.0)
        knots = [(0.0, 4.5), (0.35, 8.2), (0.55, 5.8), (0.85, 9.4), (1.0, 6.0)]
    elif curve == "ramp":
        knots = [(0.0, 4.0), (0.5, 7.2), (0.9, 9.5), (1.0, 8.5)]
    elif curve == "peak":
        knots = [(0.0, 7.5), (0.5, 9.2), (1.0, 8.2)]
    else:
        raise ValueError(f"Unknown curve {curve!r} (choose wave, ramp, peak)")
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if x0 <= pos_ratio <= x1:
            t = (pos_ratio - x0) / max(x1 - x0, 1e-6)
            return y0 + t * (y1 - y0)
    return knots[-1][1]


def order_set(tracks: list[SetTrack], curve: str = "wave") -> list[tuple[SetTrack, str]]:
    """Build a smooth DJ sequence via multi-start greedy search over energy, BPM, and Camelot."""
    n = len(tracks)
    if n <= 1:
        return [(t, "start") for t in tracks]

    t0 = target_energy_curve(0.0, curve)
    starts = sorted(range(n), key=lambda i: abs(tracks[i].energy - t0))[: min(12, n)]

    best_order: list[int] = []
    best_total = 1e18
    for s_idx in starts:
        remaining = set(range(n))
        remaining.remove(s_idx)
        seq = [s_idx]
        total = abs(tracks[s_idx].energy - t0) * 0.5
        for step in range(1, n):
            cur = tracks[seq[-1]]
            tgt_e = target_energy_curve(step / max(n - 1, 1), curve)
            best_nxt = -1
            best_c = 1e18
            for cand in remaining:
                ct = tracks[cand]
                hc, _ = harmonic_cost(cur.camelot, ct.camelot)
                bc, _ = bpm_cost(cur.bpm, ct.bpm)
                ec = abs(ct.energy - tgt_e) * 0.42 + max(0, abs(ct.energy - cur.energy) - 2) * 0.35
                c = hc * 1.15 + bc * 1.45 + ec
                if c < best_c:
                    best_c = c
                    best_nxt = cand
            seq.append(best_nxt)
            remaining.remove(best_nxt)
            total += best_c
        if total < best_total:
            best_total = total
            best_order = seq

    labeled: list[tuple[SetTrack, str]] = [(tracks[best_order[0]], "START")]
    for prev_i, cur_i in zip(best_order, best_order[1:]):
        a, b = tracks[prev_i], tracks[cur_i]
        _, h_note = harmonic_cost(a.camelot, b.camelot)
        _, b_note = bpm_cost(a.bpm, b.bpm)
        note = f"{h_note} {b_note}".strip()
        labeled.append((b, note))
    return labeled
