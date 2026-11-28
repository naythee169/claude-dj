"""Short before/after clips so a listener can hear exactly what changed.

The clip is cut from the same musical moment in both versions (by segment id or output bar),
so the comparison stays fair even when the edit moved things around.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import audio

GAP_S = 0.6


def _window(report: dict, at: str | float, bars: float, tempo: float) -> tuple[float, float]:
    bar_s = 240.0 / tempo
    if isinstance(at, str) and not _is_number(at):
        seg = next((t for t in report["timeline"] if t["id"] == at), None)
        if seg is None:
            raise ValueError(f"no segment {at!r} in this version")
        # start one bar before the segment so the transition into it is heard
        start = max(0.0, seg["out_start_s"] - bar_s) if seg.get("transition_in") else seg["out_start_s"]
    else:
        start = float(at) * bar_s
    return start, start + bars * bar_s


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def cut(mix_path: str | Path, report: dict, at: str | float, bars: float = 8) -> np.ndarray:
    y = audio.load(mix_path)
    start, end = _window(report, at, bars, report["tempo"])
    piece = y[:, int(start * audio.DEFAULT_SR):int(end * audio.DEFAULT_SR)].copy()
    n = min(int(0.03 * audio.DEFAULT_SR), piece.shape[1] // 2)
    if n:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        piece[:, :n] *= ramp
        piece[:, -n:] *= ramp[::-1]
    return piece


def before_after(before_mix: Path, before_report: Path, after_mix: Path, after_report: Path,
                 at: str | float, out_dir: Path, name: str, bars: float = 8) -> dict[str, Path]:
    """Write <name>_before.mp3, <name>_after.mp3 and <name>_ab.mp3 (before, short gap, after)."""
    rb = json.loads(Path(before_report).read_text())
    ra = json.loads(Path(after_report).read_text())
    b = cut(before_mix, rb, at, bars)
    a = cut(after_mix, ra, at, bars)
    gap = np.zeros((2, int(GAP_S * audio.DEFAULT_SR)), np.float32)
    out_dir = Path(out_dir)
    paths = {
        "before": audio.save(out_dir / f"{name}_before.mp3", b),
        "after": audio.save(out_dir / f"{name}_after.mp3", a),
        "ab": audio.save(out_dir / f"{name}_ab.mp3", np.concatenate([b, gap, a], axis=1)),
    }
    return paths
