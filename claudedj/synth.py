"""Generated test songs, so the toolkit can be tested without copyrighted audio.

    python -m claudedj.synth out.mp3 --bpm 124 --key "A minor" --bars 32
"""

from __future__ import annotations

import argparse

import numpy as np

from . import audio, theory

SR = audio.DEFAULT_SR


def _env(n: int, decay: float) -> np.ndarray:
    return np.exp(-np.arange(n) / (decay * SR))


def _note_hz(pc: int, octave: int) -> float:
    return 440.0 * 2 ** ((pc - 9) / 12 + (octave - 4))


def make_song(bpm: float = 124.0, key: str = "A minor", bars: int = 32, seed: int = 0,
              lead_in_beats: int = 0) -> np.ndarray:
    """A four-on-the-floor loop in `key` with intro / build / drop / outro sections of bars//4 each.

    Chords change on every downbeat (i - i - VI - VII in minor, I - I - IV - V in major)
    and the bass hits harder on beat 1, so the bar grid is recoverable. `lead_in_beats`
    adds pickup beats before bar 0 to test downbeat detection.
    """
    rng = np.random.default_rng(seed)
    pc, mode = theory.parse_key(key)
    beat = 60.0 / bpm
    total_beats = bars * 4 + lead_in_beats
    n = int(total_beats * beat * SR) + SR
    out = np.zeros((2, n), dtype=np.float32)
    prog = [0, 0, 8, 10] if mode == "minor" else [0, 0, 5, 7]
    q = bars // 4

    for b in range(total_beats):
        bar = (b - lead_in_beats) // 4
        pos = (b - lead_in_beats) % 4
        start = int(b * beat * SR)
        section = 0 if bar < 0 else min(bar // max(q, 1), 3)  # 0 intro, 1 build, 2 drop, 3 outro
        step = prog[bar % 4] if bar >= 0 else 0
        root = (pc + step) % 12
        chord_third = 3 if (mode == "minor" and step == 0) else 4  # i is minor, every other chord major

        # kick
        kn = int(0.25 * SR)
        t = np.arange(kn) / SR
        kick = np.sin(2 * np.pi * (50 + 120 * np.exp(-t * 30)) * t) * _env(kn, 0.08)
        kick *= 1.0 if pos == 0 else 0.7
        if section != 0 or pos == 0:
            out[:, start:start + kn] += 0.8 * kick

        # hi-hat on the off-beat
        if section in (1, 2):
            hn = int(0.05 * SR)
            hs = start + int(beat * SR / 2)
            out[:, hs:hs + hn] += 0.15 * rng.standard_normal((2, hn)) * _env(hn, 0.01)

        # bass: long note on beat 1, short pulses after
        if section >= 1 and bar >= 0:
            bn = int(beat * SR * (0.9 if pos == 0 else 0.4))
            t = np.arange(bn) / SR
            bass = np.sin(2 * np.pi * _note_hz(root, 2) * t) * _env(bn, 0.4 if pos == 0 else 0.1)
            out[:, start:start + bn] += (0.6 if pos == 0 else 0.35) * (1.4 if section == 2 else 1.0) * bass

        # pad chord, retriggered every bar
        if pos == 0 and bar >= 0:
            cn = int(4 * beat * SR)
            t = np.arange(cn) / SR
            fade = np.minimum(1, np.minimum(t / 0.05, (4 * beat - t) / 0.05))
            pad = sum(np.sin(2 * np.pi * _note_hz((root + iv) % 12, 4) * t) for iv in (0, chord_third, 7))
            level = 0.12 if section == 2 else 0.08
            out[0, start:start + cn] += level * pad * fade
            out[1, start:start + cn] += level * pad * fade * 0.9

    out = out[:, : int(total_beats * beat * SR)]
    return (out / (np.max(np.abs(out)) + 1e-9) * 0.7).astype(np.float32)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--bpm", type=float, default=124.0)
    ap.add_argument("--key", default="A minor")
    ap.add_argument("--bars", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    audio.save(args.out, make_song(args.bpm, args.key, args.bars, args.seed))


if __name__ == "__main__":
    main()
