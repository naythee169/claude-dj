"""Musical keys and the Camelot wheel."""

from __future__ import annotations

PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_ALIASES = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#", "Cb": "B", "Fb": "E", "E#": "F", "B#": "C"}

# Camelot number for each major key (B) by pitch class; the relative minor shares the number (A).
_MAJOR_CAMELOT = {0: 8, 7: 9, 2: 10, 9: 11, 4: 12, 11: 1, 6: 2, 1: 3, 8: 4, 3: 5, 10: 6, 5: 7}


def pitch_class(name: str) -> int:
    name = name.strip()
    name = _ALIASES.get(name, name)
    return PITCHES.index(name)


def parse_key(key: str) -> tuple[int, str]:
    """Parse 'A minor', 'Am', 'F# major', or a Camelot code like '8A' into (pitch_class, mode)."""
    k = key.strip()
    if k[:-1].isdigit() and k[-1].upper() in "AB":
        return from_camelot(k)
    parts = k.replace("min", " minor").replace("maj", " major").split()
    if len(parts) == 1:
        root = parts[0]
        if root.endswith("m") and len(root) > 1:
            return pitch_class(root[:-1]), "minor"
        return pitch_class(root), "major"
    mode = "minor" if parts[1].lower().startswith("minor") else "major"
    return pitch_class(parts[0]), mode


def key_name(pc: int, mode: str) -> str:
    return f"{PITCHES[pc % 12]} {mode}"


def to_camelot(pc: int, mode: str) -> str:
    if mode == "major":
        return f"{_MAJOR_CAMELOT[pc % 12]}B"
    return f"{_MAJOR_CAMELOT[(pc + 3) % 12]}A"  # relative major is 3 semitones up


def from_camelot(code: str) -> tuple[int, str]:
    num, letter = int(code[:-1]), code[-1].upper()
    major_pc = next(pc for pc, n in _MAJOR_CAMELOT.items() if n == num)
    if letter == "B":
        return major_pc, "major"
    return (major_pc - 3) % 12, "minor"


def semitones_between(src: str, dst: str) -> int:
    """Smallest pitch shift (-6..+5) that moves src's tonic onto dst's tonic.

    If the modes differ, the shift targets the relative key instead, so 8A -> 8B is 0
    (same notes) rather than a jump.
    """
    spc, smode = parse_key(src)
    dpc, dmode = parse_key(dst)
    if smode != dmode:
        # e.g. target C major from an A minor source: aim for A minor (relative of C major)
        dpc = (dpc - 3) % 12 if dmode == "major" else (dpc + 3) % 12
    diff = (dpc - spc) % 12
    return diff - 12 if diff > 5 else diff


def compatible(a: str, b: str) -> bool:
    """True if two keys mix harmonically: same code, +/-1 on the wheel, or relative major/minor."""
    na, la = int(to_camelot(*parse_key(a))[:-1]), to_camelot(*parse_key(a))[-1]
    nb, lb = int(to_camelot(*parse_key(b))[:-1]), to_camelot(*parse_key(b))[-1]
    if na == nb:
        return True
    return la == lb and (abs(na - nb) in (1, 11))
