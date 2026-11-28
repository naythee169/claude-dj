"""Render a mix from a recipe file. Every render starts from the original songs.

    python -m claudedj.render recipe.json --out mix.mp3

A recipe is JSON (see docs/recipe.md for every field):

    {
      "sources": {"a": "songs/a.mp3", "b": "songs/b.mp3"},
      "tempo": 126,                      # output BPM (default: first segment's song)
      "segments": [
        {"id": "a-intro", "source": "a", "from_bar": 0, "to_bar": 16},
        {"id": "b-drop",  "source": "b", "from_bar": 32, "to_bar": 48, "key": "8A",
         "eq": {"low": 2}, "transition": {"type": "eq_swap", "bars": 8}}
      ],
      "master": {"lufs": -9, "ceiling_db": -1}
    }
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pedalboard as pb
import pyloudnorm
import scipy.ndimage
import scipy.signal

from . import analyze as analysis_mod
from . import audio, theory

SR = audio.DEFAULT_SR
TRANSITIONS = ("crossfade", "cut", "eq_swap", "filter_out")
SEGMENT_KEYS = {"id", "source", "from_bar", "to_bar", "key", "pitch", "gain_db", "eq", "filter",
                "fade_in_bars", "fade_out_bars", "transition", "reverb", "note"}
RECIPE_KEYS = {"name", "sources", "tempo", "key", "segments", "master", "note"}
BASS_SPLIT_HZ = 180.0


class RecipeError(ValueError):
    pass


@dataclass
class Render:
    audio: np.ndarray
    sr: int
    tempo: float
    timeline: list[dict]
    warnings: list[str] = field(default_factory=list)
    loudness: dict = field(default_factory=dict)

    def report(self) -> dict:
        return {"tempo": self.tempo, "duration_s": round(self.audio.shape[1] / self.sr, 3),
                "timeline": self.timeline, "warnings": self.warnings, "loudness": self.loudness}


# ---------------------------------------------------------------- recipe loading

def load_recipe(path: str | Path) -> dict:
    path = Path(path)
    recipe = json.loads(path.read_text())
    recipe.setdefault("_base_dir", str(path.parent.resolve()))
    validate(recipe)
    return recipe


def validate(recipe: dict) -> None:
    unknown = set(recipe) - RECIPE_KEYS - {"_base_dir"}
    if unknown:
        raise RecipeError(f"unknown recipe fields: {sorted(unknown)}")
    if not recipe.get("sources"):
        raise RecipeError("recipe needs a 'sources' map of name -> song file")
    segs = recipe.get("segments") or []
    if not segs:
        raise RecipeError("recipe needs at least one segment")
    seen = set()
    for i, seg in enumerate(segs):
        where = f"segment {i} ({seg.get('id', '?')})"
        for req in ("id", "source", "from_bar", "to_bar"):
            if req not in seg:
                raise RecipeError(f"{where}: missing '{req}'")
        if seg["id"] in seen:
            raise RecipeError(f"{where}: duplicate id")
        seen.add(seg["id"])
        bad = set(seg) - SEGMENT_KEYS
        if bad:
            raise RecipeError(f"{where}: unknown fields {sorted(bad)}")
        if seg["source"] not in recipe["sources"]:
            raise RecipeError(f"{where}: source '{seg['source']}' is not in sources")
        if seg["to_bar"] <= seg["from_bar"]:
            raise RecipeError(f"{where}: to_bar must be after from_bar")
        tr = seg.get("transition", {})
        if tr and tr.get("type", "crossfade") not in TRANSITIONS:
            raise RecipeError(f"{where}: transition type must be one of {TRANSITIONS}")
        if i > 0:
            prev_len = segs[i - 1]["to_bar"] - segs[i - 1]["from_bar"]
            this_len = seg["to_bar"] - seg["from_bar"]
            if _transition_bars(seg) > min(prev_len, this_len):
                raise RecipeError(f"{where}: transition is longer than one of the segments it joins")


def _transition_bars(seg: dict) -> float:
    tr = seg.get("transition") or {}
    if tr.get("type", "crossfade") == "cut":
        return 0.0
    return float(tr.get("bars", 0))


def segment_fingerprint(recipe: dict, seg_id: str) -> str:
    """Hash of everything that decides how one segment sounds, used to enforce locks."""
    seg = next(s for s in recipe["segments"] if s["id"] == seg_id)
    relevant = {"seg": {k: v for k, v in seg.items() if k != "note"},
                "source": recipe["sources"][seg["source"]],
                "tempo": recipe.get("tempo"), "key": recipe.get("key"), "master": recipe.get("master")}
    return hashlib.sha1(json.dumps(relevant, sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- analysis cache

def file_hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def cached_analysis(path: Path, cache_dir: Path | None) -> dict:
    if cache_dir is None:
        return analysis_mod.analyze(path)
    cache = cache_dir / f"{path.stem}.{file_hash(path)}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    result = analysis_mod.analyze(path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result, indent=2))
    return result


def bar_time(an: dict, bar: float) -> float:
    """Time in seconds of a (possibly fractional) bar number, extrapolating past the grid."""
    bars = np.asarray(an["bars"])
    bar_len = 60.0 / an["bpm"] * an["beats_per_bar"]
    if len(bars) == 0:
        return bar * bar_len
    if bar <= 0:
        return float(bars[0] + bar * bar_len)
    if bar >= len(bars) - 1:
        return float(bars[-1] + (bar - (len(bars) - 1)) * bar_len)
    return float(np.interp(bar, np.arange(len(bars)), bars))


# ---------------------------------------------------------------- DSP helpers

def equal_power(n: int, fade_in: bool) -> np.ndarray:
    x = np.linspace(0, 1, n, dtype=np.float32) if n else np.zeros(0, np.float32)
    return np.sin(x * np.pi / 2) if fade_in else np.cos(x * np.pi / 2)


def apply_eq(y: np.ndarray, eq: dict | None, filt: dict | None, reverb: float = 0.0) -> np.ndarray:
    chain = []
    eq = eq or {}
    if eq.get("low"):
        chain.append(pb.LowShelfFilter(cutoff_frequency_hz=eq.get("low_hz", 120), gain_db=eq["low"]))
    if eq.get("mid"):
        chain.append(pb.PeakFilter(cutoff_frequency_hz=eq.get("mid_hz", 1000), gain_db=eq["mid"], q=0.7))
    if eq.get("high"):
        chain.append(pb.HighShelfFilter(cutoff_frequency_hz=eq.get("high_hz", 6000), gain_db=eq["high"]))
    filt = filt or {}
    if filt.get("highpass"):
        chain.append(pb.HighpassFilter(cutoff_frequency_hz=filt["highpass"]))
    if filt.get("lowpass"):
        chain.append(pb.LowpassFilter(cutoff_frequency_hz=filt["lowpass"]))
    if reverb:
        chain.append(pb.Reverb(room_size=0.6, wet_level=float(reverb) * 0.5, dry_level=1.0 - float(reverb) * 0.3))
    if not chain:
        return y
    return pb.Pedalboard(chain)(y, SR)


def split_bands(y: np.ndarray, hz: float = BASS_SPLIT_HZ) -> tuple[np.ndarray, np.ndarray]:
    """Low / high split for bass swaps. Two cascaded 12 dB filters on each side, then the
    high band is taken as the remainder so low + high rebuilds the input exactly."""
    low = pb.Pedalboard([pb.LowpassFilter(hz), pb.LowpassFilter(hz)])(y, SR)
    return low, y - low


def true_peak(y: np.ndarray, oversample: int = 4) -> float:
    """Peak including the overs between samples (what an MP3 decoder or DAC will produce)."""
    if not y.size:
        return 0.0
    up = scipy.signal.resample_poly(y, oversample, 1, axis=-1) if y.shape[-1] > 16 else y
    return float(max(np.max(np.abs(up)), np.max(np.abs(y))))


def brickwall(y: np.ndarray, ceiling_db: float, window_ms: float = 15.0) -> np.ndarray:
    """Look-ahead peak limiter that never lets a sample past the ceiling.

    The gain each sample needs is held at its minimum over a window, then smoothed with a moving
    average of the same width, so the gain is already down when a peak arrives and never jumps.
    (pedalboard's Limiter adds make-up gain and overshoots its threshold by 2-3 dB on sharp
    drums, so it can't be used as a ceiling.)"""
    ceiling = audio.db_to_gain(ceiling_db)
    env = np.max(np.abs(y), axis=0)
    need = np.minimum(1.0, ceiling / np.maximum(env, 1e-9))
    w = max(1, int(SR * window_ms / 1000))
    held = scipy.ndimage.minimum_filter1d(need, size=2 * w + 1, mode="nearest")
    gain = np.convolve(held, np.ones(w) / w, mode="same")
    return (y * np.minimum(gain, need)[None, :]).astype(np.float32)


def master_chain(y: np.ndarray, master: dict | None) -> tuple[np.ndarray, dict, list[str]]:
    master = master or {}
    warnings = []
    y = apply_eq(y, master.get("eq"), master.get("filter"))
    if master.get("glue", True):
        y = pb.Pedalboard([pb.Compressor(threshold_db=-14, ratio=2.0, attack_ms=10, release_ms=150)])(y, SR)
    meter = pyloudnorm.Meter(SR)
    target = master.get("lufs", -10.0)
    ceiling = master.get("ceiling_db", -1.0)
    ceiling_gain = audio.db_to_gain(ceiling)
    before = float(meter.integrated_loudness(y.T)) if y.shape[1] > SR else float("-inf")
    # Push into the limiter, re-measure, and correct the drive: limiting takes some loudness away.
    drive = target - before if (np.isfinite(before) and target is not None) else 0.0
    src = y.astype(np.float32)
    for _ in range(5):
        out = brickwall(src * audio.db_to_gain(drive), ceiling - 0.3)
        peak = true_peak(out)
        if peak > ceiling_gain:  # overs between samples
            out = out * (ceiling_gain / peak)
        if target is None or not np.isfinite(before) or out.shape[1] <= SR:
            break
        got = float(meter.integrated_loudness(out.T))
        if not np.isfinite(got) or abs(got - target) < 0.1:
            break
        drive += target - got
    y = out
    after = float(meter.integrated_loudness(y.T)) if y.shape[1] > SR else float("-inf")
    if target is not None and np.isfinite(after) and after < target - 1.5:
        warnings.append(f"master: could only reach {after:.1f} LUFS of the {target} asked for "
                        f"without passing the {ceiling} dB ceiling")
    return y.astype(np.float32), {
        "lufs_before_master": round(before, 2), "lufs": round(after, 2),
        "peak_dbfs": round(float(20 * np.log10(true_peak(y) + 1e-9)), 2)}, warnings


# ---------------------------------------------------------------- rendering

def _resolve(recipe: dict, p: str) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = Path(recipe.get("_base_dir", ".")) / path
    return path


def _segment_audio(recipe: dict, seg: dict, an: dict, src: np.ndarray, tempo: float,
                   tail_bars: float, warnings: list[str]) -> tuple[np.ndarray, int]:
    """Cut, stretch, shift and colour one segment. Returns (audio, length in output samples
    without the tail). `tail_bars` extra bars are rendered past to_bar so a transition into
    the next segment has real audio to fade under, instead of the outgoing song stopping."""
    sid = seg["id"]
    start_s = bar_time(an, seg["from_bar"])
    end_s = bar_time(an, seg["to_bar"] + tail_bars)
    if seg["to_bar"] > len(an["bars"]):
        warnings.append(f"{sid}: to_bar {seg['to_bar']} is past the end of the song ({len(an['bars'])} bars)")
    a, b = int(round(start_s * SR)), int(round(end_s * SR))
    piece = src[:, max(a, 0):max(b, 0)]
    if a < 0:
        piece = np.concatenate([np.zeros((2, -a), np.float32), piece], axis=1)
    want_in = b - a
    if piece.shape[1] < want_in:
        piece = np.pad(piece, ((0, 0), (0, want_in - piece.shape[1])))

    # pitch
    semis = 0.0
    if "pitch" in seg:
        semis = float(seg["pitch"])
    else:
        target_key = seg.get("key", recipe.get("key"))
        if target_key and target_key != "original":
            semis = float(theory.semitones_between(an["key"]["camelot"], target_key))
    if abs(semis) > 2:
        warnings.append(f"{sid}: shifting {semis:+.0f} semitones will be noticeable on vocals")

    ratio = tempo / an["bpm"]
    if abs(ratio - 1) > 0.08:
        warnings.append(f"{sid}: tempo change of {100 * (ratio - 1):+.1f}% may sound unnatural")
    if abs(ratio - 1) > 1e-4 or semis:
        piece = pb.time_stretch(piece, SR, stretch_factor=ratio, pitch_shift_in_semitones=semis)

    bar_out = 60.0 / tempo * an["beats_per_bar"] * SR
    total_bars = seg["to_bar"] - seg["from_bar"] + tail_bars
    n_total = int(round(total_bars * bar_out))
    piece = piece[:, :n_total]
    if piece.shape[1] < n_total:
        piece = np.pad(piece, ((0, 0), (0, n_total - piece.shape[1])))

    piece = apply_eq(piece, seg.get("eq"), seg.get("filter"), seg.get("reverb", 0.0))
    if seg.get("gain_db"):
        piece = piece * audio.db_to_gain(seg["gain_db"])
    n_body = int(round((seg["to_bar"] - seg["from_bar"]) * bar_out))
    if seg.get("fade_in_bars"):
        n = min(int(seg["fade_in_bars"] * bar_out), n_body)
        piece[:, :n] *= equal_power(n, True)
    if seg.get("fade_out_bars"):
        n = min(int(seg["fade_out_bars"] * bar_out), n_body)
        piece[:, n_body - n:n_body] *= equal_power(n, False)
        piece[:, n_body:] = 0
    return piece.astype(np.float32), n_body, semis


def render(recipe: dict, cache_dir: str | Path | None = None, master: bool = True) -> Render:
    validate(recipe)
    cache_dir = Path(cache_dir) if cache_dir else None
    warnings: list[str] = []

    sources, analyses = {}, {}
    for seg in recipe["segments"]:
        name = seg["source"]
        if name not in sources:
            path = _resolve(recipe, recipe["sources"][name])
            if not path.exists():
                raise RecipeError(f"source '{name}' not found at {path}")
            sources[name] = audio.load(path, SR)
            analyses[name] = cached_analysis(path, cache_dir)

    first = recipe["segments"][0]
    tempo = float(recipe.get("tempo") or analyses[first["source"]]["bpm"])

    segs = recipe["segments"]
    rendered = []
    for i, seg in enumerate(segs):
        nxt = segs[i + 1] if i + 1 < len(segs) else None
        an = analyses[seg["source"]]
        # The outgoing song keeps playing under the incoming one for the transition length.
        tail = _transition_bars(nxt) if nxt else 0.0
        piece, n_body, semis = _segment_audio(recipe, seg, an, sources[seg["source"]], tempo, tail, warnings)
        rendered.append((seg, piece, n_body, semis))

    bar_out = 60.0 / tempo * 4 * SR
    # Layout: segment i+1 starts where segment i's body ends; its transition overlaps
    # the outgoing segment's tail.
    starts, pos = [], 0
    for seg, piece, n_body, _ in rendered:
        starts.append(pos)
        pos += n_body
    total = max(s + p.shape[1] for s, (_, p, _, _) in zip(starts, rendered))
    out = np.zeros((2, total), np.float32)

    timeline = []
    for i, ((seg, piece, n_body, semis), start) in enumerate(zip(rendered, starts)):
        prev = rendered[i - 1] if i else None
        tr = seg.get("transition") or {}
        ttype = tr.get("type", "crossfade") if i else None
        n_tr = int(round(_transition_bars(seg) * bar_out)) if i else 0
        piece = piece.copy()

        if i and n_tr:
            # Shape the incoming head here and the outgoing tail in `out` (it's already mixed in).
            prev_seg = prev[0]
            out_slice = out[:, start:start + n_tr]
            head = piece[:, :n_tr]
            if ttype == "crossfade":
                out[:, start:start + n_tr] = out_slice * equal_power(n_tr, False)
                piece[:, :n_tr] = head * equal_power(n_tr, True)
            elif ttype == "eq_swap":
                # Mids and highs crossfade over the whole overlap; the bass swaps over one
                # beat at the midpoint so the two low ends never stack.
                o_low, o_high = split_bands(out_slice)
                i_low, i_high = split_bands(head)
                half = n_tr // 2
                beat = max(1, min(int(bar_out / 4), n_tr - half))
                rest = n_tr - half - beat
                swap_o = np.r_[np.ones(half), equal_power(beat, False), np.zeros(rest)].astype(np.float32)
                swap_i = np.r_[np.zeros(half), equal_power(beat, True), np.ones(rest)].astype(np.float32)
                out[:, start:start + n_tr] = o_high * equal_power(n_tr, False) + o_low * swap_o
                piece[:, :n_tr] = i_high * equal_power(n_tr, True) + i_low * swap_i
            elif ttype == "filter_out":
                # Outgoing song is high-passed away, sweeping 40 Hz -> 8 kHz, while the incoming
                # fades in. One filter instance keeps its state between blocks, so no clicks.
                hp = pb.HighpassFilter(40.0)
                block = 1024
                swept = np.empty_like(out_slice)
                for a in range(0, n_tr, block):
                    b = min(a + block, n_tr)
                    hp.cutoff_frequency_hz = float(40 * (8000 / 40) ** (b / n_tr))
                    swept[:, a:b] = hp.process(np.ascontiguousarray(out_slice[:, a:b]), SR, reset=False)
                out[:, start:start + n_tr] = swept * equal_power(n_tr, False)
                piece[:, :n_tr] = head * equal_power(n_tr, True)
            if prev is not None:
                ka = analyses[prev_seg["source"]]["key"]["camelot"]
                kb = analyses[seg["source"]]["key"]["camelot"]
                sa = theory.to_camelot(*_shift(theory.parse_key(ka), prev[3]))
                sb = theory.to_camelot(*_shift(theory.parse_key(kb), semis))
                if not theory.compatible(sa, sb) and ttype != "cut":
                    warnings.append(f"{prev_seg['id']} -> {seg['id']}: keys {sa} and {sb} clash during the "
                                    f"{_transition_bars(seg):g}-bar overlap; consider a key shift or a cut")
        elif i and not _continues(prev[0], seg):
            # Hard cut (the outgoing segment rendered no tail): 5 ms micro-fades so it doesn't click.
            n = min(int(0.005 * SR), start, piece.shape[1])
            out[:, start - n:start] *= equal_power(n, False)
            piece[:, :n] *= equal_power(n, True)

        out[:, start:start + piece.shape[1]] += piece
        timeline.append({
            "id": seg["id"], "source": seg["source"],
            "out_start_bar": round(start / bar_out, 3), "out_bars": seg["to_bar"] - seg["from_bar"],
            "out_start_s": round(start / SR, 3), "out_end_s": round((start + n_body) / SR, 3),
            "transition_in": ({"type": ttype, "bars": _transition_bars(seg)}
                              if i and not (not n_tr and _continues(prev[0], seg)) else None),
            "pitch_semitones": float(semis), "stretch": round(tempo / analyses[seg["source"]]["bpm"], 4),
        })

    out = out[:, :starts[-1] + rendered[-1][2]]  # end exactly at the last segment's to_bar
    if np.max(np.abs(out)) > 1.0 and not master:
        warnings.append("mix clips before mastering; lower some segment gains")
    loud = {}
    if master:
        out, loud, mw = master_chain(out, recipe.get("master"))
        warnings += mw
    return Render(out, SR, tempo, timeline, warnings, loud)


def _continues(prev: dict, seg: dict) -> bool:
    """True when seg simply carries on where prev stopped in the same song, so no fade is needed."""
    return (prev["source"] == seg["source"] and prev["to_bar"] == seg["from_bar"]
            and not prev.get("fade_out_bars") and not seg.get("fade_in_bars"))


def _shift(key: tuple[int, str], semis: float) -> tuple[int, str]:
    return ((key[0] + int(round(semis))) % 12, key[1])


def render_to_file(recipe_path: str | Path, out_path: str | Path, cache_dir: str | Path | None = None) -> Render:
    recipe = load_recipe(recipe_path)
    result = render(recipe, cache_dir=cache_dir)
    audio.save(out_path, result.audio, result.sr)
    Path(out_path).with_suffix(".report.json").write_text(json.dumps(result.report(), indent=2))
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recipe")
    ap.add_argument("--out", default="mix.mp3")
    ap.add_argument("--cache", default=".dj-cache", help="where song analyses are cached")
    args = ap.parse_args(argv)
    result = render_to_file(args.recipe, args.out, args.cache)
    print(f"wrote {args.out} ({result.audio.shape[1] / result.sr:.1f}s at {result.tempo} BPM, "
          f"{result.loudness.get('lufs')} LUFS)")
    for w in result.warnings:
        print("warning:", w)


if __name__ == "__main__":
    main()
