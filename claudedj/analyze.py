"""Song analysis: tempo, beat and bar grid, key (with Camelot code), loudness, sections, spectrogram.

    python -m claudedj.analyze song.mp3 --out analysis/          # writes song.json + song.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import pyloudnorm

from . import audio, theory

ANALYSIS_SR = 22050
HOP = 512

# Krumhansl-Kessler key profiles.
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _fold_bpm(bpm: float, lo: float = 70.0, hi: float = 180.0) -> float:
    while bpm < lo:
        bpm *= 2
    while bpm > hi:
        bpm /= 2
    return bpm


def fit_beat_grid(onset_env: np.ndarray, sr: int, duration: float, bpm_hint: float,
                  search: float = 0.04) -> tuple[float, np.ndarray]:
    """Find the constant-tempo grid that lines up best with the onsets, over the whole song.

    Dance tracks almost always hold one tempo, so a single fitted grid is steadier than
    the beat tracker's beat-by-beat guesses (which drift and drop out in breakdowns).
    Searches tempos within +/-`search` of the hint and every phase, scoring each grid by
    the onset strength it lands on.
    """
    frame_dur = HOP / sr
    env = np.convolve(onset_env, np.hanning(5) / np.hanning(5).sum(), mode="same")
    env = (env - env.mean()) / (env.std() + 1e-9)
    frames = np.arange(len(env))
    best = (-np.inf, bpm_hint, 0.0)
    for bpm in np.arange(bpm_hint * (1 - search), bpm_hint * (1 + search), 0.02):
        period = 60.0 / bpm / frame_dur  # in frames
        beats = np.arange(0, len(env) - 1, period)
        for phase in np.arange(0, period, 0.5):
            score = np.interp(beats + phase, frames, env).mean()
            if score > best[0]:
                best = (score, bpm, phase * frame_dur)
    _, bpm, origin = best
    bpm = round(float(bpm), 2)
    return bpm, np.arange(origin, duration - 1e-3, 60.0 / bpm)


def estimate_tempo_and_beats(y: np.ndarray, sr: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (bpm, beat_times, onset_envelope) on a constant-tempo grid."""
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=HOP, units="frames")
    tracked = librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP)
    hint = 60.0 / float(np.median(np.diff(tracked))) if len(tracked) > 8 else float(np.atleast_1d(tempo)[0])
    # Line the grid up on the kick, not the hats: off-beat hi-hats are often the sharpest
    # onsets in dance music and would pull the grid half a beat late.
    low_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP, n_mels=32, fmax=200)
    n = min(len(onset_env), len(low_env))
    def z(x):
        return (x[:n] - x[:n].mean()) / (x[:n].std() + 1e-9)
    bpm, grid = fit_beat_grid(z(onset_env) + 2 * z(low_env), sr, len(y) / sr, _fold_bpm(hint))
    return bpm, refine_grid_to_attacks(y, sr, grid), onset_env


def refine_grid_to_attacks(y: np.ndarray, sr: int, grid: np.ndarray, before: float = 0.08,
                           after: float = 0.04) -> np.ndarray:
    """Shift the whole grid so beats sit on the start of the kick, not on the onset-strength peak.

    Onset strength is computed on 23 ms frames and peaks after the attack, so the fitted grid
    lands 20-40 ms behind the real hits on real songs. Cutting on that grid chops the front off a
    drop's first kick and makes it sound late. For each beat, find the steepest rise of the low end
    (below 200 Hz) in a short window around it, and move the grid by the median offset.
    """
    if len(grid) < 8:
        return grid
    b, a = _butter_lowpass(200.0, sr)
    from scipy.signal import lfilter
    low = np.abs(lfilter(b, a, y))
    k = max(1, int(0.002 * sr))
    env = np.convolve(low, np.ones(k) / k, mode="same")
    rise = np.diff(env, prepend=env[0])
    offsets = []
    for t in grid:
        i0, i1 = int((t - before) * sr), int((t + after) * sr)
        if i0 < 0 or i1 >= len(y):
            continue
        seg = env[i0:i1]
        if seg.max() < 1e-4 or seg.max() < 3 * (np.median(seg) + 1e-9):
            continue  # no clear hit here (breakdown, silence)
        offsets.append((i0 + int(np.argmax(rise[i0:i1]))) / sr - t)
    if len(offsets) < 8:
        return grid
    shift = float(np.median(offsets))
    if abs(shift) > before:
        return grid
    grid = grid + shift
    return np.clip(grid, 0.0, None)  # a beat nudged a hair before 0 s stays at 0


def _butter_lowpass(cutoff: float, sr: int, order: int = 2):
    from scipy.signal import butter
    return butter(order, cutoff / (sr / 2), btype="low")


def find_downbeat_phase(y: np.ndarray, sr: int, beat_times: np.ndarray, beats_per_bar: int = 4) -> int:
    """Pick which beat (0-3) starts each bar.

    Downbeats in dance music usually carry the strongest low end (kick plus bass note change)
    and the most harmonic change, so score each phase on both.
    """
    if len(beat_times) < beats_per_bar * 2:
        return 0
    spec = np.abs(librosa.stft(y, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr)
    low = spec[freqs < 150].sum(axis=0)
    chroma = librosa.feature.chroma_stft(S=spec**2, sr=sr)
    frames = np.clip(librosa.time_to_frames(beat_times, sr=sr, hop_length=HOP), 0, spec.shape[1] - 1)
    low_at_beat = low[frames]
    chroma_change = np.r_[0, np.linalg.norm(np.diff(chroma[:, frames], axis=1), axis=0)]
    def z(x):
        return (x - x.mean()) / (x.std() + 1e-9)
    score = z(low_at_beat) + 0.5 * z(chroma_change)
    phase_scores = [score[p::beats_per_bar].mean() for p in range(beats_per_bar)]
    return int(np.argmax(phase_scores))


def estimate_key(y: np.ndarray, sr: int) -> dict:
    """Krumhansl-Kessler key finding, with a bass-note tiebreak between relative major and minor."""
    y = librosa.effects.harmonic(y, margin=3.0)  # drums smear the chroma, the bass band especially
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)
    profile = chroma.mean(axis=1)
    scores = {}
    for mode, template in (("major", _MAJOR_PROFILE), ("minor", _MINOR_PROFILE)):
        for pc in range(12):
            scores[(pc, mode)] = float(np.corrcoef(profile, np.roll(template, pc))[0, 1])
    ranked = sorted(scores, key=scores.get, reverse=True)
    pc, mode = ranked[0]
    # Relative keys share notes, so the profile alone often can't tell them apart.
    # Whichever tonic the bass sits on more decides it.
    rel = ((pc + 9) % 12, "minor") if mode == "major" else ((pc + 3) % 12, "major")
    if scores[ranked[0]] - scores[rel] < 0.15:
        bass = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP, fmin=librosa.note_to_hz("C1"), n_octaves=2).mean(axis=1)
        if bass[rel[0]] > bass[pc] * 1.1:
            pc, mode = rel
    best = scores[(pc, mode)]
    runner_up = max(v for k, v in scores.items() if k != (pc, mode))
    return {
        "name": theory.key_name(pc, mode),
        "camelot": theory.to_camelot(pc, mode),
        "confidence": round(best - runner_up, 3),
    }


def measure_loudness(y_stereo: np.ndarray, sr: int, bar_times: np.ndarray) -> dict:
    meter = pyloudnorm.Meter(sr)
    data = y_stereo.T
    integrated = float(meter.integrated_loudness(data)) if len(data) > sr * 0.5 else float("-inf")
    peak = float(np.max(np.abs(y_stereo))) if y_stereo.size else 0.0
    per_bar = []
    edges = list(bar_times) + [y_stereo.shape[1] / sr]
    for start, end in zip(edges[:-1], edges[1:]):
        seg = y_stereo[:, int(start * sr):int(end * sr)]
        rms = float(np.sqrt(np.mean(seg**2))) if seg.size else 0.0
        per_bar.append(round(20 * np.log10(rms + 1e-9), 2))
    return {
        "integrated_lufs": round(integrated, 2),
        "peak_dbfs": round(20 * np.log10(peak + 1e-9), 2),
        "rms_db_per_bar": per_bar,
    }


def find_sections(y: np.ndarray, sr: int, bar_times: np.ndarray, rms_db_per_bar: list[float]) -> list[dict]:
    """Split the song into sections on bar boundaries using bar-synced timbre and harmony."""
    n_bars = len(bar_times)
    if n_bars < 4:
        return [{"start_bar": 0, "end_bar": n_bars, "energy": "mid"}]
    # Timbre and level, not chords: chord changes repeat every few bars inside a section.
    S = np.abs(librosa.stft(y, hop_length=HOP))
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=S**2, sr=sr)), n_mfcc=13)
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    rms = librosa.amplitude_to_db(librosa.feature.rms(S=S) + 1e-9)
    feats = np.vstack([mfcc, contrast, rms, rms])
    bar_frames = librosa.time_to_frames(bar_times, sr=sr, hop_length=HOP)
    synced = librosa.util.sync(feats, bar_frames, aggregate=np.mean)[:, 1:n_bars + 1]
    # Bar-to-bar self-similarity, then a checkerboard kernel: a section boundary is where
    # the bars before look alike, the bars after look alike, and the two groups differ.
    X = (synced - synced.mean(axis=1, keepdims=True)) / (synced.std(axis=1, keepdims=True) + 1e-9)
    X = X / (np.linalg.norm(X, axis=0, keepdims=True) + 1e-9)
    ssm = X.T @ X
    w = 4
    sign = np.r_[-np.ones(w), np.ones(w)]
    kernel = -np.outer(sign, sign)
    padded = np.pad(ssm, w, mode="edge")
    novelty = np.array([-(padded[i:i + 2 * w, i:i + 2 * w] * kernel).sum() for i in range(n_bars)])
    novelty[:2] = novelty[-2:] = 0
    bounds = [0]
    # Keep local peaks that are at least a tenth of the biggest change in the song.
    thresh = 0.1 * novelty.max()
    for i in np.argsort(novelty)[::-1]:
        if novelty[i] < thresh or novelty[i] <= 0:
            break
        is_peak = novelty[i] >= novelty[max(0, i - 2):i + 3].max()
        if is_peak and all(abs(i - b) >= 4 for b in bounds):
            bounds.append(int(i))
    # Snap to 4-bar phrases where one is within a bar; DJ edits land on phrases.
    edges = sorted({4 * round(b / 4) if abs(b - 4 * round(b / 4)) <= 1 else b for b in bounds})
    edges = [b for b in edges if b < n_bars] + [n_bars]
    levels = np.array(rms_db_per_bar)
    lo, hi = np.percentile(levels, 33), np.percentile(levels, 66)
    sections = []
    for start, end in zip(edges[:-1], edges[1:]):
        if end <= start:
            continue
        level = float(np.mean(levels[start:end]))
        energy = "low" if level < lo else "high" if level > hi else "mid"
        sections.append({
            "start_bar": start, "end_bar": end,
            "start_s": round(float(bar_times[start]), 3),
            "energy": energy, "rms_db": round(level, 2),
        })
    return sections


def save_spectrogram(y: np.ndarray, sr: int, path: Path, bar_times: np.ndarray | None = None,
                     sections: list[dict] | None = None, title: str = "") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import librosa.display

    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, hop_length=HOP)), ref=np.max)
    fig, ax = plt.subplots(figsize=(14, 4), dpi=110)
    librosa.display.specshow(S, sr=sr, hop_length=HOP, x_axis="time", y_axis="log", ax=ax, cmap="magma")
    if sections:
        for s in sections:
            ax.axvline(s["start_s"], color="cyan", lw=1.2)
            ax.text(s["start_s"], ax.get_ylim()[1], f" bar {s['start_bar']} ({s['energy']})",
                    color="cyan", fontsize=7, va="top")
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def analyze(path: str | Path, beats_per_bar: int = 4) -> dict:
    path = Path(path)
    stereo = audio.load(path, sr=audio.DEFAULT_SR)
    y = librosa.resample(audio.to_mono(stereo), orig_sr=audio.DEFAULT_SR, target_sr=ANALYSIS_SR)
    sr = ANALYSIS_SR
    bpm, beat_times, _ = estimate_tempo_and_beats(y, sr)
    phase = find_downbeat_phase(y, sr, beat_times, beats_per_bar)
    bar_times = beat_times[phase::beats_per_bar]
    loud = measure_loudness(stereo, audio.DEFAULT_SR, bar_times)
    sections = find_sections(y, sr, bar_times, loud["rms_db_per_bar"])
    return {
        "file": path.name,
        "duration_s": round(stereo.shape[1] / audio.DEFAULT_SR, 3),
        "bpm": bpm,
        "beats_per_bar": beats_per_bar,
        "key": estimate_key(y, sr),
        "loudness": loud,
        "beats": [round(float(t), 4) for t in beat_times],
        "bars": [round(float(t), 4) for t in bar_times],
        "sections": sections,
    }


def analyze_to_dir(path: str | Path, out_dir: str | Path, spectrogram: bool = True) -> dict:
    path, out_dir = Path(path), Path(out_dir)
    result = analyze(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{path.stem}.json").write_text(json.dumps(result, indent=2))
    if spectrogram:
        y = librosa.resample(audio.to_mono(audio.load(path)), orig_sr=audio.DEFAULT_SR, target_sr=ANALYSIS_SR)
        save_spectrogram(y, ANALYSIS_SR, out_dir / f"{path.stem}.png", sections=result["sections"],
                         title=f"{path.name}  {result['bpm']} BPM  {result['key']['name']} ({result['key']['camelot']})")
    return result


def summary(result: dict) -> str:
    """One readable paragraph for Claude to quote back to a listener."""
    secs = ", ".join(f"bars {s['start_bar']}-{s['end_bar']} {s['energy']}" for s in result["sections"])
    return (f"{result['file']}: {result['bpm']} BPM, {result['key']['name']} ({result['key']['camelot']}), "
            f"{result['loudness']['integrated_lufs']} LUFS, {len(result['bars'])} bars, "
            f"{result['duration_s']:.0f}s. Sections: {secs}.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--no-spectrogram", action="store_true")
    args = ap.parse_args(argv)
    for f in args.files:
        print(summary(analyze_to_dir(f, args.out, spectrogram=not args.no_spectrogram)))


if __name__ == "__main__":
    main()
