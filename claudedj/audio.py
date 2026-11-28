"""Decoding and encoding audio through ffmpeg.

All audio inside the toolkit is a float32 numpy array shaped (channels, samples).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

DEFAULT_SR = 44100


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg is not installed. Run scripts/setup.sh first.")
    return exe


def load(path: str | Path, sr: int = DEFAULT_SR, channels: int = 2) -> np.ndarray:
    """Decode any file ffmpeg understands (mp3, wav, flac, m4a...) to float32."""
    cmd = [
        _ffmpeg(), "-v", "error", "-nostdin", "-i", str(path),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", str(channels), "-ar", str(sr), "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode {path}: {proc.stderr.decode(errors='replace')}")
    data = np.frombuffer(proc.stdout, dtype=np.float32)
    return data.reshape(-1, channels).T.copy()


def save(path: str | Path, y: np.ndarray, sr: int = DEFAULT_SR, bitrate: str = "320k") -> Path:
    """Write audio. The format follows the extension (.mp3, .wav, .flac)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.atleast_2d(np.asarray(y, dtype=np.float32))
    channels = y.shape[0]
    cmd = [
        _ffmpeg(), "-v", "error", "-nostdin", "-y",
        "-f", "f32le", "-ac", str(channels), "-ar", str(sr), "-i", "-",
    ]
    ext = path.suffix.lower()
    if ext == ".mp3":
        cmd += ["-codec:a", "libmp3lame", "-b:a", bitrate]
    elif ext == ".wav":
        cmd += ["-codec:a", "pcm_s24le"]
    cmd.append(str(path))
    proc = subprocess.run(cmd, input=np.ascontiguousarray(y.T).tobytes(), capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg could not write {path}: {proc.stderr.decode(errors='replace')}")
    return path


def to_mono(y: np.ndarray) -> np.ndarray:
    return np.mean(np.atleast_2d(y), axis=0)


def db_to_gain(db: float) -> float:
    return float(10.0 ** (db / 20.0))
