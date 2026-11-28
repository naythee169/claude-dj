"""Every test song is generated here; no real recordings live in the repo."""

import pytest

from claudedj import audio, synth


@pytest.fixture(scope="session")
def songs(tmp_path_factory):
    d = tmp_path_factory.mktemp("songs")
    specs = {
        "a": dict(bpm=124.0, key="A minor", bars=16, seed=1),
        "b": dict(bpm=128.0, key="C major", bars=16, seed=2),
        "c": dict(bpm=100.0, key="F# minor", bars=16, seed=3),
    }
    paths = {}
    for name, spec in specs.items():
        paths[name] = audio.save(d / f"{name}.mp3", synth.make_song(**spec))
    paths["specs"] = specs
    return paths
