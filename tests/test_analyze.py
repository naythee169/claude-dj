import json

import pytest

from claudedj import analyze, audio, synth


@pytest.mark.parametrize("name", ["a", "b", "c"])
def test_tempo_key_and_bars(songs, name):
    spec = songs["specs"][name]
    result = analyze.analyze(songs[name])
    assert result["bpm"] == pytest.approx(spec["bpm"], rel=0.005)
    assert result["key"]["name"] == spec["key"]
    assert len(result["bars"]) == spec["bars"]
    # bar 0 is the first downbeat (allowing for mp3 encoder delay)
    assert result["bars"][0] < 0.06
    bar_len = 240 / spec["bpm"]
    assert result["bars"][4] == pytest.approx(4 * bar_len, abs=0.05)


def test_sections_follow_arrangement(tmp_path):
    # synth songs are intro / build / drop / outro, a quarter each
    path = audio.save(tmp_path / "long.mp3", synth.make_song(bpm=126, key="D minor", bars=32, seed=4))
    result = analyze.analyze(path)
    starts = [s["start_bar"] for s in result["sections"]]
    assert starts == [0, 8, 16, 24]
    drop = next(s for s in result["sections"] if s["start_bar"] == 16)
    assert drop["energy"] == "high"
    assert result["sections"][0]["energy"] == "low"


def test_analyze_to_dir_writes_json_and_png(songs, tmp_path):
    analyze.analyze_to_dir(songs["b"], tmp_path)
    data = json.loads((tmp_path / "b.json").read_text())
    assert data["key"]["camelot"] == "8B"
    assert (tmp_path / "b.png").stat().st_size > 10_000
