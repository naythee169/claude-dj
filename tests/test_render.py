import numpy as np
import pyloudnorm
import pytest

from claudedj import analyze, audio, render


def recipe(songs, **over):
    r = {
        "sources": {"a": str(songs["a"]), "b": str(songs["b"])},
        "tempo": 126,
        "segments": [
            {"id": "a-build", "source": "a", "from_bar": 4, "to_bar": 8},
            {"id": "b-drop", "source": "b", "from_bar": 8, "to_bar": 12,
             "transition": {"type": "crossfade", "bars": 2}},
        ],
        "master": {"lufs": -10},
    }
    r.update(over)
    return r


def test_length_lands_on_the_bar_grid(songs, tmp_path):
    result = render.render(recipe(songs), cache_dir=tmp_path)
    bars = 8
    assert result.audio.shape[1] == pytest.approx(bars * 240 / 126 * audio.DEFAULT_SR, abs=2)
    assert [t["out_start_bar"] for t in result.timeline] == [0, 4]


def test_master_hits_loudness_and_ceiling(songs, tmp_path):
    result = render.render(recipe(songs), cache_dir=tmp_path)
    assert result.loudness["lufs"] == pytest.approx(-10, abs=0.5)
    assert render.true_peak(result.audio) <= audio.db_to_gain(-1.0) + 1e-4
    # the measured loudness is the real loudness of the output, not a pre-limiter guess
    meter = pyloudnorm.Meter(audio.DEFAULT_SR)
    assert meter.integrated_loudness(result.audio.T) == pytest.approx(result.loudness["lufs"], abs=0.05)


def test_rendered_mix_has_target_tempo(songs, tmp_path):
    r = recipe(songs, tempo=120)
    r["segments"][0]["to_bar"] = 16
    r["segments"][1].update(from_bar=0, to_bar=16)
    result = render.render(r, cache_dir=tmp_path)
    out = audio.save(tmp_path / "mix.mp3", result.audio)
    assert analyze.analyze(out)["bpm"] == pytest.approx(120, rel=0.005)


def test_key_shift(songs, tmp_path):
    # A minor (8A) moved to B minor (10A) is +2 semitones
    r = {"sources": {"a": str(songs["a"])}, "segments": [
        {"id": "x", "source": "a", "from_bar": 0, "to_bar": 16, "key": "10A"}]}
    result = render.render(r, cache_dir=tmp_path)
    assert result.timeline[0]["pitch_semitones"] == 2
    out = audio.save(tmp_path / "shifted.mp3", result.audio)
    assert analyze.analyze(out)["key"]["camelot"] == "10A"


@pytest.mark.parametrize("kind", ["crossfade", "eq_swap", "filter_out", "cut"])
def test_transitions_render_without_clipping_or_gaps(songs, tmp_path, kind):
    r = recipe(songs)
    r["segments"][1]["transition"] = {"type": kind, "bars": 2}
    r["master"] = {"lufs": None}
    result = render.render(r, cache_dir=tmp_path, master=False)
    y = result.audio
    assert np.isfinite(y).all()
    # no dropout: every beat-length window around the join has signal
    join = int(result.timeline[1]["out_start_s"] * audio.DEFAULT_SR)
    beat = int(60 / 126 * audio.DEFAULT_SR)
    for k in range(-4, 4):
        w = y[:, join + k * beat: join + (k + 1) * beat]
        assert np.sqrt(np.mean(w**2)) > 0.01


def test_eq_low_boost_adds_bass(songs, tmp_path):
    base = render.render(recipe(songs), cache_dir=tmp_path, master=False).audio
    r = recipe(songs)
    r["segments"][1]["eq"] = {"low": 6}
    boosted = render.render(r, cache_dir=tmp_path, master=False).audio
    low_base, _ = render.split_bands(base)
    low_boost, _ = render.split_bands(boosted)
    assert np.sqrt(np.mean(low_boost**2)) > 1.4 * np.sqrt(np.mean(low_base**2))


def test_key_clash_warning(songs, tmp_path):
    r = recipe(songs)
    r["sources"]["c"] = str(songs["c"])   # F# minor, 11A: clashes with 8A/8B
    r["segments"][1]["source"] = "c"
    result = render.render(r, cache_dir=tmp_path)
    assert any("clash" in w for w in result.warnings)


@pytest.mark.parametrize("bad, msg", [
    ({"segments": []}, "at least one segment"),
    ({"segments": [{"id": "x", "source": "zz", "from_bar": 0, "to_bar": 4}]}, "not in sources"),
    ({"segments": [{"id": "x", "source": "a", "from_bar": 4, "to_bar": 4}]}, "to_bar"),
    ({"segments": [{"id": "x", "source": "a", "from_bar": 0, "to_bar": 4, "volume": 3}]}, "unknown fields"),
])
def test_validation(songs, bad, msg):
    with pytest.raises(render.RecipeError, match=msg):
        render.validate(recipe(songs, **bad))
