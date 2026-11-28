from claudedj import theory


def test_camelot_round_trip():
    for pc in range(12):
        for mode in ("major", "minor"):
            assert theory.from_camelot(theory.to_camelot(pc, mode)) == (pc, mode)


def test_known_codes():
    assert theory.to_camelot(*theory.parse_key("A minor")) == "8A"
    assert theory.to_camelot(*theory.parse_key("C major")) == "8B"
    assert theory.to_camelot(*theory.parse_key("F#m")) == "11A"
    assert theory.to_camelot(*theory.parse_key("Bb major")) == "6B"


def test_semitones_between():
    assert theory.semitones_between("8A", "8A") == 0
    assert theory.semitones_between("8A", "8B") == 0          # relative keys share notes
    assert theory.semitones_between("A minor", "B minor") == 2
    assert theory.semitones_between("A minor", "G minor") == -2
    assert -6 <= theory.semitones_between("C major", "F# major") <= 6


def test_compatible():
    assert theory.compatible("8A", "9A")
    assert theory.compatible("12A", "1A")
    assert theory.compatible("8A", "8B")
    assert not theory.compatible("8A", "10A")
