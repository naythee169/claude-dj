# Recipe format

A recipe is a JSON file that describes a whole mix. Every render starts from the original
songs, so a recipe is the complete truth about a version: nothing is ever "baked in".

```json
{
  "name": "Clarity x Party Rock",
  "sources": {"clarity": "songs/clarity.mp3", "party": "songs/party-rock.mp3"},
  "tempo": 128,
  "key": null,
  "segments": [
    {"id": "clarity-intro", "source": "clarity", "from_bar": 0, "to_bar": 16},
    {"id": "party-drop", "source": "party", "from_bar": 32, "to_bar": 48,
     "key": "8A", "eq": {"low": 2}, "transition": {"type": "eq_swap", "bars": 8}},
    {"id": "clarity-chorus", "source": "clarity", "from_bar": 48, "to_bar": 64,
     "transition": {"type": "crossfade", "bars": 4}, "fade_out_bars": 4}
  ],
  "master": {"lufs": -9, "ceiling_db": -1}
}
```

## Top level

| field | meaning |
|---|---|
| `sources` | name → song file, relative to the recipe (or the project root inside a project). Project recipes get the project's songs automatically. |
| `tempo` | output BPM. Every segment is time-stretched to it. Default: the first segment's song. |
| `key` | default target key for every segment (`"8A"`, `"A minor"`, `"Am"`). `null` or `"original"` keeps each song's key. |
| `segments` | the mix, in playback order. |
| `master` | final pass, below. |

## Segment

Bars are counted from the song's first downbeat, using the bar grid in its analysis
(`analysis/<song>.json` → `bars`). Bar numbers can be fractional (`8.5` is the middle of bar 8).

| field | meaning |
|---|---|
| `id` | unique name. Locks, diffs and clips refer to segments by id, so keep ids stable across versions. |
| `source` | which song. |
| `from_bar`, `to_bar` | the slice of the song (to_bar is exclusive). |
| `key` | target key for this segment (overrides the recipe `key`). Shifts by the smallest interval; a mode change aims at the relative key, so `8A` → `8B` is no shift. |
| `pitch` | explicit semitone shift, overrides `key`. |
| `gain_db` | level change. |
| `eq` | `{"low": dB, "mid": dB, "high": dB}`, shelves at 120 Hz and 6 kHz, bell at 1 kHz. Move the corners with `low_hz`, `mid_hz`, `high_hz`. |
| `filter` | `{"highpass": Hz, "lowpass": Hz}`. |
| `reverb` | 0–1 wet amount. |
| `fade_in_bars`, `fade_out_bars` | fades inside the segment. |
| `transition` | how this segment comes in from the previous one, below. |
| `note` | free text, ignored by the renderer and by locks. |

### Transitions

`{"type": ..., "bars": N}` on the incoming segment. The incoming segment starts right after the
outgoing segment's `to_bar`; the outgoing song keeps playing for `N` more bars underneath it.
So a transition never moves where the incoming segment lands on the timeline.

| type | sound |
|---|---|
| `crossfade` | equal-power fade over N bars (the default; with no `bars` it acts as a cut). |
| `eq_swap` | classic DJ bass swap: mids and highs crossfade over N bars, the low end (<180 Hz) swaps over one beat at the midpoint so the two basslines never stack. |
| `filter_out` | the outgoing song is high-passed away (40 Hz → 8 kHz sweep) while the incoming fades in. |
| `cut` | hard edit on the bar line (5 ms micro-fades to avoid clicks). Consecutive segments of the same song with no transition play seamlessly. |

## Master

| field | default | meaning |
|---|---|---|
| `lufs` | -10 | integrated loudness target. `null` skips loudness matching. |
| `ceiling_db` | -1 | limiter ceiling (peak). |
| `glue` | true | gentle 2:1 bus compression before the limiter. |
| `eq`, `filter` | none | same shape as on a segment, applied to the whole mix. |

## Warnings the renderer gives

Renders return warnings meant to be read back to the listener: tempo changes over 8%,
pitch shifts over 2 semitones, keys that clash during an overlap (by Camelot), slices past
the end of a song, and a master that couldn't reach its loudness target under the ceiling.

## Versions and locks

Inside a project, `claude-dj commit` saves each recipe as a new version (a child of the current
one, or of `--parent`). `claude-dj lock <project> <segment-id>` locks a segment: later versions
must keep it exactly as it is. A mix-wide change that would still alter it (tempo, key, master)
is refused unless `--allow-side-effects` is passed, and changes to the neighbouring transition
are reported. Loudness matching runs over the whole mix, so a locked segment's level can still
move by a fraction of a dB when other parts change.
