"""A remix project: the original songs, their analyses, and a tree of versions.

Each version is a recipe plus the mix rendered from it. Versions never edit each other:
a new idea is a new child version, and going back is just picking an older one as the parent.
Locked segments must stay identical in every descendant until they are unlocked.

Layout on disk:

    my-mix/
      project.json            the version tree (the save point)
      songs/                  copies of the uploaded originals, never modified
      analysis/<song>.json    + <song>.png spectrogram
      versions/v003/recipe.json, mix.mp3, report.json
      clips/                  before/after comparisons
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import shutil
from pathlib import Path

from . import analyze, audio, render

PROJECT_FILE = "project.json"


class ProjectError(RuntimeError):
    pass


class Project:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.file = self.root / PROJECT_FILE
        if not self.file.exists():
            raise ProjectError(f"no {PROJECT_FILE} in {self.root}; run `claude-dj init` first")
        self.data = json.loads(self.file.read_text())

    # ------------------------------------------------------------ creation

    @classmethod
    def init(cls, root: str | Path, songs: list[str | Path], name: str | None = None) -> "Project":
        root = Path(root).resolve()
        if (root / PROJECT_FILE).exists():
            raise ProjectError(f"{root} already has a project")
        (root / "songs").mkdir(parents=True, exist_ok=True)
        sources = {}
        for song in songs:
            song = Path(song)
            sid = _slug(song.stem, sources)
            dest = root / "songs" / f"{sid}{song.suffix.lower()}"
            shutil.copy2(song, dest)
            sources[sid] = f"songs/{dest.name}"
        data = {"name": name or root.name, "sources": sources, "versions": {}, "current": None,
                "created": _now()}
        (root / PROJECT_FILE).write_text(json.dumps(data, indent=2))
        proj = cls(root)
        proj.analyze_songs()
        return proj

    def analyze_songs(self) -> dict[str, dict]:
        out = {}
        for sid, rel in self.data["sources"].items():
            path = self.root / rel
            json_path = self.root / "analysis" / f"{sid}.json"
            if json_path.exists():
                out[sid] = json.loads(json_path.read_text())
            else:
                out[sid] = analyze.analyze_to_dir(path, self.root / "analysis")
                # keep analysis/<id>.json stable even if the file stem differs
                produced = self.root / "analysis" / f"{path.stem}.json"
                if produced != json_path:
                    produced.rename(json_path)
            # seed the render cache so renders don't re-analyze
            cache = self.cache_dir / f"{path.stem}.{render.file_hash(path)}.json"
            if not cache.exists():
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(out[sid], indent=2))
        return out

    @property
    def cache_dir(self) -> Path:
        return self.root / ".cache"

    def save(self) -> None:
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        tmp.replace(self.file)

    # ------------------------------------------------------------ versions

    @property
    def versions(self) -> dict:
        return self.data["versions"]

    def version(self, vid: str | None = None) -> dict:
        vid = vid or self.data["current"]
        if vid not in self.versions:
            raise ProjectError(f"no version {vid!r}; have {list(self.versions)}")
        return self.versions[vid]

    def recipe(self, vid: str | None = None) -> dict:
        vid = vid or self.data["current"]
        return json.loads((self.root / self.version(vid)["recipe"]).read_text())

    def starter_recipe(self) -> dict:
        """Every source's sections back to back, joined by 4-bar crossfades: a starting point."""
        analyses = self.analyze_songs()
        segments = []
        for sid in self.data["sources"]:
            for i, sec in enumerate(analyses[sid]["sections"]):
                seg = {"id": f"{sid}-{i + 1}-{sec['energy']}", "source": sid,
                       "from_bar": sec["start_bar"], "to_bar": sec["end_bar"]}
                if segments and sec["end_bar"] - sec["start_bar"] >= 4:
                    seg["transition"] = {"type": "crossfade", "bars": 4} if i == 0 else {"type": "cut"}
                segments.append(seg)
        first = next(iter(self.data["sources"]))
        return {"name": self.data["name"], "sources": dict(self.data["sources"]),
                "tempo": analyses[first]["bpm"], "segments": segments, "master": {"lufs": -10}}

    def commit(self, recipe: dict, note: str, parent: str | None = "current",
               allow_side_effects: bool = False) -> tuple[str, render.Render, list[str]]:
        """Validate a recipe against the parent's locks, render it, and add it as a new version."""
        recipe = copy.deepcopy(recipe)
        recipe.pop("_base_dir", None)
        recipe["sources"] = {**self.data["sources"], **recipe.get("sources", {})}
        render.validate(recipe)
        parent_id = self.data["current"] if parent == "current" else parent
        notices = []
        locked: list[str] = []
        if parent_id:
            parent_recipe = self.recipe(parent_id)
            locked = list(self.version(parent_id).get("locked", []))
            notices = self.check_locks(parent_recipe, recipe, locked, allow_side_effects)
        vid = f"v{len(self.versions) + 1:03d}"
        vdir = self.root / "versions" / vid
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "recipe.json").write_text(json.dumps(recipe, indent=2))
        recipe["_base_dir"] = str(self.root)
        result = render.render(recipe, cache_dir=self.cache_dir)
        audio.save(vdir / "mix.mp3", result.audio, result.sr)
        report = result.report() | {"lock_notices": notices}
        (vdir / "report.json").write_text(json.dumps(report, indent=2))
        self.versions[vid] = {
            "parent": parent_id, "note": note, "created": _now(),
            "recipe": f"versions/{vid}/recipe.json", "mix": f"versions/{vid}/mix.mp3",
            "report": f"versions/{vid}/report.json", "locked": locked,
        }
        self.data["current"] = vid
        self.save()
        return vid, result, notices

    def check_locks(self, old: dict, new: dict, locked: list[str], allow_side_effects: bool) -> list[str]:
        """Refuse edits to locked segments. Global changes (tempo, key, master) that would
        alter a locked segment are refused too unless allow_side_effects is set."""
        notices = []
        new_ids = {s["id"] for s in new["segments"]}
        for sid in locked:
            if sid not in new_ids:
                raise ProjectError(f"segment {sid!r} is locked and can't be removed (unlock it first)")
            old_seg = _segment(old, sid)
            new_seg = _segment(new, sid)
            if _strip(old_seg) != _strip(new_seg) or old["sources"][old_seg["source"]] != new["sources"][new_seg["source"]]:
                raise ProjectError(f"segment {sid!r} is locked; this recipe changes it (unlock it first)")
            if render.segment_fingerprint(old, sid) != render.segment_fingerprint(new, sid):
                globals_changed = [k for k in ("tempo", "key", "master") if old.get(k) != new.get(k)]
                msg = (f"locked segment {sid!r} will sound different because the mix-wide "
                       f"{', '.join(globals_changed)} changed")
                if not allow_side_effects:
                    raise ProjectError(msg + " (pass allow_side_effects / --allow-side-effects to accept)")
                notices.append(msg)
            # a neighbour's transition into or out of a locked segment also changes how it sounds
            idx_new = [s["id"] for s in new["segments"]].index(sid)
            idx_old = [s["id"] for s in old["segments"]].index(sid)
            for label, a, b in (("incoming", idx_old + 1, idx_new + 1), ("previous", idx_old - 1, idx_new - 1)):
                oa = old["segments"][a] if 0 <= a < len(old["segments"]) else None
                nb = new["segments"][b] if 0 <= b < len(new["segments"]) else None
                if (oa or {}).get("id") != (nb or {}).get("id") or (
                        label == "incoming" and (oa or {}).get("transition") != (nb or {}).get("transition")):
                    notices.append(f"locked segment {sid!r}: the {label} neighbour or its transition changed, "
                                   "so its edge will sound different")
        return notices

    def lock(self, segment_id: str, vid: str | None = None, locked: bool = True) -> list[str]:
        v = self.version(vid)
        ids = {s["id"] for s in self.recipe(vid)["segments"]}
        if segment_id not in ids:
            raise ProjectError(f"no segment {segment_id!r} in {vid or self.data['current']}; have {sorted(ids)}")
        cur = set(v.get("locked", []))
        cur = cur | {segment_id} if locked else cur - {segment_id}
        v["locked"] = sorted(cur)
        self.save()
        return v["locked"]

    def checkout(self, vid: str) -> None:
        self.version(vid)
        self.data["current"] = vid
        self.save()

    def lineage(self, vid: str) -> list[str]:
        chain = []
        while vid:
            chain.append(vid)
            vid = self.versions[vid]["parent"]
        return chain[::-1]

    def tree(self) -> str:
        children: dict[str | None, list[str]] = {}
        for vid, v in self.versions.items():
            children.setdefault(v["parent"], []).append(vid)
        lines = []

        def walk(vid: str, prefix: str, last: bool) -> None:
            v = self.versions[vid]
            mark = " *" if vid == self.data["current"] else ""
            lock = f"  [locked: {', '.join(v['locked'])}]" if v.get("locked") else ""
            lines.append(f"{prefix}{'└─ ' if last else '├─ '}{vid}{mark}  {v['note']}{lock}")
            kids = children.get(vid, [])
            for i, k in enumerate(kids):
                walk(k, prefix + ("   " if last else "│  "), i == len(kids) - 1)

        roots = children.get(None, [])
        for i, r in enumerate(roots):
            walk(r, "", i == len(roots) - 1)
        return "\n".join(lines) if lines else "(no versions yet)"

    def diff(self, a: str, b: str) -> list[str]:
        ra, rb = self.recipe(a), self.recipe(b)
        out = []
        for k in ("tempo", "key", "master"):
            if ra.get(k) != rb.get(k):
                out.append(f"{k}: {ra.get(k)} -> {rb.get(k)}")
        ids_a = [s["id"] for s in ra["segments"]]
        ids_b = [s["id"] for s in rb["segments"]]
        for sid in ids_a:
            if sid not in ids_b:
                out.append(f"removed segment {sid}")
        for sid in ids_b:
            if sid not in ids_a:
                out.append(f"added segment {sid}")
            elif _segment(ra, sid) != _segment(rb, sid):
                sa, sb = _segment(ra, sid), _segment(rb, sid)
                keys = sorted(k for k in set(sa) | set(sb) if sa.get(k) != sb.get(k))
                out.append(f"changed {sid}: " + ", ".join(f"{k} {sa.get(k)} -> {sb.get(k)}" for k in keys))
        if [i for i in ids_a if i in ids_b] != [i for i in ids_b if i in ids_a]:
            out.append("segment order changed")
        return out


def _segment(recipe: dict, sid: str) -> dict:
    return next(s for s in recipe["segments"] if s["id"] == sid)


def _strip(seg: dict) -> dict:
    return {k: v for k, v in seg.items() if k != "note"}


def _slug(stem: str, taken: dict) -> str:
    base = "".join(c if c.isalnum() else "-" for c in stem.lower()).strip("-") or "song"
    base = "-".join(p for p in base.split("-") if p)[:32]
    sid, n = base, 2
    while sid in taken:
        sid, n = f"{base}-{n}", n + 1
    return sid


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
