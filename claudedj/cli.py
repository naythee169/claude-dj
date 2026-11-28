"""claude-dj command line.

    claude-dj init my-mix song1.mp3 song2.mp3      copy songs in, analyze them, write a starter recipe
    claude-dj analyze song.mp3 [--out dir]         BPM, bars, key, loudness, sections, spectrogram
    claude-dj commit my-mix recipe.json -m "note"  render a recipe as a new version (child of current)
    claude-dj tree my-mix                          show the version tree
    claude-dj show my-mix [v003]                   recipe, timeline and warnings of a version
    claude-dj diff my-mix v002 v003                what changed between two versions
    claude-dj checkout my-mix v002                 make v002 current (next commit branches from it)
    claude-dj lock my-mix drop [--unlock]          lock a segment so later versions can't change it
    claude-dj clip my-mix v002 v003 --at drop      before/after clip of the same moment
    claude-dj render recipe.json --out mix.mp3     one-off render outside a project
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import analyze, clips, render
from .project import Project, ProjectError


def _print_render(vid: str, result: render.Render, notices: list[str]) -> None:
    print(f"{vid}: {result.audio.shape[1] / result.sr:.1f}s at {result.tempo} BPM, "
          f"{result.loudness.get('lufs')} LUFS, peak {result.loudness.get('peak_dbfs')} dBFS")
    for t in result.timeline:
        tr = t["transition_in"]
        tr_s = (f" <- {tr['type']}" + (f" {tr['bars']:g} bars" if tr["bars"] else "")) if tr else ""
        print(f"  bar {t['out_start_bar']:>6g}  {t['out_start_s']:7.2f}s  {t['id']} "
              f"({t['source']}, {t['out_bars']} bars){tr_s}")
    for w in result.warnings + notices:
        print("  warning:", w)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="claude-dj", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init")
    p.add_argument("project")
    p.add_argument("songs", nargs="+")
    p.add_argument("--name")

    p = sub.add_parser("analyze")
    p.add_argument("files", nargs="+")
    p.add_argument("--out", default="analysis")
    p.add_argument("--no-spectrogram", action="store_true")

    p = sub.add_parser("commit")
    p.add_argument("project")
    p.add_argument("recipe")
    p.add_argument("-m", "--note", required=True)
    p.add_argument("--parent", default="current", help="version to branch from (default: current)")
    p.add_argument("--allow-side-effects", action="store_true")

    p = sub.add_parser("tree")
    p.add_argument("project")

    p = sub.add_parser("show")
    p.add_argument("project")
    p.add_argument("version", nargs="?")

    p = sub.add_parser("diff")
    p.add_argument("project")
    p.add_argument("a")
    p.add_argument("b")

    p = sub.add_parser("checkout")
    p.add_argument("project")
    p.add_argument("version")

    p = sub.add_parser("lock")
    p.add_argument("project")
    p.add_argument("segment")
    p.add_argument("--version")
    p.add_argument("--unlock", action="store_true")

    p = sub.add_parser("clip")
    p.add_argument("project")
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--at", required=True, help="segment id, or an output bar number")
    p.add_argument("--bars", type=float, default=8)

    p = sub.add_parser("render")
    p.add_argument("recipe")
    p.add_argument("--out", default="mix.mp3")
    p.add_argument("--cache", default=".dj-cache")

    args = ap.parse_args(argv)
    try:
        return _run(args)
    except (ProjectError, render.RecipeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    if args.cmd == "init":
        proj = Project.init(args.project, args.songs, args.name)
        analyses = proj.analyze_songs()
        for sid, an in analyses.items():
            print(f"{sid}: " + analyze.summary(an))
        starter = proj.root / "starter_recipe.json"
        starter.write_text(json.dumps(proj.starter_recipe(), indent=2))
        print(f"wrote {starter}; edit it, then `claude-dj commit {args.project} {starter} -m 'first pass'`")
    elif args.cmd == "analyze":
        for f in args.files:
            print(analyze.summary(analyze.analyze_to_dir(f, args.out, spectrogram=not args.no_spectrogram)))
    elif args.cmd == "commit":
        proj = Project(args.project)
        recipe = json.loads(Path(args.recipe).read_text())
        vid, result, notices = proj.commit(recipe, args.note, parent=args.parent,
                                           allow_side_effects=args.allow_side_effects)
        _print_render(vid, result, notices)
        print(f"  mix: {proj.root / proj.version(vid)['mix']}")
    elif args.cmd == "tree":
        print(Project(args.project).tree())
    elif args.cmd == "show":
        proj = Project(args.project)
        v = proj.version(args.version)
        print(json.dumps({"version": args.version or proj.data["current"], **v,
                          "recipe_body": proj.recipe(args.version),
                          "report": json.loads((proj.root / v["report"]).read_text())}, indent=2))
    elif args.cmd == "diff":
        for line in Project(args.project).diff(args.a, args.b) or ["no differences"]:
            print(line)
    elif args.cmd == "checkout":
        Project(args.project).checkout(args.version)
        print(f"current version is now {args.version}")
    elif args.cmd == "lock":
        locked = Project(args.project).lock(args.segment, args.version, locked=not args.unlock)
        print("locked:", ", ".join(locked) or "(nothing)")
    elif args.cmd == "clip":
        proj = Project(args.project)
        vb, va = proj.version(args.before), proj.version(args.after)
        at = args.at
        paths = clips.before_after(proj.root / vb["mix"], proj.root / vb["report"],
                                   proj.root / va["mix"], proj.root / va["report"],
                                   at, proj.root / "clips", f"{args.before}_vs_{args.after}_{at}", args.bars)
        for k, p in paths.items():
            print(f"{k}: {p}")
    elif args.cmd == "render":
        result = render.render_to_file(args.recipe, args.out, args.cache)
        _print_render(args.out, result, [])
    return 0


if __name__ == "__main__":
    sys.exit(main())
