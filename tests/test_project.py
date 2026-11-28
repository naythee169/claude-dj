import copy
import json

import pytest

from claudedj import cli
from claudedj.project import Project, ProjectError


@pytest.fixture
def proj(songs, tmp_path):
    p = Project.init(tmp_path / "mix", [songs["a"], songs["b"]])
    base = {
        "tempo": 126,
        "segments": [
            {"id": "intro", "source": "a", "from_bar": 0, "to_bar": 4},
            {"id": "drop", "source": "a", "from_bar": 8, "to_bar": 12},
            {"id": "outro", "source": "b", "from_bar": 12, "to_bar": 16,
             "transition": {"type": "crossfade", "bars": 2}},
        ],
        "master": {"lufs": -10},
    }
    p.commit(base, "first")
    return p, base


def test_init_copies_and_analyzes(proj):
    p, _ = proj
    assert set(p.data["sources"]) == {"a", "b"}
    assert (p.root / "analysis" / "a.json").exists()
    assert (p.root / "analysis" / "a.png").exists()
    starter = p.starter_recipe()
    assert starter["segments"][0]["source"] == "a"


def test_versions_branch_and_tree(proj):
    p, base = proj
    r2 = copy.deepcopy(base)
    r2["segments"][1]["eq"] = {"low": 3}
    v2, _, _ = p.commit(r2, "more bass")
    r3 = copy.deepcopy(base)
    r3["segments"][2]["transition"] = {"type": "eq_swap", "bars": 2}
    v3, _, _ = p.commit(r3, "smoother handoff", parent="v001")
    assert p.versions[v2]["parent"] == "v001"
    assert p.versions[v3]["parent"] == "v001"
    assert p.lineage(v3) == ["v001", "v003"]
    tree = p.tree()
    assert "├─ v002" in tree and "└─ v003 *" in tree
    assert p.diff("v001", "v002") == ["changed drop: eq None -> {'low': 3}"]
    # every version renders from the original songs, never from another mix
    assert json.loads((p.root / "versions/v003/recipe.json").read_text())["sources"]["a"] == "songs/a.mp3"


def test_locks(proj):
    p, base = proj
    p.lock("drop")
    changed = copy.deepcopy(base)
    changed["segments"][1]["gain_db"] = 2
    with pytest.raises(ProjectError, match="locked"):
        p.commit(changed, "touch the drop")
    removed = copy.deepcopy(base)
    del removed["segments"][1]
    with pytest.raises(ProjectError, match="locked"):
        p.commit(removed, "remove the drop")
    # a mix-wide change that alters the locked part needs an explicit OK
    faster = copy.deepcopy(base)
    faster["tempo"] = 128
    with pytest.raises(ProjectError, match="tempo"):
        p.commit(faster, "faster")
    vid, _, notices = p.commit(faster, "faster", allow_side_effects=True)
    assert notices and "tempo" in notices[0]
    # locks are inherited by children
    assert p.version(vid)["locked"] == ["drop"]
    # changing another segment is fine
    ok = copy.deepcopy(faster)
    ok["segments"][0]["gain_db"] = -2
    p.commit(ok, "quieter intro")
    p.lock("drop", locked=False)
    assert p.version()["locked"] == []


def test_cli_end_to_end(songs, tmp_path, capsys):
    root = tmp_path / "cli-mix"
    assert cli.main(["init", str(root), str(songs["a"]), str(songs["b"])]) == 0
    starter = root / "starter_recipe.json"
    assert cli.main(["commit", str(root), str(starter), "-m", "first"]) == 0
    r = json.loads(starter.read_text())
    r["segments"][0]["eq"] = {"high": 3}
    edited = tmp_path / "edit.json"
    edited.write_text(json.dumps(r))
    assert cli.main(["commit", str(root), str(edited), "-m", "brighter"]) == 0
    first_id = r["segments"][0]["id"]
    assert cli.main(["clip", str(root), "v001", "v002", "--at", first_id, "--bars", "2"]) == 0
    assert len(list((root / "clips").glob("*.mp3"))) == 3
    assert cli.main(["tree", str(root)]) == 0
    out = capsys.readouterr().out
    assert "v002 *  brighter" in out
    assert cli.main(["lock", str(root), "nope"]) == 2
