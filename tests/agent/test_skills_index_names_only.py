"""skills.index_names_only + optional sidecar ``.skill_briefs.json`` in the system-prompt skill index."""

import json

import pytest

from agent.prompt_builder import clear_skills_system_prompt_cache, build_skills_system_prompt
from agent.skill_utils import (
    SKILL_BRIEF_MAX_CHARS,
    SKILL_BRIEFS_FILENAME,
    extract_skill_brief,
    load_skill_briefs,
)


@pytest.fixture(autouse=True)
def _clear_skills_cache():
    clear_skills_system_prompt_cache(clear_snapshot=True)
    yield
    clear_skills_system_prompt_cache(clear_snapshot=True)


def _seed_skill(home, name, description, brief=None, category="demo"):
    d = home / "skills" / category / name
    d.mkdir(parents=True, exist_ok=True)
    extra = f"\nbrief: {brief}" if brief is not None else ""
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}{extra}\n---\n# {name}\nbody\n",
        encoding="utf-8",
    )


def _seed_briefs(home, mapping):
    (home / "skills").mkdir(parents=True, exist_ok=True)
    (home / "skills" / SKILL_BRIEFS_FILENAME).write_text(
        json.dumps(mapping, ensure_ascii=False), encoding="utf-8"
    )


def _enable_names_only(home):
    (home / "config.yaml").write_text("skills:\n  index_names_only: true\n", encoding="utf-8")


def test_extract_skill_brief_normalizes_and_clips():
    assert extract_skill_brief({}) == ""
    assert extract_skill_brief({"brief": None}) == ""
    assert extract_skill_brief({"brief": "  '备份巡检 '"}) == "备份巡检"
    # commas/brackets are delimiters in the names-only line: folded to spaces
    assert extract_skill_brief({"brief": "a, b（c）, d"}) == "a b c d"
    long_brief = "x" * (SKILL_BRIEF_MAX_CHARS + 10)
    out = extract_skill_brief({"brief": long_brief})
    assert len(out) <= SKILL_BRIEF_MAX_CHARS and out.endswith("…")


def test_load_skill_briefs_filters_bad_entries(monkeypatch, tmp_path):
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    (skills_dir / SKILL_BRIEFS_FILENAME).write_text(
        json.dumps({"ok": "  brief  text ", "empty": "", "num": 12, "none": None}), encoding="utf-8"
    )
    out = load_skill_briefs(skills_dir)
    assert out == {"ok": "brief text", "num": "12"}


def test_default_off_renders_description_rows(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_skill(tmp_path, "alpha", "Alpha does alpha things")
    _seed_briefs(tmp_path, {"alpha": "alpha hint"})
    prompt = build_skills_system_prompt()
    assert "    - alpha: Alpha does alpha things" in prompt
    assert "[names only]" not in prompt
    assert "alpha hint" not in prompt


def test_names_only_uses_sidecar_brief_and_keeps_every_skill(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_skill(tmp_path, "alpha", "Alpha does alpha things")
    _seed_skill(tmp_path, "beta", "Beta has no brief")
    _seed_briefs(tmp_path, {"alpha": "alpha hint"})
    _enable_names_only(tmp_path)
    prompt = build_skills_system_prompt()
    line = next(ln for ln in prompt.splitlines() if ln.strip().startswith("demo [names only]:"))
    # brief shown in parentheses; a skill without a brief stays a bare name; nothing hidden
    assert "alpha（alpha hint）" in line and "beta" in line and "beta（" not in line
    # descriptions are dropped from the index in this mode
    assert "Alpha does alpha things" not in prompt
    assert "Beta has no brief" not in prompt
    assert "    - alpha:" not in prompt


def test_frontmatter_brief_works_without_sidecar(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_skill(tmp_path, "alpha", "Alpha description", brief="fm hint")
    _enable_names_only(tmp_path)
    prompt = build_skills_system_prompt()
    assert "alpha（fm hint）" in prompt


def test_toggling_the_switch_rebuilds_the_index(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_skill(tmp_path, "alpha", "Alpha description")
    _seed_briefs(tmp_path, {"alpha": "alpha hint"})
    full = build_skills_system_prompt()
    assert "Alpha description" in full
    _enable_names_only(tmp_path)
    compact = build_skills_system_prompt()
    assert "[names only]" in compact and "Alpha description" not in compact


def test_brief_edit_rebuilds_the_index(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_skill(tmp_path, "alpha", "Alpha description")
    _enable_names_only(tmp_path)
    _seed_briefs(tmp_path, {"alpha": "first hint"})
    assert "alpha（first hint）" in build_skills_system_prompt()
    _seed_briefs(tmp_path, {"alpha": "second hint"})
    assert "alpha（second hint）" in build_skills_system_prompt()


def test_index_is_byte_stable_across_rebuilds(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_skill(tmp_path, "alpha", "Alpha description")
    _seed_briefs(tmp_path, {"alpha": "alpha hint"})
    _enable_names_only(tmp_path)
    first = build_skills_system_prompt()
    second = build_skills_system_prompt()
    assert first == second
    clear_skills_system_prompt_cache(clear_snapshot=True)  # cold rebuild from disk gives the same bytes
    assert build_skills_system_prompt() == first


def test_off_switch_leaves_coding_posture_demotion_without_briefs(monkeypatch, tmp_path):
    """Default off: a brief must not leak into the coding-posture compact line either."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_skill(tmp_path, "alpha", "Alpha description")
    _seed_briefs(tmp_path, {"alpha": "alpha hint"})
    prompt = build_skills_system_prompt(compact_categories=frozenset({"demo"}))
    line = next(ln for ln in prompt.splitlines() if "demo [names only]:" in ln)
    assert "alpha" in line and "（" not in line and "alpha hint" not in prompt


def test_names_only_adds_the_omitted_description_note(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_skill(tmp_path, "alpha", "Alpha description")
    off = build_skills_system_prompt()
    assert "descriptions are omitted in this index" not in off
    _enable_names_only(tmp_path)
    on = build_skills_system_prompt()
    assert "Skill descriptions are omitted in this index" in on
    assert "skills_list" not in on.split("Skill descriptions are omitted", 1)[1][:200]


def test_sidecar_brief_wins_over_frontmatter_brief(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_skill(tmp_path, "alpha", "Alpha description", brief="fm hint")
    _seed_briefs(tmp_path, {"alpha": "side hint"})
    _enable_names_only(tmp_path)
    prompt = build_skills_system_prompt()
    assert "alpha（side hint）" in prompt and "fm hint" not in prompt


def test_warm_snapshot_keeps_brief_after_memory_cache_clear(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_skill(tmp_path, "alpha", "Alpha description")
    _seed_briefs(tmp_path, {"alpha": "alpha hint"})
    _enable_names_only(tmp_path)
    first = build_skills_system_prompt()
    assert (tmp_path / ".skills_prompt_snapshot.json").exists()
    clear_skills_system_prompt_cache(clear_snapshot=False)  # memory cache only; snapshot stays warm
    assert build_skills_system_prompt() == first
