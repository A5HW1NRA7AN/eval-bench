"""Workspaces, `bench group`, and the UI's helpers (no Streamlit needed: the app imports it only when it runs)."""

import json
import os
import subprocess
import sys

import typer
from typer.testing import CliRunner

from bench import cli, config, templates, ui


def _python(code: str, workspace: str | None = None) -> list[str]:
    """Run code in a fresh process (module paths are read at import) and return its printed lines."""
    env = {k: v for k, v in os.environ.items() if k != "BENCH_WORKSPACE"} | ({"BENCH_WORKSPACE": workspace} if workspace else {})
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.splitlines()


def test_a_workspace_has_its_own_folders_and_none_changes_nothing():
    probe = "from bench import config, export; print(config.PDF_DIR); print(config.DATA_DIR); print(export.GOLDEN)"
    assert _python(probe) == [str(config.ROOT / "pdfs"), str(config.ROOT / "data"), str(config.ROOT / "data/golden")]
    assert _python(probe, "demo") == [str(config.ROOT / "workspaces/demo/pdfs"), str(config.ROOT / "workspaces/demo/data"),
                                      str(config.ROOT / "workspaces/demo/data/golden")]


def test_switching_workspace_in_the_ui_points_every_module_at_it():
    probe = ("import sys; from pathlib import Path; from bench import config, ui, export\n"
             "def stale(root): return sorted(f'{m}.{k}' for m, mod in list(sys.modules.items()) if m.startswith('bench.') "
             "for k, v in vars(mod).items() if isinstance(v, Path) and (v == root or root in v.parents))\n"
             "ui.use('demo'); print(stale(config.ROOT / 'data')); ui.use('main'); print(stale(config.ROOT / 'workspaces' / 'demo'))")
    assert _python(probe) == ["[]", "[]"]  # no module keeps the other folder's paths


def test_every_pipeline_button_names_a_cli_command():
    commands = typer.main.get_command(cli.app).commands
    for args in ui.STAGES.values():
        group = commands[args[0]]
        assert len(args) == 1 or args[1].startswith("-") or args[1] in group.commands, args


def test_bench_group_saves_known_pdfs_once(isolated):
    for name in ("dairy-book.pdf", "nutrition.pdf", "stats.pdf"):
        (config.PDF_DIR / name).write_bytes(b"")
    runner = CliRunner()
    assert runner.invoke(cli.app, ["group", "feeding", "dairy,nutrition"]).exit_code == 0
    assert json.loads(templates.TOPICS.read_text())["groups"] == {"feeding": ["dairy-book.pdf", "nutrition.pdf"]}
    result = runner.invoke(cli.app, ["group", "other", "nutrition"])
    assert result.exit_code == 1 and "already in another group" in result.output
    assert "matches 0 PDFs" in runner.invoke(cli.app, ["group", "x", "nope"]).output
    assert runner.invoke(cli.app, ["group", "feeding", "none"]).exit_code == 0 and templates.load_topics()["groups"] == {}


def test_ui_helpers_highlight_safely_and_see_the_lock(isolated):
    assert ui.painted("a <b> c", [(2, 5, "fact f0", 'F1: "x"')]) == (
        "<div class='review-text'>a <span class=\"fact f0\" title=\"F1: &quot;x&quot;\">&lt;b&gt;</span> c</div>")
    overlap = ui.painted("abcdef", [(1, 4, "fact f0", "F1"), (3, 5, "fact f1", "F2"), (3, 4, "ans", "")])
    assert '<span class="fact f0" title="F1">bc</span>' in overlap and '<span class="fact f0 f1 ans" title="F1 | F2">d</span>' in overlap
    assert '<span class="fact f1" title="F2">e</span>f</div>' in overlap and ui.painted("abc", [(5, 9, "x", "")]).endswith(">abc</div>")
    q = {"answer": "two hours; antibodies", "evidence": [{"segment_id": "s1", "start": 10, "quote": "Feed within two hours: antibodies."},
                                                         {"segment_id": "s2", "start": 0, "quote": "two hours"}]}
    assert ui.answer_spans(q, "s1") == [(22, 31), (33, 43)] and ui.answer_spans(q, "s9") == []
    assert ui.busy() is None
    with cli._writing("facts"):
        assert ui.busy() == f"pid {os.getpid()}: bench facts"  # the command holding the lock, as the sidebar shows it
    trace = config.DATA_DIR / "trace.jsonl"
    trace.write_text("".join(json.dumps({"n": n}) + "\n" for n in range(5)) + '{"n": 5, "cut')  # a line still being written
    assert [r["n"] for r in ui.tail_rows(trace, 3)] == [2, 3, 4]


def test_a_scored_question_shows_its_passages_with_the_quote_and_answer_marked(isolated):
    import json

    from bench import evaluate
    said = []

    class St:
        def __getattr__(self, name):
            if name == "container":
                from contextlib import nullcontext
                return lambda **_: nullcontext()
            return lambda text="", **_: said.append(str(text))

    quote = "Give the calf colostrum within two hours of birth."
    r = {"golden_answer": "within two hours of birth", "expected": [quote], "answer": "Within two hours.", "outcome": "right",
         "passages": [{"rank": 1, "text": "Unrelated.", "holds": False}, {"rank": 2, "text": f"Feeding. {quote}", "holds": True, "used": True,
                                                                           "source": {"pdf": "book.pdf", "pages": [3, 3]}, "score": 0.5}]}
    ui.question_detail(St(), r)
    page = "\n".join(said)
    assert "✅ 2. ● book.pdf p3 · score 0.500" in page and 'class="fact f2 ans"' in page and "Unrelated." in page
    for name, manifest in (("20261101-old", {"test_set": "x"}), ("20261102-1200-dense", {"name": "dense", "golden": {"track": "templates", "templates": ["a"]}})):
        (evaluate.RUNS / name).mkdir(parents=True)
        (evaluate.RUNS / name / "manifest.json").write_text(json.dumps(manifest))
    assert ui.describe("20261101-old") == "20261101-old (bench evaluate, before golden sets)"
    assert ui.describe("20261102-1200-dense") == "dense · templates (a) · 20261102-1200"
