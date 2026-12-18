"""`bench` command line: the pipeline stages (segment, facts, questions, templates run, or a track's stages with run),
then checks, quality, the workbook, golden sets and your verdicts, scoring a system's results against a golden set,
comparisons, template and group settings, and the web UI."""

from __future__ import annotations

import fcntl
import functools
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import typer

from bench import config
from bench.config import FACT_CHARS, MAX_FACTS, MIN_FACTS, BenchError

app = typer.Typer(no_args_is_help=True, add_completion=False)
DOC = typer.Option(None, help="Only PDFs whose file name contains this text")
FORCE = typer.Option(False, help="Redo rows that are already current (per section, group of PDFs or PDF)")


@contextmanager
def _writing(command: str) -> Iterator[None]:
    """One writing command at a time per data folder: a second one stops instead of corrupting the files."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (config.DATA_DIR / ".lock").open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.seek(0)
            raise BenchError(f"another bench command is writing data/ ({f.read().strip() or 'unknown'}); "
                             "wait for it to finish") from None
        f.seek(0)
        f.truncate()
        f.write(f"pid {os.getpid()}: bench {command}")
        f.flush()
        try:
            yield
        finally:
            f.seek(0)
            f.truncate()
            fcntl.flock(f, fcntl.LOCK_UN)


def _command(writes: bool = False) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """A CLI command: a BenchError becomes one red line and exit code 1; `writes` takes the data lock."""
    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                if not writes:
                    return fn(*args, **kwargs)
                with _writing(fn.__name__):
                    return fn(*args, **kwargs)
            except BenchError as exc:
                typer.secho(f"✗ {exc}", fg="red", err=True)
                raise typer.Exit(1) from None
        return wrapper
    return decorate


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Also print each agent's prompt and output"),
         no_cache: bool = typer.Option(False, "--no-cache", help="Ask the model again instead of using cached answers")) -> None:
    """Search-quality benchmark. Every agent call is shown as it runs and saved to data/trace.jsonl;
    answers are cached in data/cache/."""
    from bench import llm

    llm.VERBOSE, llm.USE_CACHE = verbose, not no_cache


@app.command()
@_command(writes=True)
def segment(refresh: bool = typer.Option(False, help="Re-extract page text from the PDFs")) -> None:
    """1. Cut the PDFs into segments along their tables of contents -> data/segments.jsonl."""
    from bench.segments import run_segments

    run_segments(refresh=refresh)


@app.command()
@_command(writes=True)
def facts(doc: str = DOC, max_facts: int = typer.Option(None, help=f"Facts per segment (default: one per {FACT_CHARS:,} characters, {MIN_FACTS}-{MAX_FACTS})"),
          force: bool = FORCE) -> None:
    """2. Extract facts per segment and keep those whose quote is in the PDF -> data/facts.jsonl."""
    from bench.facts import run_facts

    run_facts(doc=doc, max_facts=max_facts, force=force)


@app.command()
@_command(writes=True)
def questions(doc: str = DOC, force: bool = FORCE) -> None:
    """3. Per group of PDFs, the orchestrator plans which question type each verified fact (or pair of facts) gets;
    writers write them and the audit keeps those that pass -> data/questions.jsonl."""
    from bench.orchestrator import run_questions

    run_questions(doc=doc, force=force)


@app.command()
@_command(writes=True)
def run(track: str = typer.Option("both", help="general (facts and general questions), templates (template facts and "
                                                  "questions) or both; each track's golden set is written apart")) -> None:
    """Run a track's stages in order, checking each stage's output before the next one starts, then write each track's
    golden set (data/golden/) and the workbook."""
    from bench.checks import print_checks
    from bench.export import TRACKS, golden, run_export
    from bench.facts import run_facts
    from bench.orchestrator import run_questions, run_templates
    from bench.segments import run_segments

    tracks = list(TRACKS) if track == "both" else [track]
    if not set(tracks) <= set(TRACKS):
        raise BenchError("track must be general, templates or both")
    stages = {"segment": run_segments, **({"facts": run_facts, "questions": run_questions} if "general" in tracks else {}),
              **({"templates": run_templates} if "templates" in tracks else {})}
    for name, stage in stages.items():
        typer.echo(f"\n== {name}")
        stage()
        if not print_checks([name]):
            raise BenchError(f"stopped: the {name} output failed a check")
    try:  # the golden sets first, so a failing workbook can't cost them
        for t in tracks:
            golden(t)
    finally:
        run_export()


@app.command()
@_command(writes=True)
def export() -> None:
    """Write every stage's output and checks, and the agent calls summed per run and role, to one workbook -> data/bench.xlsx."""
    from bench.export import run_export

    run_export()


@app.command(name="golden")
@_command(writes=True)
def golden_set(track: str = typer.Option(..., help="general or templates: a golden set holds one track, never both"),
               templates: str = typer.Option("", help="Templates, comma-separated (templates track; all switched-on ones if left out)"),
               approved_only: bool = typer.Option(False, "--approved-only", help="Only facts and questions you approved (bench review)"),
               sample: int = typer.Option(0, help="Only this many questions (and their facts), stratified by PDF, type and split; "
                                                  "a larger sample holds a smaller one"),
               seed: int = typer.Option(0, help="Another seed draws another sample")) -> None:
    """Write one track's golden set: its questions and facts, with evidence, verdicts and a header ->
    data/golden/golden-qa_<track>_<n>pdfs_<date>_<id>.json, and beside it its questions alone, its questions with their
    sources, its facts (CSV) and its stats (Markdown and JSON). An unchanged set reuses its files."""
    from bench.export import golden

    if track == "general" and templates:
        raise BenchError("--templates is for the templates track")
    golden(track, [t.strip() for t in templates.split(",") if t.strip()], approved_only, sample, seed)


@app.command()
@_command()
def review(uids: list[str] = typer.Argument(..., help="uids of facts or questions (in golden files, the workbook and the UI)"),
           verdict: str = typer.Option(..., help="approved, wrong, needs-fix, or clear to remove a verdict"),
           note: str = typer.Option("", help="Why, or what needs fixing")) -> None:
    """Record your verdict on facts or questions (data/reviews.json). It never changes what is generated; golden sets carry
    it, and --approved-only keeps approved items. Takes its own lock, so you can review while a stage runs."""
    from bench.export import review as record

    record(uids, verdict, note)


@app.command()
@_command()
def check(stage: str = typer.Argument(None, help="segment, facts, questions or templates (all if left out)")) -> None:
    """Check every stage's saved output without the LLM: is it complete, verbatim and in step?"""
    from bench.checks import STAGES, print_checks

    if stage and stage not in STAGES:
        raise typer.BadParameter(f"choose one of {', '.join(STAGES)}")
    if not print_checks([stage] if stage else None):
        raise typer.Exit(1)


templates_app = typer.Typer(no_args_is_help=True, help="Topic templates: what users ask about one kind of document. Runs use "
                                                        "templates/final/; drafts (templates/drafts/) are reviewed, then finalised.")
app.add_typer(templates_app, name="templates")


@templates_app.command("run")
@_command(writes=True)
def templates_run(doc: str = DOC, force: bool = FORCE) -> None:
    """Per PDF, the orchestrator plans facts and questions for each section's switched-on intents and workers
    write them -> data/templates.jsonl."""
    from bench.orchestrator import run_templates

    run_templates(doc=doc, force=force)


@templates_app.command("list")
@_command()
def templates_list() -> None:
    """Each template and its intents (on or off), and the sections it applies to (by the orchestrator, the rules or you)."""
    from bench.segments import load_segments
    from bench.templates import (
        assigned,
        categorised,
        is_on,
        load_topics,
        pdf_rows,
        templates,
    )

    from bench.templates import drafts

    tmpls, topics, saved = templates(), load_topics(), categorised(pdf_rows())
    for name, t in tmpls.items():
        intents = ", ".join(i if is_on(topics, name, t, i) else f"{i} (off)" for i in t.intents)
        typer.echo(f"{name} [{'on' if is_on(topics, name, t) else 'off'}]: {intents}")
    typer.echo(f"drafts (not used by runs): {', '.join(drafts()) or 'none'}\n")
    for segment in (s for s in load_segments() if s["use_for_questions"]):
        names, by = assigned(segment, tmpls, topics, saved)
        typer.echo(f"  {segment['segment_id']}: {', '.join(names) or '-'} ({by})")


@templates_app.command("assign")
@_command(writes=True)
def templates_assign(section: str = typer.Argument(..., help="A section id, or part of one (e.g. a PDF's name)"),
                     names: str = typer.Argument(..., help="Templates, comma-separated; 'none' for no template; 'auto' to let the orchestrator decide again")) -> None:
    """Override the orchestrator's categorisation for the matching sections."""
    from bench.segments import load_segments
    from bench.templates import load_topics, save_topics, templates

    tmpls, topics = templates(), load_topics()
    chosen = [] if names == "none" else [n.strip() for n in names.split(",") if n.strip()]
    if names != "auto" and (unknown := set(chosen) - set(tmpls)):
        raise BenchError(f"unknown template: {', '.join(sorted(unknown))} (templates: {', '.join(tmpls)})")
    used = [s["segment_id"] for s in load_segments() if s["use_for_questions"]]
    matched = [section] if section in used else [sid for sid in used if section.lower() in sid.lower()]  # an exact id wins
    if not matched:
        raise BenchError(f"no section used for questions matches {section!r}")
    for sid in matched:
        if names == "auto":
            topics["sections"].pop(sid, None)
        else:
            topics["sections"][sid] = chosen
    save_topics(topics)
    typer.echo(f"{len(matched)} section(s): {'categorised by the orchestrator' if names == 'auto' else ', '.join(chosen) or 'no template'}")


@templates_app.command("draft")
@_command(writes=True)
def templates_draft(name: str = typer.Argument(..., help="The new template's name: lower-case letters, digits and _"),
                    doc: str = typer.Option(..., help="PDFs whose file name contains this text (several: a kind of document)")) -> None:
    """An agent drafts a template from PDFs -> templates/drafts/<name>.toml, for you to review and finalise. Code keeps the
    cue words and signals the PDFs use; a draft is never overwritten and never used by a run."""
    from bench.orchestrator import draft_template

    path, notes = draft_template(name, doc)
    typer.echo(f"drafted {path.relative_to(config.ROOT)}" + "".join(f"\n  - {n}" for n in notes)
               + f"\nReview it (the UI's Templates tab, or any editor), then: bench templates finalise {name}")


@templates_app.command("save")
@_command()
def templates_save(name: str = typer.Argument(..., help="The template's name"),
                   source: str = typer.Argument("-", help="A TOML file, or - to read it from standard input")) -> None:
    """Check a template and save it as a draft (templates/drafts/<name>.toml), your text and comments as given."""
    import sys
    from pathlib import Path

    from bench.templates import save_draft

    text = sys.stdin.read() if source == "-" else Path(source).read_text()
    typer.echo(f"saved {save_draft(name, text).relative_to(config.ROOT)}")


@templates_app.command("revise")
@_command()
def templates_revise(name: str) -> None:
    """Copy a final template into templates/drafts/ to change it; the final one stays in use until you finalise."""
    from bench.templates import revise

    typer.echo(f"copied to {revise(name).relative_to(config.ROOT)}: edit it, then bench templates finalise {name}")


@templates_app.command("finalise")
@_command(writes=True)
def templates_finalise(name: str) -> None:
    """Check a draft and move it to templates/final/, where runs use it. The PDFs it applies to are redone by the next
    `bench templates run`."""
    from bench.templates import finalise

    typer.echo(f"finalised {finalise(name).relative_to(config.ROOT)}; run `bench templates run` to use it")


def _switch(name: str, intent: str | None, on: bool) -> None:
    from bench.templates import load_topics, save_topics, templates

    tmpls, topics = templates(), load_topics()
    if name not in tmpls or (intent and intent not in tmpls[name].intents):
        raise BenchError(f"no such template or intent: {name}{'.' + intent if intent else ''}")
    topics["switches"][f"{name}.{intent}" if intent else name] = on
    save_topics(topics)
    typer.echo(f"{name}{'.' + intent if intent else ''} switched {'on' if on else 'off'}")


@app.command()
@_command(writes=True)
def group(name: str = typer.Argument(..., help="The group's name"),
          pdfs: str = typer.Argument(..., help="PDFs, comma-separated parts of their file names; 'none' removes the group")) -> None:
    """Group PDFs whose facts multi-hop questions may pair (data/topics.json); a PDF in no group is paired only within itself."""
    from bench.pdf import pdf_files
    from bench.templates import load_topics, save_topics

    topics, known = load_topics(), [p.name for p in pdf_files()]
    if pdfs == "none":
        topics["groups"].pop(name, None)
    else:
        chosen = []
        for part in (x.strip() for x in pdfs.split(",") if x.strip()):
            found = [part] if part in known else [k for k in known if part.lower() in k.lower()]  # an exact name wins
            if len(found) != 1:
                raise BenchError(f"{part!r} matches {len(found)} PDFs in {config.PDF_DIR.name}/; give a part of one file name")
            chosen += found
        if elsewhere := [p for p in chosen for g, ps in topics["groups"].items() if g != name and p in ps]:
            raise BenchError(f"already in another group: {', '.join(elsewhere)}")
        topics["groups"][name] = sorted(set(chosen))
    save_topics(topics)
    typer.echo(f"group {name}: {', '.join(topics['groups'].get(name, [])) or 'removed'}")


@templates_app.command("on")
@_command(writes=True)
def templates_on(name: str, intent: str = typer.Argument(None)) -> None:
    """Switch a template (or one of its intents) on for this data folder."""
    _switch(name, intent, True)


@templates_app.command("off")
@_command(writes=True)
def templates_off(name: str, intent: str = typer.Argument(None)) -> None:
    """Switch a template (or one of its intents) off for this data folder: no calls, nothing deleted."""
    _switch(name, intent, False)


@templates_app.command("coverage")
@_command(writes=True)
def templates_coverage() -> None:
    """Which intents each section states, and which today's facts and questions cover (code only) -> data/coverage.md."""
    from collections import Counter

    from bench.facts import FACTS, load_rows
    from bench.pdf import write_text
    from bench.questions import question_rows
    from bench.segments import load_segments
    from bench.templates import (
        COVERAGE,
        by_section,
        categorised,
        coverage,
        coverage_report,
        load_topics,
        pdf_rows,
        templates,
    )

    tmpls, template_rows = templates(), pdf_rows()
    rows = coverage(load_segments(), load_rows(FACTS), by_section(question_rows()), tmpls, load_topics(), by_section(template_rows),
                    categorised(template_rows))
    write_text(COVERAGE, coverage_report(rows, tmpls))
    for name in tmpls:
        counts = Counter(r["status"] for r in rows if r["template"] == name)
        typer.echo(f"{name}: {', '.join(f'{n} {s}' for s, n in counts.items()) or 'no section assigned'}")
    typer.echo(f"wrote {COVERAGE}")


@app.command()
@_command()
def compare(a: str = typer.Argument(..., help="A run in data/runs/, or 'list' to list them"),
            b: str = typer.Argument("", help="Another run (the newest if left out)")) -> None:
    """Two runs on the questions both scored (matched by content id): per type, and what one found that the other missed -> data/compare.md."""
    from bench.evaluate import compare as compare_runs
    from bench.evaluate import runs
    from bench.pdf import write_text

    if a == "list":
        typer.echo("\n".join(runs()) or "no kept runs yet")
        return
    if not b and not (b := (runs() or [""])[-1]):
        raise BenchError("no kept runs yet: score one with `bench score`")
    text = compare_runs(a, b)
    write_text(config.DATA_DIR / "compare.md", text)
    typer.echo(text)


@app.command()
@_command()
def quality(name: str = typer.Option("", help="A short name for this measurement (e.g. baseline)"),
            compare: tuple[str, str] = typer.Option((None, None), help="Two measurements in data/quality/ (a unique part of each "
                                                                       "name, or a file's path): what changed from the first to the second")) -> None:
    """How well the agents did, measured by code from the saved rows (no LLM): per track, shares with 95% intervals ->
    data/quality/<run>.json. Agent changes are judged on these and on your verdicts, never on retrieval scores."""
    from bench import quality as q

    if compare[0]:
        if name:
            raise BenchError("--name names a new measurement; --compare only reads two")
        typer.echo(q.compare(*compare))
        return
    with _writing("quality"):
        path = q.measure(name)
    typer.echo(q.report(q.load(str(path))) + f"\n\nkept in {path}")


@app.command()
@_command()
def score(path: str = typer.Argument(..., help="Results JSONL: one line per question, {\"uid\", \"passages\": [...] best first, "
                                                    "\"answer\" and \"used\" optional} (see SETUP.md)"),
          golden: str = typer.Option(..., help="The golden set the results answer (data/golden/*.json)"),
          name: str = typer.Option("", help="A short name for this system or run (the results file's name if left out)"),
          decline: str = typer.Option("I don't know", help="What the system says when it has no answer (several: separate with |)")) -> None:
    """Score a search system or chatbot by the text it returned for a golden set: passages that hold the answer (hit@k,
    MRR), answers by regex, and declines -> data/runs/<run>-<name>/ (report.md, results.jsonl, manifest.json, stats.json)."""
    from pathlib import Path

    from bench.evaluate import score_results

    folder = score_results(Path(path), Path(golden), name, decline)
    typer.echo((folder / "report.md").read_text())
    typer.echo(f"\nkept in {folder}")


@app.command()
@_command()
def ui(port: int = typer.Option(8501, help="Port on 127.0.0.1")) -> None:
    """Open the web UI (Streamlit, an optional extra: uv run --extra ui bench ui): every stage, per workspace."""
    import subprocess
    import sys

    try:
        import streamlit  # noqa: F401
    except ImportError:
        raise BenchError("the UI needs Streamlit: run `uv run --extra ui bench ui`") from None
    typer.echo(f"bench ui: open http://127.0.0.1:{port} (Ctrl-C stops it)")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(config.ROOT / "bench" / "ui.py"), "--server.address", "127.0.0.1",
                    "--server.port", str(port), "--server.headless", "true", "--browser.gatherUsageStats", "false"], check=False)



if __name__ == "__main__":
    app()
