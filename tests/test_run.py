"""End to end: `bench run` on a small generated PDF, with fake agents, an in-memory Qdrant and fake embeddings
(see conftest.py), plus the safety net around it: the run lock, failing sections, outages and atomic writes."""

import json
import re

import pymupdf
import pytest
from openpyxl import load_workbook
from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models.function import FunctionModel
from typer.testing import CliRunner

from bench import cli, config, facts, llm, pdf, segments
from bench.checks import all_checks
from bench.config import BenchError

PAGES = ["Calves should get colostrum within two hours of birth. Colostrum gives the newborn calf antibodies against "
         "common infections and diseases, so the first feed matters a great deal for its health and growth.",
         "A dairy cow giving ten litres of milk a day needs about four kilograms of concentrate mixture. Clean water "
         "should always be available, because a milking cow drinks a lot of it every day in summer and winter alike.",
         "Sheds should be cleaned every day and the floor kept dry. A dry floor prevents hoof problems and mastitis, "
         "and good drainage keeps flies away from the animals and from the milk they give to the dairy farmer."]


def _pdf(path):
    doc = pymupdf.open()
    for text in PAGES:
        doc.new_page().insert_textbox(pymupdf.Rect(72, 72, 520, 760), text, fontsize=11)
    doc.save(path)


def _agents(messages, info):
    """Every agent's reply, told apart by its instructions."""
    system, prompt = messages[-1].instructions, messages[-1].parts[-1].content
    if system.startswith("You categorise the sections"):  # the orchestrator: which templates each section answers
        reply = {"sections": [{"section": "s1", "templates": ["animal_care"]}]}
    elif system.startswith("You read one part"):  # a reader: what the part states for each intent
        para = re.search(r"\[(p\d+)\][^\[]*mastitis", prompt)
        reply = {"entries": [{"intent": "prevention", "subject": "mastitis", "paragraphs": [para.group(1)],
                              "detail": "a dry floor prevents mastitis"}] if para and "- prevention:" in prompt else []}
    elif system.startswith("You plan the template questions"):  # the orchestrator's plan: every entry, one subject
        reply = {"subjects": [{"name": "mastitis", "entries": re.findall(r"^(e\d+) ", prompt, re.MULTILINE)}], "briefs": []}
    elif system.startswith("You write one fact") and "Subject: mastitis" in prompt:
        unit = re.search(r"\[(p\d+\.s\d+)\][^\n]*mastitis", prompt).group(1)
        reply = {"facts": [{"claim": "A dry shed floor prevents hoof problems and mastitis in dairy animals.", "first": unit, "last": unit}]}
    elif system.startswith("You plan fact extraction"):
        reply = {"topics": [{"topic": "colostrum timing", "kind": "figure", "paragraphs": ["p1"]}] if "colostrum" in prompt else []}
    elif system.startswith("You write one fact"):
        reply = {"facts": [{"claim": "Calves should get colostrum within two hours of birth.", "first": "p1.s1", "last": "p1.s1"}]}
    elif system.startswith("You review facts"):
        reply = {"reviews": [{"id": "f1", "verdict": "keep", "claim": "", "reason": ""}]}
    elif system.startswith("You review benchmark questions"):
        reply = {"reviews": []}
    elif "TYPE: direct" in system and "DOCUMENT TYPE" in prompt:  # a template writer
        reply = {"questions": [{"question": "How can dairy farmers prevent mastitis in their cows?", "fact_ids": ["f1"],
                                "answer": "A dry floor prevents hoof problems and mastitis", "absent_term": ""}]}
    elif system.startswith("You plan the general questions"):  # the orchestrator: a direct question for each fact
        reply = {"items": [{"type": "direct", "ref": g, "absent_term": "", "brief": ""} for g in re.findall(r"^(g\d+) \|", prompt, re.MULTILINE)]}
    elif "TYPE: direct" in system and "ITEMS:" in prompt:  # a general writer: one question per item
        reply = {"questions": [{"item": i, "question": "How soon after birth should a calf be fed colostrum?", "answer": "within two hours of birth"}
                               for i in re.findall(r"^- (i\d+):", prompt, re.MULTILINE)]}
    else:
        reply = {"questions": []}
    return ModelResponse(parts=[TextPart(json.dumps(reply))])


@pytest.fixture
def book(isolated, monkeypatch):
    _pdf(pdf.PDF_DIR / "book.pdf")
    monkeypatch.setattr(llm, "model", lambda: FunctionModel(_agents))
    return isolated


def test_bench_run_end_to_end(book):
    result = CliRunner().invoke(cli.app, ["run"])
    assert result.exit_code == 0, result.output
    assert all(ok for checks in all_checks().values() for _, ok, _ in checks)
    scored, topical = [json.loads(line) for line in (config.DATA_DIR / "results.jsonl").read_text().splitlines()]
    assert topical["intent"] == "animal_care.prevention" and "template" not in scored
    assert scored["uid"] and scored["first_rank"] == 1  # the fake embedding finds the colostrum chunk first
    report = (config.DATA_DIR / "report.md").read_text()
    assert "| direct | 1 |" in report and "| book.pdf | 1 |" in report and (config.DATA_DIR / "bench.xlsx").exists()
    (run,) = (config.DATA_DIR / "runs").iterdir()  # the run is kept with what it scored
    manifest, stats = (json.loads((run / name).read_text()) for name in ("manifest.json", "stats.json"))
    assert manifest["test_set"] in report and manifest["pdfs"][0][0] == "book.pdf" and len(scored["ranked"]) >= 1
    assert stats["questions"]["kept"] == {"direct": 1} and stats["retrieval"]["by_type"][0]["n"] == 1
    assert {p.name for p in run.iterdir()} >= {"facts.jsonl", "questions.jsonl", "results.jsonl", "report.md"}
    (general,) = [json.loads(line) for line in (config.DATA_DIR / "questions.jsonl").read_text().splitlines()]  # one row per group
    assert general["group"] == "book.pdf" and general["pdfs"] == ["book.pdf"] and general["failed_calls"] == []
    assert [(it["id"], it["type"], it["by"], it["outcome"]) for it in general["plan"]["items"]] == [("i1", "direct", "orchestrator", "book-01:q01")]
    assert stats["questions"]["generation"]["items_by"] == {"orchestrator": 1} and stats["questions"]["generation"]["facts_used"] == 1

    (row,) = [json.loads(line) for line in (config.DATA_DIR / "templates.jsonl").read_text().splitlines()]  # one row per PDF
    assert row["sections"] == {"book-01": {"templates": ["animal_care"], "by": "orchestrator"}}
    assert [(e["id"], e["pick"]["by"], e["pick"]["subject"]) for e in row["entries"]] == [("e1", "orchestrator", "mastitis")]
    assert [(f["fact_id"], f["intent"], f["subject"], f["entry"]) for f in row["facts"]] == [("book-01:tf01", "prevention", "mastitis", "e1")]
    assert [(q["question_id"], q["intent"]) for q in row["questions"]] == [("book-01:t01", "prevention")]
    assert row["failed_calls"] == [] and row["calls"]["orchestrator plan"] == 1
    generation = stats["templates"]["generation"]
    assert generation["questions"]["kept"] == 1 and generation["picks"] == {"orchestrator": 1} and generation["cells"] == 1
    assert {"Plan", "Question plan"} <= set(load_workbook(config.DATA_DIR / "bench.xlsx").sheetnames)
    assert "## Topic templates" in report and "| animal_care.prevention | 1 |" in report
    assert "## Baselines" in report and "| keyword search (BM25) | 1 |" in report
    assert "## Strict and lenient" in report and "## Dev and held-out" in report and scored["split"] in ("dev", "held-out")
    assert scored["lenient"]["hit@1"] >= scored["hit@1"] and "strict_lenient" in stats["retrieval"]
    # bench run wrote one golden set per track, never mixed
    general_set, template_set = (json.loads(next((config.DATA_DIR / "golden").glob(f"golden-qa_{label}_1pdfs_*.json")).read_text())
                                 for label in ("general", "templates-animal_care"))
    assert general_set["golden"]["track"] == "general" and general_set["golden"]["question_set"] in report
    assert [q["question_id"] for q in general_set["questions"]] == ["book-01:q01"] and "template" not in general_set["questions"][0]
    assert general_set["questions"][0]["evidence"][0]["pdf"] == "book.pdf" and general_set["questions"][0]["verdict"] == "unreviewed"
    assert general_set["questions"][0]["fact_uids"] == [general_set["facts"][0]["uid"]] and general_set["golden"]["generation"]["facts"]["kept"] == 1
    assert template_set["golden"]["templates"] == ["animal_care"] and [q["intent"] for q in template_set["questions"]] == ["prevention"]
    assert template_set["golden"]["counts"]["by_intent"] == {"animal_care.prevention": 1} and len(template_set["facts"]) == 1
    csv_text = next((config.DATA_DIR / "golden").glob("golden-qa_general_*.csv")).read_text()
    assert csv_text.startswith("kind,uid,id,pdf,pages") and "\nfact," in csv_text and "\nquestion," in csv_text

    calls = len((config.DATA_DIR / "trace.jsonl").read_text().splitlines())
    files = sorted((config.DATA_DIR / "golden").iterdir())
    assert CliRunner().invoke(cli.app, ["run"]).exit_code == 0  # a second run resumes: no agent call, golden files reused
    assert len((config.DATA_DIR / "trace.jsonl").read_text().splitlines()) == calls
    assert sorted((config.DATA_DIR / "golden").iterdir()) == files


def test_a_golden_set_holds_one_track_carries_verdicts_and_is_never_rewritten(book):
    assert CliRunner().invoke(cli.app, ["run", "--track", "templates"]).exit_code == 0
    assert not (config.DATA_DIR / "questions.jsonl").exists()  # the templates track runs no general stage
    (first,) = (config.DATA_DIR / "golden").glob("golden-qa_templates-animal_care_*.json")
    golden = json.loads(first.read_text())
    question, fact = golden["questions"][0], golden["facts"][0]
    runner = CliRunner()
    assert runner.invoke(cli.app, ["golden", "--track", "templates", "--approved-only"]).exit_code == 1  # nothing approved yet
    assert runner.invoke(cli.app, ["review", "nosuchuid00", "--verdict", "approved"]).exit_code == 1
    assert runner.invoke(cli.app, ["review", question["uid"], fact["uid"], "--verdict", "approved", "--note", "checked p1"]).exit_code == 0
    assert runner.invoke(cli.app, ["golden", "--track", "templates", "--templates", "nosuch"]).exit_code == 1
    assert runner.invoke(cli.app, ["golden", "--track", "general", "--templates", "animal_care"]).exit_code == 1
    assert runner.invoke(cli.app, ["golden", "--track", "templates", "--approved-only"]).exit_code == 0
    approved = [p for p in (config.DATA_DIR / "golden").glob("*.json") if p != first]
    assert len(approved) == 1 and first.read_text() == json.dumps(golden, indent=1, ensure_ascii=False)  # a new file; the old one untouched
    kept = json.loads(approved[0].read_text())
    assert kept["golden"]["approved_only"] and kept["questions"][0]["verdict"] == "approved" and kept["questions"][0]["note"] == "checked p1"
    assert kept["golden"]["counts"]["verdicts"] == {"approved": 2} and kept["golden"]["question_set"] == golden["golden"]["question_set"]
    assert runner.invoke(cli.app, ["golden", "--track", "templates", "--approved-only"]).exit_code == 0  # unchanged: reused
    assert len(list((config.DATA_DIR / "golden").glob("*.json"))) == 2
    reviews = json.loads((config.DATA_DIR / "reviews.json").read_text())
    assert reviews[question["uid"]]["text"] == question["question"] and reviews[fact["uid"]]["kind"] == "fact"
    assert runner.invoke(cli.app, ["review", question["uid"], "--verdict", "clear"]).exit_code == 0
    assert question["uid"] not in json.loads((config.DATA_DIR / "reviews.json").read_text())


def test_golden_csv_cells_never_run_as_formulas():
    from bench.export import _safe
    assert _safe("=1+1") == "'=1+1" and _safe("-5 kg") == "'-5 kg" and _safe("5 kg") == "5 kg" and _safe(None) == ""


def test_errors_are_one_line_and_the_lock_stops_a_second_writer(book):
    assert CliRunner().invoke(cli.app, ["segment"]).exit_code == 0
    result = CliRunner().invoke(cli.app, ["facts", "--doc", "nothing-like-this"])
    assert result.exit_code == 1 and "matches no PDF" in result.output and "Traceback" not in result.output
    with cli._writing("facts"):
        result = CliRunner().invoke(cli.app, ["facts"])
    assert result.exit_code == 1 and "another bench command is writing data/" in result.output


def test_a_failing_section_is_left_to_do_and_the_rest_is_saved(book, monkeypatch):
    seen = []

    def work(segment):
        seen.append(segment["segment_id"])
        if segment["segment_id"] == "b":
            raise ConnectionError("endpoint down at [/v1] [type=json_invalid]")  # brackets must not break the printout

    with pytest.raises(BenchError, match="1 section"):
        facts.run_each([{"segment_id": s} for s in "abc"], work, "facts")
    assert seen == ["a", "b", "c"]
    with pytest.raises(BenchError, match="in a row"):  # stops instead of trying every section of a long outage
        facts.run_each([{"segment_id": s} for s in "bbbbb"], work, "facts")
    assert seen.count("b") == 1 + config.MAX_FAILURES


def test_a_toc_outage_saves_nothing_but_an_unreadable_toc_falls_back(book, monkeypatch):
    pages = pdf.load_pages()
    monkeypatch.setattr(segments, "find_toc_pages", lambda pages: [1])

    def outage(*args, **kwargs):
        raise ConnectionError("endpoint down")

    monkeypatch.setattr(segments.llm, "call", outage)
    with pytest.raises(BenchError, match="Nothing was saved"):
        segments.segment_pdf(pages)
    assert not (config.DATA_DIR / "cache").exists()  # no answer cached

    def garbage(*args, **kwargs):
        raise UnexpectedModelBehavior("not JSON")

    monkeypatch.setattr(segments.llm, "call", garbage)
    assert [s["segment_id"] for s in segments.segment_pdf(pages)] == ["book-01"]  # one segment for the whole PDF


def test_rows_of_removed_sections_are_saved_away_and_max_facts_sticks(book, monkeypatch):
    assert CliRunner().invoke(cli.app, ["run"]).exit_code == 0
    rows = [json.loads(line) for line in facts.FACTS.read_text().splitlines()]
    pdf.write_jsonl(facts.FACTS, rows + [{**rows[0], "segment_id": "gone-01"}])  # a section that no longer exists
    assert CliRunner().invoke(cli.app, ["facts"]).exit_code == 0
    assert [json.loads(line)["segment_id"] for line in facts.FACTS.read_text().splitlines()] == ["book-01"]

    assert CliRunner().invoke(cli.app, ["facts", "--max-facts", "3", "--force"]).exit_code == 0
    calls = len(llm.TRACE.read_text().splitlines())
    result = CliRunner().invoke(cli.app, ["run"])  # keeps each row's own max_facts: nothing is redone
    assert result.exit_code == 0, result.output
    assert len(llm.TRACE.read_text().splitlines()) == calls


def test_a_failed_call_in_the_trace_does_not_break_the_export(book, monkeypatch):
    assert CliRunner().invoke(cli.app, ["run"]).exit_code == 0
    with llm.TRACE.open("a") as f:
        f.write(json.dumps({"time": "t", "run": "r", "role": "planner", "label": "x [/v1] [type=json]", "model": "m",
                            "seconds": 1.0, "prompt": "p", "error": "ConnectionError: [/]"}) + "\n")
    result = CliRunner().invoke(cli.app, ["export"])
    assert result.exit_code == 0, result.output


def test_writes_are_atomic(tmp_path, monkeypatch):
    target = tmp_path / "rows.jsonl"
    pdf.write_jsonl(target, [{"n": 1}])
    real_dumps = json.dumps

    def failing(row, **kwargs):
        if row == {"n": 3}:
            raise KeyboardInterrupt
        return real_dumps(row, **kwargs)

    monkeypatch.setattr(pdf.json, "dumps", failing)
    with pytest.raises(KeyboardInterrupt):
        pdf.write_jsonl(target, [{"n": 2}, {"n": 3}])
    assert target.read_text() == '{"n": 1}\n' and not (tmp_path / ".rows.jsonl.tmp").exists()
