"""End to end: `bench run` on a small generated PDF, with fake agents, an in-memory Qdrant and fake embeddings
(see conftest.py), plus the safety net around it: the run lock, failing sections, outages and atomic writes."""

import csv
import hashlib
import io
import json
import re
from collections import Counter

import pymupdf
import pytest
from openpyxl import load_workbook
from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models.function import FunctionModel
from typer.testing import CliRunner

from bench import cli, config, export, facts, llm, pdf, questions, segments, templates
from bench.checks import all_checks
from bench.config import BenchError
from bench.evaluate import wilson

PAGES = ["Calves should get colostrum within two hours of birth. Colostrum gives the newborn calf antibodies against "
         "common infections and diseases, so the first feed matters a great deal for its health and growth.",
         "A dairy cow giving ten litres of milk a day needs about four kilograms of concentrate mixture. Clean water "
         "should always be available, because a milking cow drinks a lot of it every day in summer and winter alike.",
         "Sheds should be cleaned every day and the floor kept dry. A dry floor prevents hoof problems and mastitis, "
         "and good drainage keeps flies away from the animals and from the milk they give to the dairy farmer."]


def _rows(path):
    return list(csv.DictReader(io.StringIO(path.read_text())))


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
    assert (config.DATA_DIR / "bench.xlsx").exists()
    (general,) = [json.loads(line) for line in (config.DATA_DIR / "questions.jsonl").read_text().splitlines()]  # one row per group
    assert general["group"] == "book.pdf" and general["pdfs"] == ["book.pdf"] and general["failed_calls"] == []
    assert [(it["id"], it["type"], it["by"], it["outcome"]) for it in general["plan"]["items"]] == [("i1", "direct", "orchestrator", "book-01:q01")]

    (row,) = [json.loads(line) for line in (config.DATA_DIR / "templates.jsonl").read_text().splitlines()]  # one row per PDF
    assert row["sections"] == {"book-01": {"templates": ["animal_care"], "by": "orchestrator"}}
    assert [(e["id"], e["pick"]["by"], e["pick"]["subject"]) for e in row["entries"]] == [("e1", "orchestrator", "mastitis")]
    assert [(f["fact_id"], f["intent"], f["subject"], f["entry"]) for f in row["facts"]] == [("book-01:tf01", "prevention", "mastitis", "e1")]
    assert [(q["question_id"], q["intent"]) for q in row["questions"]] == [("book-01:t01", "prevention")]
    assert row["failed_calls"] == [] and row["calls"]["orchestrator plan"] == 1
    book = load_workbook(config.DATA_DIR / "bench.xlsx")
    assert {"Plan", "Question plan"} <= set(book.sheetnames)
    calls = [dict(zip([c.value for c in book["Agent calls"][1]], [c.value for c in r])) for r in book["Agent calls"].iter_rows(min_row=2)]
    assert sum(r["calls"] for r in calls) == len(llm.TRACE.read_text().splitlines())  # one row per run and role
    assert len(calls) == len({r["role"] for r in calls}) and not any(r["failed"] for r in calls)

    # bench run wrote one golden set per track, never mixed
    general_set, template_set = (json.loads(next(p for p in export.golden_sets() if p.name.startswith(f"golden-qa_{label}_1pdfs_")).read_text())
                                 for label in ("general", "templates-animal_care"))
    assert general_set["golden"]["track"] == "general" and general_set["golden"]["generation"]["items_by"] == {"orchestrator": 1}
    doc_id = hashlib.sha256((pdf.PDF_DIR / "book.pdf").read_bytes()).hexdigest()
    assert general_set["golden"]["corpus"] == [{"file_name": "book.pdf", "doc_id": doc_id, "pages": 3, "status": {"text": 3}}]
    files = [("question_types.toml", config.QUESTION_TYPES), ("vocab.toml", questions.VOCAB),
             *((f"templates/final/{p.name}", p) for p in sorted(templates.TEMPLATES_DIR.glob("*.toml")))]
    sha = {name: hashlib.sha256(path.read_bytes()).hexdigest()[:12] for name, path in files}
    assert general_set["golden"]["config"] == {"question_types.toml": sha["question_types.toml"], "vocab.toml": sha["vocab.toml"],
                                               "topics.json": None}  # no groups or switches set
    assert template_set["golden"]["config"] == {**sha, "topics.json": None}  # every final template: categorising reads them all
    assert general_set["golden"]["generation"]["facts"]["failed_calls"] == 0
    assert [q["question_id"] for q in general_set["questions"]] == ["book-01:q01"] and "template" not in general_set["questions"][0]
    assert general_set["questions"][0]["evidence"][0]["pdf"] == "book.pdf" and general_set["questions"][0]["verdict"] == "unreviewed"
    assert general_set["questions"][0]["fact_uids"] == [general_set["facts"][0]["uid"]] and general_set["golden"]["generation"]["facts"]["kept"] == 1
    assert template_set["golden"]["templates"] == ["animal_care"] and [q["intent"] for q in template_set["questions"]] == ["prevention"]
    assert template_set["golden"]["counts"]["by_intent"] == {"animal_care.prevention": 1} and len(template_set["facts"]) == 1
    generation = template_set["golden"]["generation"]
    assert generation["questions"]["kept"] == 1 and generation["picks"] == {"orchestrator": 1} and generation["cells"] == 1
    # beside each set's JSON (questions first): its questions alone, with their sources, its facts and its stats
    (general_json,) = [p for p in export.golden_sets() if "_general_" in p.name]  # the stats JSON isn't a set
    assert list(json.loads(general_json.read_text())) == ["golden", "questions", "facts"]
    assert sorted(p.name for p in general_json.parent.glob(general_json.stem + "*")) == sorted(
        [general_json.name, *(p.name for p in export.downloads(general_json))])
    alone, sources, facts_csv = (_rows(p) for p in export.downloads(general_json)[:3])
    q, f = general_set["questions"][0], general_set["facts"][0]
    assert alone == [{"uid": q["uid"], "question": q["question"], "answer": "within two hours of birth", "type": "direct",
                      "split": q["split"], "answerable": "True"}]
    assert "template" not in sources[0] and sources[0]["claims"] == f["claim"] and sources[0]["quote"] == f["quote"]
    assert sources[0]["pdf"] == "book.pdf" and sources[0]["section"] == f["section"] and sources[0]["pages"] == "1"
    assert facts_csv[0]["claim"] == f["claim"] and facts_csv[0]["topic"] == "colostrum timing" and "template" not in facts_csv[0]
    stats = export.downloads(general_json)[3].read_text()
    assert "## Review" in stats and "## By PDF" in stats and "| book.pdf | 1 | 1 |" in stats and "## Config" in stats
    assert json.loads(export.downloads(general_json)[4].read_text()) == general_set["golden"]
    assert general_set["golden"]["review"] == {"sample": [q["uid"]], "size": 1, "reviewed": 0, "errors": 0, "error_rate": None, "interval": None}
    (template_json,) = [p for p in export.golden_sets() if "_templates-" in p.name]
    assert {"template", "intent", "subject"} <= set(_rows(export.downloads(template_json)[2])[0]) and "topic" not in _rows(export.downloads(template_json)[2])[0]

    # the agents' quality, measured by code from the rows; each golden header carries its track's
    measured = CliRunner().invoke(cli.app, ["quality", "--name", "base"])
    assert measured.exit_code == 0, measured.output
    (kept,) = (config.DATA_DIR / "quality").glob("*-base.json")
    m = json.loads(kept.read_text())
    general, topical = ({(x["stage"], x["metric"]): x for x in m["tracks"][t]} for t in ("general", "templates"))
    assert (general[("facts", "kept by the audit")]["k"], general[("facts", "kept by the audit")]["n"]) == (1, 1) and m["left_out"] == {}
    assert general[("questions", "direct items filled")]["value"] == 1.0 and general[("plan", "plan calls with no usable answer (code planned them)")]["k"] == 0
    assert general[("review", "sample questions people found wrong or needing a fix")]["value"] is None  # nothing reviewed yet
    assert topical[("questions", "kept by the audit")]["value"] == 1.0 and topical[("intents", "stated intents covered by a question")]["k"] == 1
    assert m["tracks"]["general"][:-1] == general_set["golden"]["quality"] and m["tracks"]["templates"][:-1] == template_set["golden"]["quality"]
    assert "## Quality" in stats and "| facts | kept by the audit | 100.0% (1/1) | facts tried |" in stats
    assert "# Quality" in measured.output and "kept in" in measured.output

    # any system's results are scored against a golden set by the text it returned
    q = general_set["questions"][0]
    results = config.DATA_DIR / "system.jsonl"
    results.write_text(json.dumps({"uid": q["uid"], "passages": [{"text": "Unrelated.", "score": 0.9}, {"text": q["evidence"][0]["quote"], "score": 0.5}],
                                   "answer": q["answer"], "used": [2]}) + "\n")
    golden_file = general_json
    scored = CliRunner().invoke(cli.app, ["score", str(results), "--golden", str(golden_file), "--name", "made-up"])
    assert scored.exit_code == 0, scored.output
    assert "| all | 1 | 0.00 | 1.00 |" in scored.output and "right, from a passage that holds the answer | 1 | 1.00" in scored.output
    (run,) = (config.DATA_DIR / "runs").iterdir()
    assert run.name.endswith("-made-up") and {p.name for p in run.iterdir()} == {"results.jsonl", "report.md", "manifest.json", "stats.json"}

    calls = len((config.DATA_DIR / "trace.jsonl").read_text().splitlines())
    files = sorted((config.DATA_DIR / "golden").iterdir())
    assert CliRunner().invoke(cli.app, ["run"]).exit_code == 0  # a second run resumes: no agent call, golden files reused
    assert len((config.DATA_DIR / "trace.jsonl").read_text().splitlines()) == calls
    assert sorted((config.DATA_DIR / "golden").iterdir()) == files


def test_a_golden_set_holds_one_track_carries_verdicts_and_is_never_rewritten(book):
    assert CliRunner().invoke(cli.app, ["run", "--track", "templates"]).exit_code == 0
    assert not (config.DATA_DIR / "questions.jsonl").exists()  # the templates track runs no general stage
    (first,) = export.golden_sets()
    golden = json.loads(first.read_text())
    question, fact = golden["questions"][0], golden["facts"][0]
    runner = CliRunner()
    export.downloads(first)[0].unlink()  # say, a set written before downloads existed
    result = runner.invoke(cli.app, ["golden", "--track", "templates"])
    assert "unchanged since" in result.output and export.downloads(first)[0].exists()  # the missing download is written
    assert runner.invoke(cli.app, ["golden", "--track", "templates", "--approved-only"]).exit_code == 1  # nothing approved yet
    assert runner.invoke(cli.app, ["review", "nosuchuid00", "--verdict", "approved"]).exit_code == 1
    assert runner.invoke(cli.app, ["review", question["uid"], fact["uid"], "--verdict", "approved", "--note", "checked p1"]).exit_code == 0
    assert runner.invoke(cli.app, ["golden", "--track", "templates", "--templates", "nosuch"]).exit_code == 1
    assert runner.invoke(cli.app, ["golden", "--track", "general", "--templates", "animal_care"]).exit_code == 1
    assert runner.invoke(cli.app, ["golden", "--track", "templates", "--approved-only"]).exit_code == 0
    approved = [p for p in export.golden_sets() if p != first]
    assert len(approved) == 1 and first.read_text() == json.dumps(golden, indent=1, ensure_ascii=False)  # a new file; the old one untouched
    kept = json.loads(approved[0].read_text())
    assert kept["golden"]["approved_only"] and kept["questions"][0]["verdict"] == "approved" and kept["questions"][0]["note"] == "checked p1"
    assert kept["golden"]["counts"]["verdicts"] == {"approved": 2} and kept["golden"]["question_set"] == golden["golden"]["question_set"]
    assert kept["golden"]["review"] == {"sample": [question["uid"]], "size": 1, "reviewed": 1, "errors": 0, "error_rate": 0.0,
                                        "interval": [0.0, round(wilson(0, 1)[1], 3)]}
    assert runner.invoke(cli.app, ["golden", "--track", "templates", "--approved-only"]).exit_code == 0  # unchanged: reused
    assert len(export.golden_sets()) == 2
    reviews = json.loads((config.DATA_DIR / "reviews.json").read_text())
    assert reviews[question["uid"]]["text"] == question["question"] and reviews[fact["uid"]]["kind"] == "fact"
    assert reviews[question["uid"]]["id"] == question["question_id"]  # so a later version at that id can show it
    assert runner.invoke(cli.app, ["review", question["uid"], "--verdict", "clear"]).exit_code == 0
    assert question["uid"] not in json.loads((config.DATA_DIR / "reviews.json").read_text())

    assert runner.invoke(cli.app, ["review", question["uid"], "--verdict", "wrong"]).exit_code == 0
    assert runner.invoke(cli.app, ["golden", "--track", "templates", "--sample", "2"]).exit_code == 1  # the set holds 1 question
    assert runner.invoke(cli.app, ["golden", "--track", "templates", "--sample", "1"]).exit_code == 0
    (drawn,) = [json.loads(p.read_text())["golden"] for p in export.golden_sets() if "_sample1_" in p.name]
    assert drawn["sample"] == {"size": 1, "seed": 0, "of": 1, "stratified_by": "PDF, type and split"}
    assert drawn["review"]["error_rate"] == 1.0 and drawn["id"] not in (golden["golden"]["id"], kept["golden"]["id"])

    assert runner.invoke(cli.app, ["quality", "--name", "templates-only"]).exit_code == 0  # a track that fails its checks is left out
    (path,) = (config.DATA_DIR / "quality").glob("*-templates-only.json")
    measured = json.loads(path.read_text())
    assert list(measured["tracks"]) == ["templates"] and measured["left_out"] == {"general": "facts: facts.jsonl exists"}
    assert measured["tracks"]["templates"][-1] == {"stage": "review", "metric": "sample questions people found wrong or needing a fix",
                                                       "k": 1, "n": 1, "of": "reviewed sample questions", "value": 1.0,
                                                       "interval": [round(wilson(1, 1)[0], 4), 1.0], "better": "lower"}


def test_a_sample_is_stratified_in_proportion_and_the_same_for_the_same_seed():
    sizes = {"a": 120, "b": 60, "c": 20}  # several large PDFs: each keeps its share
    file_of = {f"{p}-{s:02d}": f"{p}.pdf" for p in sizes for s in range(1, 11)}
    questions = [{"uid": f"u{p}{i:03d}", "question_id": f"{p}-{i % 10 + 1:02d}:q{i}", "type": ("direct", "keyword")[i % 2],
                  "evidence": [{"segment_id": f"{p}-{i % 10 + 1:02d}"}]} for p, n in sizes.items() for i in range(n)]
    order = export.sample_order(questions, file_of)
    assert sorted(q["uid"] for q in order) == sorted(q["uid"] for q in questions)
    assert [q["uid"] for q in order] == [q["uid"] for q in export.sample_order(questions[::-1], file_of)]  # input order doesn't matter
    assert order != export.sample_order(questions, file_of, seed=1)
    first = Counter(file_of[q["evidence"][0]["segment_id"]] for q in order[:50])
    assert abs(first["a.pdf"] - 30) <= 2 and abs(first["b.pdf"] - 15) <= 2 and abs(first["c.pdf"] - 5) <= 2
    assert abs(Counter(q["type"] for q in order[:50])["direct"] - 25) <= 2


def test_stats_of_an_older_set_leave_out_what_its_header_lacks():
    old = {"name": "golden-qa_general_1pdfs_2026-12-07_abc", "track": "general", "created": "2026-12-07T10:00:00", "workspace": "main",
           "code": "5ecbecf", "models": ["gemma-4-31b-it"], "counts": {"facts": 1, "questions": 1, "answerable": 1, "by_type": {"direct": 1}},
           "generation": {"facts": {"kept": 1}}}
    page = export.stats_page(old)
    assert "**1 questions**" in page and "| direct | 1 |" in page and "- facts.kept: 1" in page and "## Review" not in page
    q = {"uid": "q1", "question_id": "s-01:q01", "type": "direct", "split": "dev", "question": "Q?", "answer": "A", "answerable": True,
         "fact_uids": ["f1"], "claims": ["A claim the set left out."], "verdict": "approved", "note": "",
         "evidence": [{"pdf": "x.pdf", "segment_id": "s-01", "section": "One", "pages": [2, 2], "quote": "A."}]}
    export.write_downloads(config.DATA_DIR / "golden" / "g.json", {"golden": {**old, "counts": old["counts"]}, "questions": [q], "facts": []})
    assert _rows(config.DATA_DIR / "golden" / "g_questions-with-sources.csv")[0]["claims"] == "A claim the set left out."


def test_errors_are_one_line_and_the_lock_stops_a_second_writer(book):
    assert CliRunner().invoke(cli.app, ["segment"]).exit_code == 0
    result = CliRunner().invoke(cli.app, ["facts", "--doc", "nothing-like-this"])
    assert result.exit_code == 1 and "matches no PDF" in result.output and "Traceback" not in result.output
    with cli._writing("facts"):
        result = CliRunner().invoke(cli.app, ["facts"])
    assert result.exit_code == 1 and "another bench command is writing data/" in result.output


def test_a_failing_section_is_left_to_do_and_the_rest_is_saved(book, monkeypatch, capsys):
    seen = []

    def work(segment):
        seen.append(segment["segment_id"])
        if segment["segment_id"] == "b":
            raise ConnectionError("endpoint down at [/v1] [type=json_invalid]")  # brackets must not break the printout

    with pytest.raises(BenchError, match="1 section"):
        facts.run_each([{"segment_id": s} for s in "abc"], work, "facts")
    assert seen == ["a", "b", "c"]
    out = capsys.readouterr().out
    assert "[1/3] a · 0s\n" in out and re.search(r"\[3/3\] c · 0s · ETA 0s\n", out)  # each announced, with the time so far and to go
    with pytest.raises(BenchError, match="in a row"):  # stops instead of trying every section of a long outage
        facts.run_each([{"segment_id": s} for s in "bbbbb"], work, "facts")
    assert seen.count("b") == 1 + config.MAX_FAILURES
    assert [facts.clock(s) for s in (0.4, 45, 725, 11_220)] == ["0s", "45s", "12m 05s", "3h 07m"]


def test_an_answer_that_stays_unreadable_is_recorded_and_retried_on_the_next_run(book, monkeypatch):
    def unreadable_extractor(messages, info):
        if "You write one fact" in (messages[-1].instructions or ""):
            return ModelResponse(parts=[TextPart("no JSON here")])
        return _agents(messages, info)

    monkeypatch.setattr(llm, "model", lambda: FunctionModel(unreadable_extractor))
    assert CliRunner().invoke(cli.app, ["segment"]).exit_code == 0
    result = CliRunner().invoke(cli.app, ["facts"])
    assert result.exit_code == 0, result.output  # the stage carries on: `bench run` isn't blocked
    (row,) = [json.loads(line) for line in facts.FACTS.read_text().splitlines()]
    assert row["failed_calls"] == ["book-01 part 1/1 ▸ figure ▸ colostrum timing"] and row["facts"] == []
    _, ok, detail = all_checks(["facts"])["facts"][0]
    assert ok and "calls that failed (retried on the next run): {'book-01': 1}" in detail

    monkeypatch.setattr(llm, "model", lambda: FunctionModel(_agents))  # the model answers now
    assert CliRunner().invoke(cli.app, ["facts"]).exit_code == 0
    (row,) = [json.loads(line) for line in facts.FACTS.read_text().splitlines()]
    assert row["failed_calls"] == [] and [f["claim"] for f in row["facts"]] == ["Calves should get colostrum within two hours of birth."]
    calls = len(llm.TRACE.read_text().splitlines())
    assert CliRunner().invoke(cli.app, ["facts"]).exit_code == 0 and len(llm.TRACE.read_text().splitlines()) == calls  # current now


def test_the_golden_sets_are_written_before_the_workbook(book, monkeypatch):
    def broken(*args, **kwargs):
        raise MemoryError("the workbook")

    monkeypatch.setattr(export, "run_export", broken)
    result = CliRunner().invoke(cli.app, ["run"])
    assert result.exit_code == 1 and isinstance(result.exception, MemoryError)
    assert len(export.golden_sets()) == 2  # both tracks' sets are safe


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


def test_a_failed_call_or_a_torn_line_in_the_trace_does_not_break_the_export(book, monkeypatch):
    assert CliRunner().invoke(cli.app, ["run"]).exit_code == 0
    failed = {"time": "t", "run": "r", "role": "planner", "label": "x [/v1] [type=json]", "model": "m", "seconds": 90.0, "prompt": "p",
              "error": "ConnectionError: [/]"}
    whole = json.dumps({**failed, "label": "book-01 ▸ figure"}, ensure_ascii=False).encode()
    with llm.TRACE.open("ab") as f:  # runs killed mid-line (one inside '▸'), each followed by a run that appends after it
        f.write(whole + b"\n" + whole[:30] + whole + b"\n" + whole[: whole.index("▸".encode()) + 1] + whole + b"\n" + whole + b"\n")
    result = CliRunner().invoke(cli.app, ["export"])
    assert result.exit_code == 0, result.output
    assert [r for r in export.agent_calls() if r["run"] == "r"] == [
        {"run": "r", "role": "planner", "model": "m", "calls": 2, "cached": 0, "failed": 2, "minutes": 3.0, "input_tokens": 0,
         "output_tokens": 0, "first": "t", "last": "t"}]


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
