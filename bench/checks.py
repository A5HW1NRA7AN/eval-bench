"""Checks on every stage's saved output, without the LLM: `bench check`, and after each stage of `bench run`.

Each check is (name, ok, detail). A failed check means a stage's output is wrong, missing, or out of step
with the stage before it, and the fix is to re-run that stage.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from bench.config import BenchError, question_types
from bench.facts import FACTS, fact_budget
from bench.facts import fingerprint as facts_fingerprint
from bench.orchestrator import fingerprint as template_fingerprint
from bench.orchestrator import material, question_fingerprint, question_units
from bench.pdf import PAGES, pdf_files, read_jsonl
from bench.questions import QUESTIONS, absent_terms, question_rows, vocab
from bench.segments import INGEST, MAX_SECTION_CHARS, SEGMENTS
from bench.templates import categorised, drafts, load_topics, pdf_rows, row_problems, templates
from bench.templates import current_questions as current_template_questions
from bench.templates import inputs as template_inputs
from bench.verify import find, kept_fact_problem, question_problem, reason_group

Check = tuple[str, bool, str]


def _missing(path: Path, stage: str) -> list[Check]:
    return [(f"{path.name} exists", False, f"run `bench {stage}` first")]


def check_segment() -> list[Check]:
    """Pages, TOC parses and segments: every page with text sits in exactly one segment."""
    if not PAGES.exists() or not SEGMENTS.exists():
        return _missing(SEGMENTS, "segment")
    pages, segments = read_jsonl(PAGES), read_jsonl(SEGMENTS)
    by_pdf: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pages:
        by_pdf[p["file_name"]].append(p)
    pdfs = {path.name for path in pdf_files()}
    text = {(p["file_name"], p["page"]): p["text"] for p in pages}
    expected = {(p["file_name"], p["page"]) for p in pages if p["text"].strip() and not p["garbled"]}
    seen = Counter((s["file_name"], span["page"]) for s in segments for span in s["page_spans"])
    twice, lost = [k for k, n in seen.items() if n > 1], sorted(expected - set(seen))
    misplaced = [s["segment_id"] for s in segments for span in s["page_spans"]
                 if s["text"][span["start"] : span["end"]] != text.get((s["file_name"], span["page"]))]  # .get: pages saved since
    used = [s for s in segments if s["use_for_questions"]]
    repeated = sorted(sid for sid, n in Counter(s["segment_id"] for s in segments).items() if n > 1)
    oversized = [s["segment_id"] for s in used if len(s["text"]) > MAX_SECTION_CHARS and s["pages"][0] < s["pages"][1]]
    unread = Counter(p.get("status", "garbled") for p in pages if p.get("status") != "text")
    ingest = {r["file_name"]: r for r in read_jsonl(INGEST, missing_ok=True)}
    cut = Counter(r.get("segmented_by") for r in ingest.values())
    mostly = sorted(name for name, r in ingest.items() if r["status"].get("text", 0) < (r["pages"] - r["status"].get("blank", 0)) / 2)
    gone = Counter(s["left_out"].split(" of ")[0] for s in segments if "left_out" in s)
    return [
        ("every PDF in pdfs/ is extracted", set(by_pdf) == pdfs,
         f"{len(pdfs)} PDFs, {len(pages)} pages; without usable text: "
         + (", ".join(f"{n} {status}" for status, n in unread.most_common()) or "none")),
        ("every page with text is in exactly one segment", not twice and not lost,
         f"{len(segments)} segments, {len(used)} used for questions" + (f"; twice: {twice[:3]}" if twice else "")
         + (f"; in none: {lost[:3]}" if lost else "")),
        ("page positions point at each page's text", not misplaced, ", ".join(sorted(set(misplaced))[:3]) or "ok"),
        ("segment ids are unique", not repeated, ", ".join(repeated[:3]) or "ok"),
        (f"no used segment of two or more pages is longer than {MAX_SECTION_CHARS:,} characters", not oversized,
         ", ".join(oversized[:3]) or "ok"),
        ("the ingest report covers every PDF", set(ingest) == set(by_pdf),
         "cut along: " + ", ".join(f"{way} {n}" for way, n in cut.most_common())
         + ("; left out: " + ", ".join(f"{n} {why}" for why, n in gone.most_common()) if gone else "")
         + (f"; mostly unreadable: {len(mostly)} PDFs ({', '.join(mostly[:3])}{'...' if len(mostly) > 3 else ''})" if mostly else "")),
    ]


def check_facts() -> list[Check]:
    """Facts: every row made from today's inputs, and kept facts still pass the fact rules (models are listed)."""
    if not FACTS.exists():
        return _missing(FACTS, "facts")
    segments = {s["segment_id"]: s for s in read_jsonl(SEGMENTS, missing_ok=True)}
    used = [sid for sid, s in segments.items() if s["use_for_questions"]]
    rows = {r["segment_id"]: r for r in read_jsonl(FACTS)}
    stale = [sid for sid in used if sid not in rows
             or rows[sid].get("fingerprint") != facts_fingerprint(segments[sid], fact_budget(segments[sid], rows[sid]))]
    stale += [sid for sid in rows if sid not in used]  # rows of sections that are gone or no longer used
    failed = {sid: len(r["failed_calls"]) for sid, r in rows.items() if r.get("failed_calls")}
    broken = [f"{f['fact_id']} ({problem})" for sid, r in rows.items() if sid in segments for f in r["facts"]
              if (problem := kept_fact_problem(f, segments[sid]))]
    kept = sum(len(r["facts"]) for r in rows.values())
    flagged = sum(f.get("review", {}).get("verdict") == "flag" for r in rows.values() for f in r["facts"])
    rejected = Counter(reason_group(x["reason"]) for r in rows.values() for x in r["rejected"])
    models = ", ".join(f"{m}: {n} rows" for m, n in Counter(r.get("model") for r in rows.values()).items()) or "no rows"
    return [
        ("every question segment has facts made from today's inputs", not stale,
         f"{len(used) - len([s for s in stale if s in used])} of {len(used)} segments current"
         + (f"; stale or missing: {stale[:3]} (run `bench facts`)" if stale else "")
         + (f"; calls that failed (retried on the next run): {failed}" if failed else "")),
        ("every kept fact still passes the fact rules", not broken,
         f"{kept} facts ({flagged} flagged by the AI reviewer; models {models}); the audit rejected "
         f"{sum(rejected.values())}: {dict(rejected)}" + (f"; failing: {broken[:3]}" if broken else "")),
    ]


def check_questions() -> list[Check]:
    """Questions: valid types, word lists and groups; every group's row made from today's inputs; kept questions still
    pass the audit; evidence in place."""
    try:
        types, lists = question_types(), vocab()
    except BenchError as exc:
        return [("question_types.toml and vocab.toml are valid", False, str(exc))]
    if not QUESTIONS.exists():
        return _missing(QUESTIONS, "questions")
    topics, segments = load_topics(), {s["segment_id"]: s for s in read_jsonl(SEGMENTS, missing_ok=True)}
    members = Counter(pdf for pdfs in topics["groups"].values() for pdf in pdfs)
    bad_groups = sorted(pdf for pdf, n in members.items() if n > 1 or pdf not in {s["file_name"] for s in segments.values()})
    facts_rows = {r["segment_id"]: r for r in read_jsonl(FACTS, missing_ok=True)}
    facts = {f["fact_id"]: f for r in facts_rows.values() for f in r["facts"]}
    corpus = "\n".join(p["text"] for p in read_jsonl(PAGES, missing_ok=True))
    absent, rows = absent_terms(lists, corpus), {r["group"]: r for r in question_rows()}
    expected = {name: question_fingerprint(name, material(segs, facts_rows, lists, absent), types)
                for name, segs in question_units(topics, list(segments.values()))}
    stale = [name for name, fp in expected.items() if rows.get(name, {}).get("fingerprint") != fp]
    stale += [name for name in rows if name not in expected]  # rows of groups that are gone
    failed = {name: len(r["failed_calls"]) for name, r in rows.items() if r["failed_calls"]}
    failing, moved = [], []
    questions = [q for r in rows.values() for q in r["questions"]]
    for q in questions:
        if q["type"] not in types:
            failing.append(f"{q['question_id']} (type {q['type']} is switched off or not in question_types.toml)")
        elif problem := question_problem(q, facts, types[q["type"]]["rules"], corpus):
            failing.append(f"{q['question_id']} ({problem})")
        if any(find(ev["quote"], segments.get(ev.get("segment_id", ""), {}).get("text", "")[ev["start"] : ev["end"]]) is None
               for ev in q["evidence"]):
            moved.append(q["question_id"])
    counts = Counter(q["type"] for q in questions)
    flagged = sum(q.get("review", {}).get("verdict") == "flag" for q in questions)
    rejected = Counter(reason_group(x["reason"]) for r in rows.values() for x in r["rejected"])
    models = ", ".join(f"{m}: {n} rows" for m, n in Counter(r.get("model") for r in rows.values()).items()) or "no rows"
    return [
        ("question_types.toml and vocab.toml are valid", True, f"{len(types)} active types: {', '.join(types)}; {len(lists)} word lists"),
        ("data/topics.json groups name known PDFs, each in one group at most", not bad_groups,
         ", ".join(bad_groups[:3]) or f"{len(topics['groups'])} groups"),
        ("every group of PDFs has questions made from today's inputs", not stale,
         f"{len(expected) - len([n for n in stale if n in expected])} of {len(expected)} groups current"
         + (f"; stale or missing: {stale[:3]} (run `bench questions`)" if stale else "")
         + (f"; calls that failed (retried on the next run): {failed}" if failed else "")),
        ("every question still passes the audit", not failing,
         f"{len(questions)} questions {dict(counts)}, {flagged} flagged by the AI reviewer; models {models}"
         + (f"; failing: {failing[:3]}" if failing else "")),
        ("every evidence quote is at its recorded position", not moved,
         ", ".join(moved[:3]) or f"the audit rejected {sum(rejected.values())}: {dict(rejected)}"),
    ]


def check_templates() -> list[Check]:
    """Templates: every file in templates/final/ is valid, and the overrides in data/topics.json name known sections and templates."""
    try:
        tmpls = templates()
    except BenchError as exc:
        return [("templates/final/ are valid", False, str(exc))]
    topics = load_topics()
    sections = {s["segment_id"] for s in read_jsonl(SEGMENTS, missing_ok=True)}
    known = set(tmpls) | set(drafts())  # a switch may name a draft (e.g. one switched off while under review)
    bad = [f"{sid}: {names}" for sid, names in topics["sections"].items() if sid not in sections or set(names) - set(tmpls)]
    bad += [key for key in topics["switches"] if key.split(".")[0] not in known
            or ("." in key and key.split(".")[0] in tmpls and key.split(".", 1)[1] not in tmpls[key.split(".")[0]].intents)]
    checks = [("templates/final/ are valid", True, ", ".join(f"{n} ({len(t.intents)} intents)" for n, t in tmpls.items()) or "no templates"),
              ("data/topics.json names known sections, templates and intents", not bad, ", ".join(bad[:3]) or
               f"{len(topics['sections'])} overrides, {len(topics['switches'])} switches")]
    if not SEGMENTS.exists():
        return checks
    tmpls, topics, kinds, corpus = template_inputs()
    rows = {r["file_name"]: r for r in pdf_rows()}
    pdfs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in read_jsonl(SEGMENTS, missing_ok=True):
        if s["use_for_questions"]:
            pdfs[s["file_name"]].append(s)
    stale = [n for n, segs in pdfs.items()
             if n not in rows or rows[n]["fingerprint"] != template_fingerprint(segs, tmpls, topics, kinds, rows[n]["sections"])]
    stale += [n for n in rows if n not in pdfs]  # rows of PDFs that are gone
    failed = {n: len(r["failed_calls"]) for n, r in rows.items() if r["failed_calls"]}
    failing = [p for n, r in rows.items() if n in pdfs
               for p in row_problems(r, {s["segment_id"]: s for s in pdfs[n]}, tmpls, kinds, corpus)]
    by = Counter(c["by"] for c in categorised(list(rows.values())).values() if c["templates"])
    return checks + [
        ("every PDF has template questions made from today's inputs", not stale,
         f"{len(pdfs) - len([n for n in stale if n in pdfs])} of {len(pdfs)} PDFs current; sections with templates, by who "
         f"decided: {dict(by)}" + (f"; stale or missing: {stale[:3]} (run `bench templates run`)" if stale else "")
         + (f"; calls that failed (retried on the next run): {failed}" if failed else "")),
        ("every template fact and question still passes the audit", not failing,
         f"{sum(len(r['facts']) for r in rows.values())} facts, {len(current_template_questions())} questions"
         + (f"; failing: {failing[:3]}" if failing else "")),
    ]


STAGES = {"segment": check_segment, "facts": check_facts, "questions": check_questions, "templates": check_templates}


def all_checks(stages: list[str] | None = None) -> dict[str, list[Check]]:
    return {name: STAGES[name]() for name in stages or STAGES}


def print_checks(stages: list[str] | None = None) -> bool:
    """Print each stage's checks; True if all pass."""
    ok = True
    for stage, checks in all_checks(stages).items():
        print(f"{stage}")
        for name, passed, detail in checks:
            print(f"  {'✓' if passed else '✗'} {name}: {detail}")
            ok &= passed
    return ok
