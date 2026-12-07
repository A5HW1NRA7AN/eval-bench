"""`bench export`: every stage's output as one Excel workbook (data/bench.xlsx), a sheet per table. `bench golden`: one
track's golden set (facts and questions, never mixing the general and template tracks) to hand over, in data/golden/.
`bench review`: your verdicts on facts and questions (data/reviews.json), carried into golden sets.

Sheets that need a stage not run yet are left out. Each sheet has a frozen header, filters and wrapped text.
"""

from __future__ import annotations

import csv
import fcntl
import io
import json
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill

from bench import config
from bench.checks import all_checks
from bench.config import DATA_DIR, BenchError
from bench.evaluate import KS, RESULTS, _git, by_method, split_of, summary, test_set_id
from bench.facts import FACTS
from bench.llm import TRACE
from bench.orchestrator import generation_stats, question_stats
from bench.pdf import PAGES, read_jsonl, write_text
from bench.questions import question_rows
from bench.segments import SEGMENTS
from bench.templates import current_questions, pdf_rows, templates
from bench.testbed import CHUNKS
from bench.verify import reason_group, uid

WORKBOOK = DATA_DIR / "bench.xlsx"
CELL_LIMIT = 32_000  # Excel holds at most 32,767 characters in a cell
WIDE = 60  # width of text columns; others fit their content
HEADER = PatternFill("solid", fgColor="DDE4EE")
BAD = PatternFill("solid", fgColor="F8D7DA")


def _cell(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        value = json.dumps(value, ensure_ascii=False)
    return ILLEGAL_CHARACTERS_RE.sub("", value[:CELL_LIMIT]) if isinstance(value, str) else value  # PDFs hold control characters


def _sheet(book: Workbook, title: str, rows: list[dict[str, Any]], bad: Callable[[dict], bool] | None = None) -> None:
    """One sheet from a list of dicts; rows for which `bad` is true are shaded red."""
    if not rows:
        return
    ws = book.create_sheet(title)
    head = list(rows[0])
    ws.append(head)
    for row in rows:
        ws.append([_cell(row.get(k)) for k in head])
        for cell in ws[ws.max_row]:
            if isinstance(cell.value, float):
                cell.number_format = "0.00"
            if bad and bad(row):
                cell.fill = BAD
    for cell in ws[1]:
        cell.font, cell.fill = Font(bold=True), HEADER
    for col, name in zip(ws.columns, head):
        longest = max(len(str(c.value or "")) for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(max(len(name), longest) + 2, WIDE)
        if longest > WIDE:
            for c in col[1:]:
                c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes, ws.auto_filter.ref = "B2", ws.dimensions


def flags(items: Any) -> int:
    """How many items carry an AI reviewer flag (an AI verdict; the regex audit decided they're kept)."""
    return sum(item.get("review", {}).get("verdict") == "flag" for item in items)


def home(q: dict[str, Any]) -> str | None:
    """A general question's section: its own, or its first fact's for a multi-hop question."""
    return q.get("segment_id") or (q["fact_ids"][0].rsplit(":", 1)[0] if q["fact_ids"] else None)


def run_export() -> Path:
    segments, facts, questions, topical = read_jsonl(SEGMENTS, missing_ok=True), read_jsonl(FACTS, missing_ok=True), question_rows(), pdf_rows()
    results, trace = read_jsonl(RESULTS, missing_ok=True), read_jsonl(TRACE, missing_ok=True)
    chunks = {c["chunk_id"]: c for c in read_jsonl(CHUNKS, missing_ok=True)}
    facts_by = {r["segment_id"]: r for r in facts}
    kept_in, rejected_in = (Counter(home(q) for r in questions for q in r[field]) for field in ("questions", "rejected"))
    scored = {r["uid"]: r for r in results}  # by content id, so stale results don't match
    reviews = load_reviews()
    verdict = lambda item: reviews.get(item.get("uid", ""), {}).get("verdict")  # a person's review, if any
    templated = [r for r in results if "template" in r and r.get("answerable", True)]
    answerable = [r for r in results if r.get("answerable", True) and "template" not in r]

    def missed(r: dict[str, Any]) -> bool:  # an answerable question whose evidence wasn't in the top 10: shaded red
        return bool(r.get("answerable", True) and r.get("hit@10") == 0)

    def passage(cid: str) -> str:
        c = chunks.get(cid)
        return f"{c['file_name']} p{c['pages'][0]}: {' '.join(c['text'].split())[:300]}" if c else cid

    book = Workbook()
    book.remove(book.active)
    _sheet(book, "Overview", [
        {"stage": "pages", "rows": len(read_jsonl(PAGES, missing_ok=True)), "detail": "cleaned PDF pages"},
        {"stage": "segments", "rows": len(segments), "detail": f"{sum(s['use_for_questions'] for s in segments)} used for questions"},
        {"stage": "facts", "rows": sum(len(r["facts"]) for r in facts),
         "detail": f"{sum(len(r['rejected']) for r in facts)} rejected by the regex audit; "
                   f"{flags(f for r in facts for f in r['facts'])} kept with an AI reviewer flag"},
        {"stage": "questions", "rows": sum(len(r["questions"]) for r in questions),
         "detail": f"{sum(len(r['rejected']) for r in questions)} rejected by the regex audit; "
                   f"{flags(q for r in questions for q in r['questions'])} kept with an AI reviewer flag; "
                   f"test set {test_set_id([q for r in questions for q in r['questions']])}"},
        {"stage": "test bed", "rows": len(chunks), "detail": "chunks in Qdrant"},
        {"stage": "evaluate", "rows": len(results),
         "detail": ", ".join(f"{m} {v:.2f}" for m, v in summary(answerable, "type")[0].items() if m.startswith(("hit", "rr")))
         + f" (general); {sum(not r.get('answerable', True) for r in results)} unanswerable; {len(templated)} template"
         if answerable else "not run"},
        {"stage": "agent calls", "rows": len(trace), "detail": f"{sum(t['seconds'] for t in trace) / 60:.1f} min in data/trace.jsonl"},
    ])
    _sheet(book, "Segments", [
        {"segment_id": s["segment_id"], "title": s["title"], "pdf": s["file_name"], "pages": f"{s['pages'][0]}-{s['pages'][-1]}" if s["pages"] else "",
         "used_for_questions": s["use_for_questions"], "chars": len(s["text"]),
         "facts": len(facts_by.get(s["segment_id"], {}).get("facts", [])),
         "facts_rejected": len(facts_by.get(s["segment_id"], {}).get("rejected", [])),
         "questions": kept_in[s["segment_id"]], "questions_rejected": rejected_in[s["segment_id"]]} for s in segments])
    _sheet(book, "Facts", [{"fact_id": f["fact_id"], "size": f.get("size"), "claim": f["claim"], "quote": f["quote"],
                            "pages": f"{f['pages'][0]}-{f['pages'][-1]}", "chars": len(f["quote"]), "topic": f.get("topic"),
                            "ai_review": f.get("review", {}).get("verdict"), "claim_before_review": f.get("review", {}).get("original"),
                            "ai_review_reason": f.get("review", {}).get("reason"), "verdict": verdict(f), "model": r.get("model"),
                            "version": r["version"]}
                           for r in facts for f in r["facts"]])
    _sheet(book, "Rejected facts", [{"segment_id": r["segment_id"], "reason": f["reason"], "claim": f["claim"], "quote": f.get("quote"),
                                     "sentences": f"{f['first']}–{f['last']}" if "first" in f else None, "topic": f.get("topic")}
                                    for r in facts for f in r["rejected"]])
    _sheet(book, "Questions", [
        {"question_id": q["question_id"], "uid": q.get("uid"), "type": q["type"], "question": q["question"],
         "answer": q.get("answer"), "absent_term": q.get("absent_term") or None, "item": q.get("item"),
         "repaired_from": q.get("original"), "repair_of": q.get("repair_of"),
         "ai_review": q.get("review", {}).get("verdict"), "ai_review_reason": q.get("review", {}).get("reason"),
         "question_before_review": q.get("review", {}).get("original"), "verdict": verdict(q),
         "fact_ids": ", ".join(q["fact_ids"]), "evidence": "\n---\n".join(ev["quote"] for ev in q["evidence"]),
         "first_rank": scored.get(q["uid"], {}).get("first_rank"),
         **{f"hit@{k}": scored.get(q["uid"], {}).get(f"hit@{k}") for k in KS}}
        for r in questions for q in r["questions"]], bad=lambda row: missed(scored.get(row["uid"], {})))
    _sheet(book, "Rejected questions", [{"group": r["group"], "segment_id": home(q), "item": q.get("item"), "reason": q["reason"],
                                         "type": q["type"], "question": q["question"], "answer": q.get("answer"),
                                         "fact_ids": ", ".join(q["fact_ids"]), "repair_of": q.get("repair_of")}
                                        for r in questions for q in r["rejected"]])
    _sheet(book, "Question plan", [  # every item the plan gave, and what became of it; invalid ones with why
        *({"group": r["group"], "item": it["id"], "type": it["type"], "fact_ids": ", ".join(it["fact_ids"]),
           "absent_term": it["absent_term"] or None, "replaces": it["replaces"] or None, "brief": it["brief"] or None,
           "planned_by": it["by"], "outcome": it.get("outcome")} for r in questions for it in r["plan"]["items"]),
        *({"group": r["group"], "item": None, "type": x["type"], "fact_ids": x["ref"], "absent_term": None, "replaces": None,
           "brief": None, "planned_by": "orchestrator", "outcome": f"not planned: {x['why']}"}
          for r in questions for x in r["plan"]["invalid"])])
    if topical:
        _sheet(book, "Plan", [  # every entry a reader gave, and what became of it
            {"pdf": r["file_name"], "entry": e["id"], "section": e["segment_id"], "template": e["template"], "intent": e["intent"],
             "reader_subject": e["subject"], "detail": e["detail"], "paragraphs": ", ".join(e["paragraphs"]),
             "dropped_by_code": e.get("dropped"), "picked_by": (e.get("pick") or {}).get("by"),
             "subject": (e.get("pick") or {}).get("subject"), "brief": (e.get("pick") or {}).get("brief"),
             "fact": next((f["fact_id"] for f in r["facts"] if f["entry"] == e["id"]), None)
             or next((f["reason"] for f in r["rejected_facts"] if f.get("entry") == e["id"]), None),
             "questions": ", ".join(q["question_id"] for q in r["questions"]
                                    for f in r["facts"] if f["entry"] == e["id"] and f["fact_id"] in q["fact_ids"])}
            for r in topical for e in r["entries"]])
        _sheet(book, "Template facts", [{"fact_id": f["fact_id"], "template": f["template"], "intent": f["intent"],
                                         "subject": f["subject"], "entry": f.get("entry"), "brief": f.get("brief"), "claim": f["claim"],
                                         "header": f.get("header"), "quote": f["quote"], "pages": f"{f['pages'][0]}-{f['pages'][-1]}",
                                         "ai_review": f.get("review", {}).get("verdict"), "ai_review_reason": f.get("review", {}).get("reason"),
                                         "verdict": verdict(f)}
                                        for r in topical for f in r["facts"]])
        _sheet(book, "Template questions", [
            {"question_id": q["question_id"], "uid": q["uid"], "template": q["template"], "intent": q["intent"], "subject": q["subject"],
             "type": q["type"], "question": q["question"], "answer": q.get("answer"), "repaired_from": q.get("original"),
             "repair_of": q.get("repair_of"), "ai_review": q.get("review", {}).get("verdict"),
             "ai_review_reason": q.get("review", {}).get("reason"), "verdict": verdict(q),
             "evidence": "\n---\n".join(ev["quote"] for ev in q["evidence"]), "first_rank": scored.get(q["uid"], {}).get("first_rank"), **{f"hit@{k}": scored.get(q["uid"], {}).get(f"hit@{k}") for k in KS}}
            for r in topical for q in r["questions"]], bad=lambda row: missed(scored.get(row["uid"], {})))
        _sheet(book, "Rejected template items", [{"segment_id": x["segment_id"], "stage": stage, "reason": x["reason"],
                                                  "intent": x.get("intent"), "text": x.get("question") or x.get("claim"),
                                                  "repair_of": x.get("repair_of"), "quote": x.get("quote")}
                                                 for r in topical for stage, items in (("fact", r["rejected_facts"]), ("question", r["rejected"]))
                                                 for x in items])
    _sheet(book, "Results", [
        {"question_id": r["question_id"], "type": r["type"], "intent": r.get("intent"), "question": r["question"],
         "answerable": r.get("answerable", True),
         "first_rank": r.get("first_rank"), **{f"hit@{k}": r.get(f"hit@{k}") for k in KS}, "rr": r.get("rr"),
         "all_facts@10": r.get("all_facts@10"), "top_score": r["top_score"] if r.get("ranked") else None,
         "expected": "\n---\n".join(r["expected"]),
         **{f"top{n}": f"{score:.3f} {passage(cid)}" for n, (cid, score) in enumerate(r["ranked"][:3], start=1)}}
        for r in results], bad=missed)
    if answerable:
        _sheet(book, "Metrics by type", summary(answerable, "type"))
        if all("baselines" in r for r in answerable):
            _sheet(book, "Metrics by method", by_method(answerable))
        _sheet(book, "Metrics by PDF", summary(answerable, "document"))
    if templated:
        _sheet(book, "Metrics by intent", summary(templated, "intent"))
    rejects = Counter((stage, reason_group(item["reason"])) for stage, rows, field in
                      (("facts", facts, "rejected"), ("questions", questions, "rejected"),
                       ("template facts", topical, "rejected_facts"), ("template questions", topical, "rejected"))
                      for r in rows for item in r[field])
    repairs = Counter((stage, reason_group(q["repair_of"]), passed) for stage, rows in (("questions", questions), ("template questions", topical))
                      for r in rows for items, passed in ((r["questions"], True), (r["rejected"], False)) for q in items if q.get("repair_of"))
    keys = dict.fromkeys([key for key, _ in rejects.most_common()] + [(stage, rule) for stage, rule, _ in repairs])
    _sheet(book, "Audit reasons", [  # rejections by rule; for questions, also the repairs each rule set off
        {"stage": s, "reason": reason, "count": rejects.get((s, reason), 0),
         "repairs_tried": repairs[(s, reason, True)] + repairs[(s, reason, False)] if "questions" in s else None,
         "repairs_passed": repairs[(s, reason, True)] if "questions" in s else None} for s, reason in keys])
    _sheet(book, "Checks", [{"stage": stage, "check": name, "ok": ok, "detail": detail}
                            for stage, checks in all_checks().items() for name, ok, detail in checks], bad=lambda row: not row["ok"])
    _sheet(book, "Agent calls", [{"time": t["time"], "run": t.get("run"), "role": t["role"], "label": t["label"],
                                  "model": t["model"], "seconds": t["seconds"], "input_tokens": t.get("input_tokens"),
                                  "output_tokens": t.get("output_tokens"), "error": t.get("error"), "output": t.get("output"),
                                  "prompt": t["prompt"]} for t in trace], bad=lambda row: bool(row["error"]))
    book.save(WORKBOOK)
    print(f"wrote {WORKBOOK}: {', '.join(book.sheetnames)}")
    return WORKBOOK


GOLDEN = DATA_DIR / "golden"
REVIEWS = DATA_DIR / "reviews.json"
TRACKS = ("general", "templates")
VERDICTS = ("approved", "wrong", "needs-fix")
FORMULA_START = ("=", "+", "-", "@", "\t", "\r")  # a spreadsheet would run such a cell as a formula
NOTE = ("facts: verified statements; each quote is the PDF's own text, cut by code (start and end are character positions in "
        "the section text). questions: each answer is copied from its facts' quotes, and evidence gives the passage. uid stays "
        "the same across runs while the content does. split: dev or held-out (whole sections are held out): tune a search "
        "system on dev and report held-out. ai_review: the AI reviewer's flag, advice only. verdict: a person's review "
        "(approved, wrong, needs-fix or unreviewed).")
COLUMNS = ["kind", "uid", "id", "pdf", "pages", "type", "split", "template", "intent", "subject", "question", "answer", "absent_term",
           "answerable", "claim", "quote", "fact_uids", "ai_review", "verdict", "note"]


@contextmanager
def _reviewing() -> Iterator[None]:
    """One verdict at a time. Its own lock, not the data lock: no stage writes reviews, so you can review during a run."""
    REVIEWS.parent.mkdir(parents=True, exist_ok=True)
    with REVIEWS.with_name(".reviews.lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def load_reviews() -> dict[str, dict[str, Any]]:
    """Your verdicts by content id: {uid: {kind, text, verdict, note, at}}. A verdict on content that later changed stays
    here, readable by its text, but no longer matches a current item."""
    return json.loads(REVIEWS.read_text()) if REVIEWS.exists() else {}


def reviewable() -> dict[str, dict[str, str]]:
    """Every current fact and question of both tracks, by content id: what a verdict may name."""
    out = {}
    for facts, questions in (([f for r in read_jsonl(FACTS, missing_ok=True) for f in r["facts"]], [q for r in question_rows() for q in r["questions"]]),
                             ([f for r in pdf_rows() for f in r["facts"]], [q for r in pdf_rows() for q in r["questions"]])):
        out |= {f["uid"]: {"kind": "fact", "text": f["claim"]} for f in facts}
        out |= {q["uid"]: {"kind": "question", "text": q["question"]} for q in questions}
    return out


def review(uids: list[str], verdict: str, note: str = "") -> None:
    """Record a person's verdict (approved, wrong or needs-fix) on facts or questions by uid, or clear it. Verdicts never
    change what is generated: the regex audit decides that. They are carried into golden files, which can keep approved items only."""
    if verdict not in (*VERDICTS, "clear"):
        raise BenchError(f"verdict must be one of {', '.join(VERDICTS)} or clear")
    known = reviewable()
    with _reviewing():
        saved = load_reviews()
        unknown = [u for u in uids if u not in known and not (verdict == "clear" and u in saved)]
        if unknown:
            raise BenchError(f"no current fact or question has uid {', '.join(unknown)}")
        for u in uids:
            if verdict == "clear":
                saved.pop(u, None)
            else:
                saved[u] = {**known[u], "verdict": verdict, "note": note, "at": datetime.now().isoformat(timespec="seconds")}
        write_text(REVIEWS, json.dumps(saved, indent=1, ensure_ascii=False))
    print(f"{verdict}: {len(uids)} item(s); {len(saved)} verdicts in {REVIEWS.name}")


def _track(track: str, names: list[str]) -> tuple[list[dict], list[dict], list[str], dict[str, Any], list[str]]:
    """(facts, questions, templates, generation numbers, models) of one track; for templates, only the named templates
    (all of them if none are named) and their switched-on intents."""
    if track == "general":
        fact_rows, rows = read_jsonl(FACTS, missing_ok=True), question_rows()
        facts = [{**f, "segment_id": r["segment_id"]} for r in fact_rows for f in r["facts"]]
        generation = {"facts": {"kept": len(facts), "rejected": dict(Counter(reason_group(x["reason"]) for r in fact_rows for x in r["rejected"])),
                                "ai_flags": flags(facts)}, **question_stats(rows)}
        return facts, [q for r in rows for q in r["questions"]], [], generation, sorted({r["model"] for r in fact_rows + rows})
    known = templates()
    if unknown := sorted(set(names) - set(known)):
        raise BenchError(f"no template named {', '.join(unknown)} (see `bench templates list`)")
    chosen = sorted(names or {f["template"] for f in current_questions("facts")})
    facts = [f for f in current_questions("facts") if f["template"] in chosen]
    questions = [q for q in current_questions() if q["template"] in chosen]
    rows = pdf_rows()
    return facts, questions, chosen, {"scope": "the whole template stage, every template", **generation_stats(rows)}, sorted({r["model"] for r in rows})


def golden(track: str, names: list[str] | None = None, approved_only: bool = False) -> tuple[Path, Path]:
    """The golden set of one track, never mixed: its facts and questions with their evidence, verdicts and a header,
    in data/golden/golden-qa_<general|templates-a+b>_<n>pdfs_<date>_<id>.json and .csv. The id covers the content and
    verdicts: an unchanged set reuses its files, and a changed one gets new files, so nothing is overwritten."""
    if track not in TRACKS:
        raise BenchError(f"track must be {' or '.join(TRACKS)}")
    stages = ["segment", "facts", "questions"] if track == "general" else ["segment", "templates"]
    failed = [f"{stage}: {name}" for stage, checks in all_checks(stages).items() for name, ok, _ in checks if not ok]
    if failed:
        raise BenchError(f"the {track} track fails {len(failed)} check(s), e.g. {failed[0]}: run `bench check` and fix them first")
    facts, questions, chosen, generation, models = _track(track, names or [])
    if not questions:
        raise BenchError(f"the {track} track has no verified questions yet")
    verdicts = load_reviews()
    segments = {s["segment_id"]: s for s in read_jsonl(SEGMENTS, missing_ok=True)}
    doc_ids = {p["file_name"]: p["doc_id"] for p in read_jsonl(PAGES, missing_ok=True)}
    uid_of = {f["fact_id"]: f["uid"] for f in facts}

    def judged(item: dict[str, Any]) -> dict[str, Any]:
        v = verdicts.get(item["uid"], {})
        return {"ai_review": item.get("review", {}).get("verdict"), "verdict": v.get("verdict", "unreviewed"), "note": v.get("note", "")}

    fact_items = list({f["uid"]: {
        "uid": f["uid"], "fact_id": f["fact_id"], "pdf": segments[f["segment_id"]]["file_name"], "segment_id": f["segment_id"],
        "section": segments[f["segment_id"]]["title"], "pages": f["pages"], "kind": f["kind"],
        **({"template": f["template"], "intent": f["intent"], "subject": f["subject"]} if track == "templates" else {"topic": f.get("topic")}),
        "claim": f["claim"], "quote": f["quote"], "start": f["start"], "end": f["end"], **judged(f)} for f in facts}.values())
    question_items = list({q["uid"]: {
        "uid": q["uid"], "question_id": q["question_id"], "type": q["type"], "split": split_of(q),
        **({"template": q["template"], "intent": q["intent"], "subject": q["subject"]} if track == "templates" else {}),
        "question": q["question"], "answer": q.get("answer") or None, "absent_term": q.get("absent_term") or None,
        "answerable": bool(q["evidence"]), "fact_uids": [uid_of.get(i, i) for i in q["fact_ids"]],
        "evidence": [{"pdf": segments[ev["segment_id"]]["file_name"], "segment_id": ev["segment_id"], "pages": ev["pages"],
                      "quote": ev["quote"], "start": ev["start"], "end": ev["end"]} for ev in q["evidence"]],
        **judged(q)} for q in questions}.values())
    if approved_only:
        fact_items = [f for f in fact_items if f["verdict"] == "approved"]
        question_items = [q for q in question_items if q["verdict"] == "approved"]
        if not question_items:
            raise BenchError("no approved questions in this track yet: review them first (`bench review`)")
    gid = uid(track, chosen, approved_only, [(f["uid"], f["verdict"], f["note"]) for f in fact_items],
              [(q["uid"], q["verdict"], q["note"]) for q in question_items])
    if done := sorted(GOLDEN.glob(f"golden-qa_*_{gid}.json")):
        print(f"unchanged since {done[0].name}")
        return done[0], done[0].with_suffix(".csv")
    pdfs = sorted({f["pdf"] for f in fact_items} | {ev["pdf"] for q in question_items for ev in q["evidence"]})
    name = f"golden-qa_{'general' if track == 'general' else 'templates-' + '+'.join(chosen)}_{len(pdfs)}pdfs_{date.today().isoformat()}_{gid}"
    header = {
        "id": gid, "name": name, "track": track, "templates": chosen or None, "approved_only": approved_only,
        "created": datetime.now().isoformat(timespec="seconds"), "workspace": config.WORKSPACE or "main", "code": _git(), "models": models,
        "pdfs": [{"file_name": n, "doc_id": doc_ids.get(n)} for n in pdfs], "question_set": test_set_id(question_items),
        "counts": {"facts": len(fact_items), "questions": len(question_items), "answerable": sum(q["answerable"] for q in question_items),
                   "by_type": dict(Counter(q["type"] for q in question_items)), "by_split": dict(Counter(q["split"] for q in question_items)),
                   **({"by_intent": dict(Counter(f"{q['template']}.{q['intent']}" for q in question_items))} if track == "templates" else {}),
                   "verdicts": dict(Counter(x["verdict"] for x in fact_items + question_items))},
        "generation": generation, "note": NOTE}
    json_path, csv_path = GOLDEN / f"{name}.json", GOLDEN / f"{name}.csv"
    write_text(json_path, json.dumps({"golden": header, "facts": fact_items, "questions": question_items}, indent=1, ensure_ascii=False))
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(COLUMNS)
    for f in fact_items:
        flat = {**f, "kind": "fact", "id": f["fact_id"], "pages": _pages([f["pages"]])}
        writer.writerow([_safe(flat.get(c)) for c in COLUMNS])
    for q in question_items:
        flat = {**q, "kind": "question", "id": q["question_id"], "pdf": "; ".join(sorted({ev["pdf"] for ev in q["evidence"]})),
                "pages": _pages([ev["pages"] for ev in q["evidence"]]), "quote": "\n---\n".join(ev["quote"] for ev in q["evidence"]),
                "fact_uids": ", ".join(q["fact_uids"])}
        writer.writerow([_safe(flat.get(c)) for c in COLUMNS])
    write_text(csv_path, buffer.getvalue())
    print(f"wrote {json_path.name} and .csv: {len(fact_items)} facts, {len(question_items)} questions"
          + (f" (templates {', '.join(chosen)})" if chosen else ""))
    return json_path, csv_path


def _pages(spans: list[list[int]]) -> str:
    return "; ".join(f"{p[0]}-{p[-1]}" if p[0] != p[-1] else str(p[0]) for p in spans if p)


def _safe(value: Any) -> str:
    text = "" if value is None else str(value)
    return "'" + text if text.startswith(FORMULA_START) else text
