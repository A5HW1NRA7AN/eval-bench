"""`bench export`: every stage's output as one Excel workbook (data/bench.xlsx), a sheet per table. `bench golden`: one
track's golden set (facts and questions, never mixing the general and template tracks) to hand over, in data/golden/.
`bench review`: your verdicts on facts and questions (data/reviews.json), carried into golden sets.

Sheets that need a stage not run yet are left out. Each sheet has a frozen header, filters and wrapped text.
"""

from __future__ import annotations

import csv
import fcntl
import hashlib
import io
import json
from collections import Counter, defaultdict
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
from bench.evaluate import _git, _table, split_of, test_set_id, wilson
from bench.facts import FACTS
from bench.llm import TRACE
from bench.orchestrator import generation_stats, question_stats
from bench.pdf import PAGES, read_jsonl, write_text
from bench.quality import METRICS, table
from bench.questions import VOCAB, question_rows
from bench.segments import INGEST, SEGMENTS
from bench.templates import TEMPLATES_DIR, TOPICS, current_questions, pdf_rows, templates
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


def agent_calls() -> list[dict[str, Any]]:
    """data/trace.jsonl summed per run, role and model. Read a line at a time: it keeps every prompt and answer, so a long
    run's trace is too big to load whole. A line cut short when a run was killed is skipped."""
    if not TRACE.exists():
        return []
    rows: dict[tuple[Any, str, str], dict[str, Any]] = {}
    with TRACE.open("rb") as f:
        for line in f:
            try:
                t = json.loads(line)
            except ValueError:  # UnicodeDecodeError too: the cut can fall inside a character
                continue
            r = rows.setdefault((t.get("run"), t["role"], t["model"]), {
                "run": t.get("run"), "role": t["role"], "model": t["model"], "calls": 0, "cached": 0, "failed": 0, "minutes": 0.0,
                "input_tokens": 0, "output_tokens": 0, "first": t["time"], "last": t["time"]})
            r["calls"] += 1
            r["cached"] += "cached" in t
            r["failed"] += "error" in t
            r["minutes"] += t["seconds"] / 60
            r["input_tokens"] += t.get("input_tokens") or 0
            r["output_tokens"] += t.get("output_tokens") or 0
            r["last"] = t["time"]
    return [{**r, "minutes": round(r["minutes"], 2)} for r in rows.values()]


def run_export() -> Path:
    segments, facts, questions, topical = read_jsonl(SEGMENTS, missing_ok=True), read_jsonl(FACTS, missing_ok=True), question_rows(), pdf_rows()
    calls = agent_calls()
    facts_by = {r["segment_id"]: r for r in facts}
    kept_in, rejected_in = (Counter(home(q) for r in questions for q in r[field]) for field in ("questions", "rejected"))
    reviews = load_reviews()
    verdict = lambda item: reviews.get(item.get("uid", ""), {}).get("verdict")  # a person's review, if any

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
        {"stage": "agent calls", "rows": sum(r["calls"] for r in calls),
         "detail": f"{sum(r['minutes'] for r in calls):.1f} min; each call with its prompt and answer is in data/trace.jsonl"},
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
         "fact_ids": ", ".join(q["fact_ids"]), "evidence": "\n---\n".join(ev["quote"] for ev in q["evidence"])}
        for r in questions for q in r["questions"]])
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
             "evidence": "\n---\n".join(ev["quote"] for ev in q["evidence"])}
            for r in topical for q in r["questions"]])
        _sheet(book, "Rejected template items", [{"segment_id": x["segment_id"], "stage": stage, "reason": x["reason"],
                                                  "intent": x.get("intent"), "text": x.get("question") or x.get("claim"),
                                                  "repair_of": x.get("repair_of"), "quote": x.get("quote")}
                                                 for r in topical for stage, items in (("fact", r["rejected_facts"]), ("question", r["rejected"]))
                                                 for x in items])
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
    _sheet(book, "Agent calls", calls, bad=lambda row: bool(row["failed"]))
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
REVIEW_SAMPLE = 150  # questions per track that people review to measure its error rate
DOWNLOADS = ("questions.csv", "questions-with-sources.csv", "facts.csv", "stats.md", "stats.json")  # beside <name>.json
QUESTION_COLUMNS = ["uid", "question", "answer", "type", "split", "answerable"]
SOURCE_COLUMNS = ["uid", "question_id", "type", "split", "template", "intent", "subject", "question", "answer", "absent_term",
                  "answerable", "fact_uids", "claims", "pdf", "pages", "section", "quote", "ai_review", "verdict", "note"]
FACT_COLUMNS = ["uid", "fact_id", "pdf", "pages", "section", "template", "intent", "subject", "topic", "kind", "claim", "quote",
                "ai_review", "verdict", "note"]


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
    """Your verdicts by content id: {uid: {kind, id, text, verdict, note, at}}. A verdict on content that later changed
    stays here, readable by its text and id (the UI shows it beside the item now at that id), but no longer matches."""
    return json.loads(REVIEWS.read_text()) if REVIEWS.exists() else {}


def reviewable() -> dict[str, dict[str, str]]:
    """Every current fact and question of both tracks, by content id: what a verdict may name."""
    out = {}
    for facts, questions in (([f for r in read_jsonl(FACTS, missing_ok=True) for f in r["facts"]], [q for r in question_rows() for q in r["questions"]]),
                             ([f for r in pdf_rows() for f in r["facts"]], [q for r in pdf_rows() for q in r["questions"]])):
        out |= {f["uid"]: {"kind": "fact", "id": f["fact_id"], "text": f["claim"]} for f in facts}
        out |= {q["uid"]: {"kind": "question", "id": q["question_id"], "text": q["question"]} for q in questions}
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
                                "ai_flags": flags(facts), "failed_calls": sum(len(r.get("failed_calls", [])) for r in fact_rows)},
                      **question_stats(rows)}
        return facts, [q for r in rows for q in r["questions"]], [], generation, sorted({r["model"] for r in fact_rows + rows})
    known = templates()
    if unknown := sorted(set(names) - set(known)):
        raise BenchError(f"no template named {', '.join(unknown)} (see `bench templates list`)")
    chosen = sorted(names or {f["template"] for f in current_questions("facts")})
    facts = [f for f in current_questions("facts") if f["template"] in chosen]
    questions = [q for q in current_questions() if q["template"] in chosen]
    rows = pdf_rows()
    return facts, questions, chosen, {"scope": "the whole template stage, every template", **generation_stats(rows)}, sorted({r["model"] for r in rows})


def steering(names: list[str]) -> dict[str, str | None]:
    """A hash (the first 12 hex digits of its sha256) of each file that steers the agents besides the code: the question
    types, the word lists, topics.json (groups, switches and overrides) and the named templates."""
    files = {"question_types.toml": config.QUESTION_TYPES, "vocab.toml": VOCAB, "topics.json": TOPICS,
             **{f"templates/final/{n}.toml": TEMPLATES_DIR / f"{n}.toml" for n in names}}
    return {name: hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.exists() else None for name, path in files.items()}


def home_pdf(q: dict[str, Any], file_of: dict[str, str]) -> str:
    """The PDF a question comes from: its first evidence's, or its own section's when it has none (unanswerable)."""
    return file_of.get(q["evidence"][0]["segment_id"] if q["evidence"] else q["question_id"].rsplit(":", 1)[0], "?")


def sample_order(questions: list[dict[str, Any]], file_of: dict[str, str], seed: int = 0) -> list[dict[str, Any]]:
    """The questions in an order whose every prefix is a stratified sample: by PDF, type and split, each stratum in
    proportion to its size (MAX_PDF_CHARS already keeps one PDF from crowding out the rest). So a larger sample holds a
    smaller one, an error rate from it needs no weights, and the same questions and seed always give the same order."""
    unique = {q["uid"]: q for q in questions}
    strata: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for u in sorted(unique, key=lambda u: uid(seed, u)):
        strata[(home_pdf(unique[u], file_of), unique[u]["type"], split_of(unique[u]))].append(u)
    keyed = []
    for key, members in strata.items():
        start = int(uid(seed, key)[:8], 16) / 16**8  # where in its first slot the stratum starts
        keyed += [((i + start) / len(members), uid(seed, u), u) for i, u in enumerate(members)]
    return [unique[u] for *_, u in sorted(keyed)]


def review_sample(track: str) -> list[str]:
    """The uids of the track's review sample: the first REVIEW_SAMPLE questions of its sample order (seed 0) over all its
    questions (every template, whatever a set or view picks), the ones people review to measure its error rate. It
    changes only when the questions do."""
    _, questions, *_ = _track(track, [])
    file_of = {s["segment_id"]: s["file_name"] for s in read_jsonl(SEGMENTS, missing_ok=True)}
    return [q["uid"] for q in sample_order(questions, file_of)[:REVIEW_SAMPLE]]


def error_rate(sample: list[str], reviews: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Of the review sample, how many questions people reviewed, and the share they found wrong or needing a fix, with
    its 95% (Wilson) interval."""
    verdicts = [reviews[u]["verdict"] for u in sample if u in reviews]
    errors = sum(v != "approved" for v in verdicts)
    lo, hi = wilson(errors, len(verdicts))
    return {"size": len(sample), "reviewed": len(verdicts), "errors": errors,
            "error_rate": round(errors / len(verdicts), 3) if verdicts else None,
            "interval": [round(lo, 3), round(hi, 3)] if verdicts else None}


def golden_sets() -> list[Path]:
    """Every golden set's JSON in data/golden/, newest first (not the stats files beside them)."""
    return sorted((p for p in GOLDEN.glob("golden-qa_*.json") if not p.stem.endswith("_stats")),
                  key=lambda p: p.stat().st_mtime, reverse=True)


def downloads(json_path: Path) -> list[Path]:
    """The files beside a golden set's JSON: its questions alone, its questions with their sources, its facts, its stats."""
    return [json_path.with_name(f"{json_path.stem}_{d}") for d in DOWNLOADS]


def write_downloads(json_path: Path, data: dict[str, Any]) -> None:
    """A golden set's downloads, from its content alone, so an older set gets them too. Only missing ones are written:
    no golden file is ever overwritten."""
    h, facts, questions = data["golden"], data["facts"], data["questions"]
    skip = ("topic",) if h["track"] == "templates" else ("template", "intent", "subject")
    claim, section = {f["uid"]: f["claim"] for f in facts}, {f["segment_id"]: f["section"] for f in facts}
    sources = [{**q, "fact_uids": ", ".join(q["fact_uids"]),
                "claims": "\n---\n".join(q.get("claims") or [claim.get(u, "") for u in q["fact_uids"]]),
                "pdf": "; ".join(dict.fromkeys(ev["pdf"] for ev in q["evidence"])), "pages": _pages([ev["pages"] for ev in q["evidence"]]),
                "section": "; ".join(dict.fromkeys(ev.get("section") or section.get(ev["segment_id"], ev["segment_id"]) for ev in q["evidence"])),
                "quote": "\n---\n".join(ev["quote"] for ev in q["evidence"])} for q in questions]
    texts = {"questions.csv": _csv(questions, QUESTION_COLUMNS),
             "questions-with-sources.csv": _csv(sources, [c for c in SOURCE_COLUMNS if c not in skip]),
             "facts.csv": _csv([{**f, "pages": _pages([f["pages"]])} for f in facts], [c for c in FACT_COLUMNS if c not in skip]),
             "stats.md": stats_page(h), "stats.json": json.dumps(h, indent=1, ensure_ascii=False)}
    for path, d in zip(downloads(json_path), DOWNLOADS):
        if not path.exists():
            write_text(path, texts[d])


def _csv(rows: list[dict[str, Any]], columns: list[str]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(columns)
    writer.writerows([_safe(row.get(c)) for c in columns] for row in rows)
    return buffer.getvalue()


def stats_page(h: dict[str, Any]) -> str:
    """A golden set's header as a page: what it holds, its review sample's error rate, and how it was made. Headers of
    older sets lack some parts, which are left out."""
    c, sample, review = h["counts"], h.get("sample"), h.get("review")
    lines = [f"# {h['name']}", "",
             f"The {h['track']} track" + (f" (templates {', '.join(h['templates'])})" if h.get("templates") else "")
             + (", approved items only" if h.get("approved_only") else "")
             + (f", a sample of {sample['size']} of its {sample['of']} questions (seed {sample['seed']})" if sample else "")
             + f": **{c['questions']} questions** ({c['answerable']} answerable) and **{c['facts']} facts**. Written "
             f"{h['created'].replace('T', ' ')} in workspace {h['workspace']}, code {h['code']}, by {', '.join(h['models'])}.", ""]
    if review:
        rate = (f": error rate **{review['error_rate']:.0%}** (95% interval {review['interval'][0]:.0%}-{review['interval'][1]:.0%})"
                if review["reviewed"] else "")
        lines += ["## Review", "", f"The review sample holds {review['size']} questions; {review['reviewed']} are reviewed, "
                  f"{review['errors']} of them wrong or needing a fix{rate}.", ""]
    if c.get("by_pdf"):
        lines += ["## By PDF", "", *_table([{"pdf": k, **v} for k, v in c["by_pdf"].items()]), ""]
    for title, key in (("By type", "by_type"), ("By split", "by_split"), ("By template", "by_template"), ("By intent", "by_intent")):
        if c.get(key):
            lines += [f"## {title}", "", *_table([{title[3:]: k, "questions": n} for k, n in c[key].items()]), ""]
    if c.get("verdicts"):
        lines += ["## Verdicts (facts and questions)", "", *_table([{"verdict": k, "items": n} for k, n in c["verdicts"].items()]), ""]
    lines += ["## Generation", "", *(f"- {k}: {v}" for k, v in _flat(h.get("generation", {}))), ""]
    if h.get("quality"):
        lines += ["## Quality (`bench quality`, of the whole track)", "", *table(h["quality"]), ""]
    if h.get("corpus"):
        lines += ["## Corpus", "", *_table([{"pdf": p["file_name"], "pages": p["pages"],
                                              "statuses": ", ".join(f"{s} {n}" for s, n in p["status"].items())} for p in h["corpus"]]), ""]
    if h.get("config"):
        lines += ["## Config", "", *_table([{"file": k, "sha256": v or "missing"} for k, v in h["config"].items()]), ""]
    return "\n".join(lines)


def _flat(tree: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    """('questions.kept', 301) pairs from nested numbers."""
    return [pair for k, v in tree.items() for pair in (_flat(v, f"{prefix}{k}.") if isinstance(v, dict) and v else [(f"{prefix}{k}", v)])]


def golden(track: str, names: list[str] | None = None, approved_only: bool = False, sample: int = 0, seed: int = 0) -> Path:
    """The golden set of one track, never mixed: its questions and facts with their evidence, verdicts and a header, in
    data/golden/golden-qa_<general|templates-a+b>[_sample<n>]_<n>pdfs_<date>_<id>.json, with its downloads beside it. With
    `sample`, the first that many questions of the sample order (and their facts). The id covers the content, the verdicts
    and the sample: an unchanged set reuses its files (writing any missing download), and a changed one gets new files, so
    nothing is overwritten."""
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
    corpus = [{k: r[k] for k in ("file_name", "doc_id", "pages", "status")} for r in read_jsonl(INGEST, missing_ok=True)]  # every PDF read
    doc_ids = {r["file_name"]: r["doc_id"] for r in corpus}
    uid_of, claim_of = {f["fact_id"]: f["uid"] for f in facts}, {f["fact_id"]: f["claim"] for f in facts}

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
        "claims": [claim_of.get(i, "") for i in q["fact_ids"]],  # so a set without some of these facts still shows them
        "evidence": [{"pdf": segments[ev["segment_id"]]["file_name"], "segment_id": ev["segment_id"], "section": segments[ev["segment_id"]]["title"],
                      "pages": ev["pages"], "quote": ev["quote"], "start": ev["start"], "end": ev["end"]} for ev in q["evidence"]],
        **judged(q)} for q in questions}.values())
    file_of = {sid: s["file_name"] for sid, s in segments.items()}
    checked = review_sample(track)  # the whole track's, whatever this set keeps
    review = {"sample": checked, **error_rate(checked, verdicts)}
    if approved_only:
        fact_items = [f for f in fact_items if f["verdict"] == "approved"]
        question_items = [q for q in question_items if q["verdict"] == "approved"]
        if not question_items:
            raise BenchError("no approved questions in this track yet: review them first (`bench review`)")
    drawn = None
    if sample:
        if not 0 < sample <= len(question_items):
            raise BenchError(f"--sample must be between 1 and the set's {len(question_items)} questions")
        drawn = {"size": sample, "seed": seed, "of": len(question_items), "stratified_by": "PDF, type and split"}
        question_items = sample_order(question_items, file_of, seed)[:sample]
        used = {u for q in question_items for u in q["fact_uids"]}
        fact_items = [f for f in fact_items if f["uid"] in used]
    reviewed = [(u, verdicts[u]["verdict"]) for u in checked if u in verdicts]
    gid = uid(track, chosen, approved_only, [(f["uid"], f["verdict"], f["note"]) for f in fact_items],
              [(q["uid"], q["verdict"], q["note"]) for q in question_items],
              *([{"sample": sample, "seed": seed}] if sample else []), *([{"reviewed": reviewed}] if reviewed else []))
    if done := sorted(GOLDEN.glob(f"golden-qa_*_{gid}.json")):
        write_downloads(done[0], json.loads(done[0].read_text()))
        print(f"unchanged since {done[0].name}")
        return done[0]
    pdfs = sorted({f["pdf"] for f in fact_items} | {ev["pdf"] for q in question_items for ev in q["evidence"]})
    name = (f"golden-qa_{'general' if track == 'general' else 'templates-' + '+'.join(chosen)}{f'_sample{sample}' if sample else ''}"
            f"_{len(pdfs)}pdfs_{date.today().isoformat()}_{gid}")
    by_pdf = defaultdict(lambda: {"facts": 0, "questions": 0})
    for f in fact_items:
        by_pdf[f["pdf"]]["facts"] += 1
    for q in question_items:
        by_pdf[home_pdf(q, file_of)]["questions"] += 1
    header = {
        "id": gid, "name": name, "track": track, "templates": chosen or None, "approved_only": approved_only, "sample": drawn,
        "created": datetime.now().isoformat(timespec="seconds"), "workspace": config.WORKSPACE or "main", "code": _git(),
        "config": steering(sorted(templates()) if track == "templates" else []),  # categorising reads every final template
        "models": models, "pdfs": [{"file_name": n, "doc_id": doc_ids.get(n)} for n in pdfs],
        "corpus": corpus, "question_set": test_set_id(question_items),
        "counts": {"facts": len(fact_items), "questions": len(question_items), "answerable": sum(q["answerable"] for q in question_items),
                   "by_pdf": dict(sorted(by_pdf.items())), "by_type": dict(Counter(q["type"] for q in question_items)),
                   "by_split": dict(Counter(q["split"] for q in question_items)),
                   **({"by_template": dict(Counter(q["template"] for q in question_items)),
                       "by_intent": dict(Counter(f"{q['template']}.{q['intent']}" for q in question_items))} if track == "templates" else {}),
                   "verdicts": dict(Counter(x["verdict"] for x in fact_items + question_items))},
        "review": review, "generation": generation, "quality": METRICS[track](), "note": NOTE}  # both of the whole track
    json_path = GOLDEN / f"{name}.json"
    data = {"golden": header, "questions": question_items, "facts": fact_items}
    write_text(json_path, json.dumps(data, indent=1, ensure_ascii=False))
    write_downloads(json_path, data)  # after the JSON: a stop in between is mended by the next `bench golden`, which writes missing ones
    print(f"wrote {json_path.name} and its downloads: {len(question_items)} questions, {len(fact_items)} facts"
          + (f" (templates {', '.join(chosen)})" if chosen else "")
          + (f"; error rate {review['error_rate']:.0%} from {review['reviewed']} reviewed" if review["reviewed"] else ""))
    return json_path


def _pages(spans: list[list[int]]) -> str:
    return "; ".join(f"{p[0]}-{p[-1]}" if p[0] != p[-1] else str(p[0]) for p in spans if p)


def _safe(value: Any) -> str:
    text = "" if value is None else str(value)
    return "'" + text if text.startswith(FORMULA_START) else text
