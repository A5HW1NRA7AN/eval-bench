"""Cut each PDF into segments along its structure: its printed table of contents, else its outline (bookmarks),
else the headings the layout engine marked, else runs of pages; one segment per top-level entry.

The fact agents read a segment in parts of a few pages, each carrying its heading path and the
tail of the previous part, so they keep the context of the whole segment.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pydantic_ai.exceptions import UnexpectedModelBehavior

from bench import llm
from bench.config import DATA_DIR, PDF_DIR, REQUEST_TIMEOUT, BenchError, settings
from bench.pdf import load_pages, outline, read_jsonl, write_jsonl

SEGMENTS = DATA_DIR / "segments.jsonl"
INGEST = DATA_DIR / "ingest.jsonl"  # per PDF: page statuses, tables, how it was cut, what was left out, segment sizes
TOCS = DATA_DIR / "tocs.jsonl"  # each TOC as the model parsed it, so a re-run on any model cuts a PDF the same way
TOC_SCAN_PAGES = 25  # the printed TOC sits near the front
ENTRY_LINE = re.compile(r"(\.\s*){4,}|…{2,}|\s\d{1,3}\s*$|^\s*\d{1,3}\s*$")  # dot leaders or a page number
LEAD = r"^\W*(?:[\divxlc.]+\s+)?"  # titles are matched at their start, after an optional number ("VI GLOSSARY")
FRONT_AND_BACK = (r"preface|foreword|messages?|contents|index|references|bibliography|annexures?|appendix|appendices|"
                  r"list of|abbreviations?|glossary|acknowledg\w*|authors?")
TOC_MATTER = re.compile(LEAD + rf"({FRONT_AND_BACK})\b", re.I)  # front and back matter in a printed TOC
BOILERPLATE = re.compile(LEAD + rf"({FRONT_AND_BACK}|contributors|editorial board|copyright|dedication|title page|table of contents|"
                         r"(front|back) matter|((front|back|inside) )?cover( page)?$)\b", re.I)  # ...and in bookmarks and headings
BACK_MATTER = re.compile(LEAD + r"(annexures?|appendix|appendices|references|bibliography|glossary|index)\b", re.I)
# without a TOC, what ends the body: references recur after every chapter, and '1.15 Annexure-I' is a chapter's own
END_MATTER = re.compile(r"^\W*(?:[\divxlc]+\.?\s+)?(annexures?|appendix|appendices|glossary|index|back matter)\b", re.I)
CAPTION = re.compile(r"^\W*(fig(ure)?|table|plate|box|photo|chart|graph|map)s?[.:\-–]?\s*(\d|[ivx]+\b)", re.I)  # labels a figure
CITATION = re.compile(r"\b(19|20)\d{2}\b.*\d+\s*:\s*\d+\s*[-–]\s*\d+\.?$")  # ends like a reference ('1992; 70:924-929.')
OVERLAP_CHARS = 800  # tail of the previous part handed to the next one
COVER_PAGES = 4  # at most this many unnumbered pages at the end are taken as covers
MIN_TEXT = 500  # a segment needs at least a paragraph of text to be used for questions
SPLIT_CHARS = 30_000  # a longer top-level segment is cut at its level-2 entries...
MIN_PIECE = 6_000  # ...into pieces of at least this many characters
MAX_SECTION_CHARS = 2 * SPLIT_CHARS  # a piece still longer is cut into runs of pages of about SPLIT_CHARS
SHINGLE = 8  # words per run when looking for text that repeats another PDF's...
SAMPLE = 8  # ...comparing 1 run in this many (chosen by hash, so every text samples alike)...
DUPLICATE = 0.8  # ...and a used section with this share of its runs in another PDF is a duplicate

TOC_PROMPT = """You turn the text of a PDF's table of contents into JSON. The text comes from a PDF \
library, so dot leaders, numbers and page numbers may sit on separate lines and long titles may wrap.

Return the entries of the top two levels only, in order: parts or chapters (level 1) and their
direct sections (level 2). Front and back matter such as Preface, Abbreviations, Acknowledgement,
References, Glossary or Annexures are level-1 entries too. Skip deeper sub-sections, lists of tables
or figures, the "Contents" heading and column headers like "Page No.". For each entry:
- number: the label as printed ("2", "1.1", "Section IV", "PART-II"), or "" if none.
- title: the title exactly as printed, wrapped lines joined by one space, without the number, dot leaders or page.
- printed_page: the printed page number as an integer, or null if missing or not an Arabic numeral.
- level: 1 or 2, from the numbering ("2" or "PART-II" is 1; "2.1" or "Section IV" under a part is 2).
Never invent entries."""


class TocEntry(BaseModel):
    number: str
    title: str
    printed_page: int | None
    level: int


class TocEntries(BaseModel):
    entries: list[TocEntry]


def normalize(text: str) -> str:
    """Lowercase, unify quotes and dashes, drop dot leaders, collapse whitespace (for title matching)."""
    text = text.lower().translate(str.maketrans("‘’“”–—", "''\"\"--")).replace("&", " and ")
    return " ".join(re.sub(r"(\.\s*){3,}|…+", " ", text).split())


def slug(file_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", Path(file_name).stem.lower()).strip("-")


def pdf_id(file_name: str) -> str:
    """The stem of a PDF's segment ids: its name as a slug, plus a hash of the name when it isn't plain ASCII
    ('KU-ગળસુંઢો.pdf' and 'KU-રસીકરણ.pdf' would both slug to 'ku'), so ids follow the name, never the file's bytes."""
    file_name = unicodedata.normalize("NFC", file_name)  # one spelling of accented letters, whatever wrote the name
    name = slug(file_name)
    if file_name.isascii() and name:
        return name
    return f"{name or 'pdf'}-{hashlib.sha256(file_name.encode()).hexdigest()[:6]}"


def _toc_like(text: str) -> bool:
    """Lines that end in a page number or dot leaders, as a table of contents has."""
    lines = [l for l in text.splitlines() if l.strip()]
    hits = sum(bool(ENTRY_LINE.search(l)) for l in lines)
    return hits >= 8 and hits >= 0.25 * len(lines)


def find_toc_pages(pages: list[dict[str, Any]]) -> list[int]:
    """The first front page that mentions contents/index and looks like a TOC, plus the TOC pages after it."""
    front = pages[:TOC_SCAN_PAGES]
    for i, page in enumerate(front):
        if re.search(r"\b(contents|index)\b", page["raw_text"], re.I) and _toc_like(page["raw_text"]):
            found = [page["page"]]
            for nxt in front[i + 1 :]:
                if not _toc_like(nxt["raw_text"]):
                    break
                found.append(nxt["page"])
            return found
    return []


def _toc_key(toc_text: str) -> str:
    return hashlib.sha256(json.dumps([TOC_PROMPT, TocEntries.model_json_schema(), toc_text]).encode()).hexdigest()[:16]


def read_toc(file_name: str, toc_text: str, dropped: list[str] | None = None) -> list[TocEntry]:
    """The TOC's entries as the LLM parsed them, keeping only those the checks below accept. A parse that cut its PDF
    is kept in data/tocs.jsonl (keep_toc), so a re-run, on any model, cuts the PDF the same way; any other parse is
    asked for again next time (answers are cached per model by bench/llm.py)."""
    saved = next((r["entries"] for r in read_jsonl(TOCS, missing_ok=True) if r["key"] == _toc_key(toc_text)), None)
    if saved is not None:
        return keep_valid([TocEntry(**e) for e in saved], toc_text, dropped)
    try:  # a long TOC needs more output, and more time, than the defaults
        raw = llm.call("toc", llm.agent(TocEntries, TOC_PROMPT), toc_text, file_name,
                       model_settings={"max_tokens": 8_000, "request_timeout": 3 * REQUEST_TIMEOUT}).entries
    except UnexpectedModelBehavior:
        raise  # an answer that can't be parsed: segment_pdf falls back to the PDF's other structure
    except Exception as exc:  # an outage: saving the fallback would look like a real result
        raise BenchError(f"{file_name}: the TOC agent failed ({type(exc).__name__}: {exc}). Nothing was saved; "
                         "re-run `bench segment` when the LLM endpoint is up") from exc
    return keep_valid(raw, toc_text, dropped)


def keep_toc(file_name: str, toc_text: str, entries: list[TocEntry]) -> None:
    """Save the parse of a TOC that cut its PDF in data/tocs.jsonl, once."""
    rows, key = read_jsonl(TOCS, missing_ok=True), _toc_key(toc_text)
    if all(r["key"] != key for r in rows):
        write_jsonl(TOCS, [*rows, {"key": key, "file_name": file_name, "entries": [e.model_dump() for e in entries]}])


def _words(text: str) -> str:
    """Normalized words without hyphens or bare numbers, so 'I-MAJOR' or a title wrapped around its page
    number still matches."""
    return " " + " ".join(w for w in normalize(text).replace("-", " ").split() if not re.fullmatch(r"[\d.]+", w)) + " "


def _longest_run(pages: list[int]) -> set[int]:
    """Indexes of the longest non-decreasing run (not necessarily adjacent) of page numbers."""
    best: list[list[int]] = []
    for i, page in enumerate(pages):
        prior = [b for j, b in enumerate(best) if pages[j] <= page]
        best.append(max(prior, key=len, default=[]) + [i])
    return set(max(best, key=len, default=[]))


def keep_valid(entries: list[TocEntry], toc_text: str, dropped: list[str] | None = None) -> list[TocEntry]:
    """Entries whose title really is in the TOC text, put back in the text's order (the model can
    move a line), keeping the longest run of page numbers that never goes backwards: one misread number
    drops only itself. Dropped titles are added to `dropped`."""
    haystack, cursor, taken, found = _words(toc_text), 0, set(), []
    for e in entries:
        needle = _words(e.title)
        if not needle.strip():
            continue
        at = haystack.find(needle, cursor)
        if at < 0:  # earlier in the text: the model moved this entry (or repeated one)
            at = haystack.find(needle)
            while at in taken:
                at = haystack.find(needle, at + 1)
        if at < 0:
            continue  # not in the TOC text, or every match is used: invented
        taken.add(at)
        cursor = max(cursor, at + len(needle) - 1)
        found.append((at, e))
    ordered = [e for _, e in sorted(found, key=lambda pair: pair[0])]
    paged = [i for i, e in enumerate(ordered) if e.printed_page is not None]
    run = {paged[k] for k in _longest_run([ordered[i].printed_page for i in paged])}
    if dropped is not None:
        dropped += [e.title for e in entries if e not in ordered]  # not in the TOC text: invented
        dropped += [ordered[i].title for i in paged if i not in run]  # a page number out of order
    return [e.model_copy(update={"title": e.title.strip(), "level": max(1, e.level)})
            for i, e in enumerate(ordered) if e.printed_page is None or i in run]


def label(e: TocEntry) -> str:
    """'Number Title', without repeating a title the model also put in the number."""
    return e.number.strip() if _words(e.title) in _words(e.number) else f"{e.number} {e.title}".strip()


def _has_line(title: str, page_text: str) -> bool:
    """True if a line of the page, or two adjacent lines joined, is the title itself (a bracketed
    note may follow), as a heading is."""
    heading = re.compile(re.escape(normalize(title)) + r"(\s*\(.*\))?[\s:.]*")
    rows = [normalize(t) for t in page_text.splitlines() if t.strip()]
    return any(heading.fullmatch(r) for r in rows + [f"{a} {b}" for a, b in zip(rows, rows[1:])])


def locate(entries: list[TocEntry], pages: list[dict[str, Any]], after: int) -> tuple[float, list[tuple[TocEntry, int]]]:
    """PDF start page of each entry: the most common (PDF page - printed page) offset among titles
    found in the body, then each entry's own match within 2 pages. An entry without a printed page
    starts at the next page that has its title as a line, or is dropped. Returns (agreement, placed)."""
    body = [p for p in pages if p["page"] > after]
    texts = {p["page"]: normalize(p["raw_text"]) for p in body}
    matches = [[n for n, t in texts.items() if len(normalize(e.title)) >= 4 and normalize(e.title) in t] for e in entries]
    votes = Counter(n - e.printed_page for e, m in zip(entries, matches) if e.printed_page for n in set(m))
    if not votes:
        return 0.0, []
    offset = max(votes.items(), key=lambda kv: (kv[1], -abs(kv[0])))[0]
    titled = [(e, m) for e, m in zip(entries, matches) if e.printed_page and len(normalize(e.title)) >= 4]
    agreement = sum(any(abs(n - (e.printed_page + offset)) <= 1 for n in m) for e, m in titled) / max(len(titled), 1)
    guesses = [e.printed_page + offset if e.printed_page else None for e in entries]
    placed, prev = [], after + 1
    for i, (e, m) in enumerate(zip(entries, matches)):
        if e.printed_page:
            near = [n for n in m if abs(n - guesses[i]) <= 2]
            start = min(near, key=lambda n: (abs(n - guesses[i]), n)) if near else guesses[i]
        else:  # searched no further than the next entry that has a page
            limit = next((g + 2 for g in guesses[i + 1 :] if g), len(pages))
            start = next((p["page"] for p in body if prev <= p["page"] <= limit and _has_line(e.title, p["raw_text"])), None)
            if start is None and placed and placed[-1][0].level > 1 and TOC_MATTER.search(label(e)):
                start = prev + 1  # e.g. a table annex with no heading, right after a (short) sub-section
            if start is None:
                continue  # no page number and no heading in the body: cannot be placed
        start = min(max(start, prev), len(pages))  # never before the previous entry
        placed.append((e, start))
        prev = start
    return agreement, placed


def _segment(seg_id: str, file_name: str, doc_id: str, title: str, pages: list[dict[str, Any]],
             headings: list[dict[str, Any]], for_questions: bool) -> dict[str, Any]:
    """Join the clean, non-garbled pages and record where each page sits in the segment text. A page that
    ends mid-sentence joins the next one as the same paragraph."""
    text, spans = "", []
    for p in pages:
        if p["garbled"] or not p["text"].strip():
            continue
        if text:
            text += "\n" if not re.search(r"[.!?:;)\]]\s*$", text) and p["text"].lstrip()[:1].islower() else "\n\n"
        spans.append({"page": p["page"], "start": len(text), "end": len(text) + len(p["text"])})
        text += p["text"]
    return {
        "segment_id": seg_id, "doc_id": doc_id, "file_name": file_name, "title": title,
        "pages": [pages[0]["page"], pages[-1]["page"]] if pages else [],
        "use_for_questions": for_questions and len(text) >= MIN_TEXT,
        "headings": headings, "page_spans": spans, "text": text,
    }


def _split(seg_id: str, segment_pages: list[dict[str, Any]], headings: list[dict[str, Any]], make: Any) -> list[dict[str, Any]]:
    """A top-level segment longer than SPLIT_CHARS, cut at the pages where its level-2 TOC entries start.
    Pieces are grouped in order until a group holds MIN_PIECE characters (a short last group joins the one
    before), so many short sections, such as one table per page, don't collapse back into one. Each piece keeps
    the parent heading, so its heading path still names the chapter."""
    top, first = headings[0], segment_pages[0]["page"]
    cuts = sorted({h["page"] for h in headings[1:] if h["level"] == top["level"] + 1 and h["page"] > first})
    bounds = [first, *cuts, segment_pages[-1]["page"] + 1]
    pieces = [[p for p in segment_pages if a <= p["page"] < b] for a, b in zip(bounds, bounds[1:])]
    size = lambda group: sum(len(p["text"]) for p in group)
    merged: list[list[dict[str, Any]]] = []
    for piece in pieces:
        if merged and size(merged[-1]) < MIN_PIECE:
            merged[-1] = merged[-1] + piece
        else:
            merged.append(piece)
    if len(merged) > 1 and size(merged[-1]) < MIN_PIECE:
        merged[-2:] = [merged[-2] + merged[-1]]
    if len(merged) < 2:
        return [make(seg_id, top["title"], segment_pages, headings)]
    out = []
    for j, piece in enumerate(merged, start=1):
        inside = [h for h in headings[1:] if piece[0]["page"] <= h["page"] <= piece[-1]["page"]]
        title = top["title"] if j == 1 else f"{top['title']} > {inside[0]['title'] if inside else f'part {j}'}"
        out.append(make(f"{seg_id}-{j}", title, piece, [top, *inside]))
    return out


def _windows(seg_id: str, title: str, seg_pages: list[dict[str, Any]], headings: list[dict[str, Any]], make: Any) -> list[dict[str, Any]]:
    """Text with nothing left to cut it at, in runs of whole pages of about SPLIT_CHARS characters (a short last
    run joins the one before, unless that would pass MAX_SECTION_CHARS). Each run keeps the headings in force at its
    first page and the headings inside it."""
    runs: list[list[dict[str, Any]]] = [[]]
    sizes = [0]
    for p in seg_pages:
        chars = 0 if p["garbled"] else len(p["text"])
        if runs[-1] and sizes[-1] + chars > SPLIT_CHARS:
            runs.append([])
            sizes.append(0)
        runs[-1].append(p)
        sizes[-1] += chars
    if len(runs) > 1 and sizes[-1] < MIN_PIECE and sizes[-2] + sizes[-1] + 2 * len(runs[-1]) <= MAX_SECTION_CHARS:  # with separators
        runs[-2:] = [runs[-2] + runs[-1]]
    out = []
    for j, run in enumerate(runs, start=1):
        a, b = run[0]["page"], run[-1]["page"]
        in_force: list[dict[str, Any]] = []  # the last heading of each level before the run
        for h in (h for h in headings if h["page"] < a):
            in_force = [x for x in in_force if x["level"] < h["level"]] + [h]
        out.append(make(f"{seg_id}-{j}", f"{title} (pages {a}-{b})", run, in_force + [h for h in headings if a <= h["page"] <= b]))
    return out


def from_outline(entries: list[list[Any]], page_count: int) -> list[dict[str, Any]]:
    """Headings from the PDF's outline (bookmarks) on its first page_count pages: its top two levels, with pages in
    order. Their pages are exact, so no model is needed. A lone top entry is the document's title, so the level below
    it is the top. [] unless 3 or more top-level entries start on different pages."""
    found = [(level, " ".join(title.split()), page) for level, title, page in entries if 1 <= page <= page_count and title.strip()]
    run = _longest_run([page for _, _, page in found])
    found = [e for i, e in enumerate(found) if i in run]
    top = min((level for level, _, _ in found), default=0)
    while sum(level == top for level, _, _ in found) == 1 and any(level > top for level, _, _ in found):
        found = [e for e in found if e[0] > top]
        top = min(level for level, _, _ in found)
    if len({page for level, _, page in found if level == top}) < 3:
        return []
    return [{"title": title, "level": level - top + 1, "page": page} for level, title, page in found if level <= top + 1]


def _heading(title: str) -> str | None:
    """A marked heading as a title, letter-spaced ones closed up ('F O R E W O R D'); None for a caption or a
    reference line, which label a figure or split a reference list rather than start a section."""
    if re.fullmatch(r"(?:[A-Za-z] )+[A-Za-z]", title):
        title = title.replace(" ", "")
    return None if CAPTION.match(title) or CITATION.search(title) else title


def from_layout(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every heading the layout engine marked (bench/pdf.py), as a top-level heading whatever its level: levels vary
    from one document to the next (chapters at 5 and sections at 6 in one book, annexures above chapters in
    another), so short pieces are joined instead (_joined). A heading repeated on the next page counts once.
    [] unless 3 or more aren't boilerplate."""
    out: list[dict[str, Any]] = []
    for p in pages:
        for title in [] if p["garbled"] else filter(None, (_heading(t) for _, t in p.get("headers", []))):
            if not (out and out[-1]["title"] == title):
                out.append({"title": title, "level": 1, "page": p["page"]})
    return out if sum(not BOILERPLATE.search(h["title"]) for h in out) >= 3 else []


def _joined(pages: list[dict[str, Any]], headings: list[dict[str, Any]], last: int) -> list[dict[str, Any]]:
    """Outline or layout headings with short top-level pieces joined: while a piece holds under MIN_PIECE characters,
    the next top-level heading becomes a level-2 heading inside it (a short last piece joins the one before), so a
    document with a heading on every page doesn't become dozens of sections of a page each. Boilerplate and body are
    never joined, and an END_MATTER heading always starts its own piece, so it can end the body."""
    tops = [i for i, h in enumerate(headings) if h["level"] == 1]
    groups: list[list[Any]] = []  # [boilerplate?, characters, headings]
    for k, i in enumerate(tops):
        nxt = tops[k + 1] if k + 1 < len(tops) else len(headings)
        end = headings[nxt]["page"] - 1 if nxt < len(headings) else last
        chars = sum(len(p["text"]) for p in pages[headings[i]["page"] - 1 : end] if not p["garbled"])
        boiler = bool(BOILERPLATE.search(headings[i]["title"]))
        if groups and groups[-1][1] < MIN_PIECE and groups[-1][0] == boiler and not END_MATTER.match(headings[i]["title"]):
            groups[-1][1] += chars
            groups[-1][2] += [{**headings[i], "level": 2}, *headings[i + 1 : nxt]]
        else:
            groups.append([boiler, chars, headings[i:nxt]])
    if (len(groups) > 1 and groups[-1][1] < MIN_PIECE and groups[-2][0] == groups[-1][0]
            and not END_MATTER.match(groups[-1][2][0]["title"])):
        _, _, heads = groups.pop()
        groups[-1][2] += [{**heads[0], "level": 2}, *heads[1:]]
    return headings[: tops[0]] + [h for _, _, heads in groups for h in heads] if tops else headings


def _along(pages: list[dict[str, Any]], headings: list[dict[str, Any]], last: int, base: str, toc: bool = True) -> list[dict[str, Any]]:
    """Segments along headings: front matter, one per top-level heading, then the covers. A top-level piece longer
    than SPLIT_CHARS is cut at its level-2 headings, and a used piece still longer than MAX_SECTION_CHARS into runs of
    pages. Boilerplate isn't used, nor anything after the first back-matter heading that follows the body. A TOC is
    read as before outlines and layout headings were (TOC_MATTER). Outline and layout headings may repeat "References"
    after every chapter, so for them only annexures, appendices, a glossary or an index end the body (END_MATTER), and
    their short top-level pieces are joined."""
    file_name, doc_id = pages[0]["file_name"], pages[0]["doc_id"]
    headings, ends, matter = (headings, BACK_MATTER, TOC_MATTER) if toc else (_joined(pages, headings, last), END_MATTER, BOILERPLATE)
    top_level = min(h["level"] for h in headings)
    tops = [i for i, h in enumerate(headings) if h["level"] == top_level]
    first = headings[tops[0]]["page"]
    last = max(last, headings[tops[-1]]["page"])  # the covers never swallow the last entry
    segments = [_segment(f"{base}-00", file_name, doc_id, "Front matter", pages[: first - 1], [], False)] if first > 1 else []
    body_started = body_ended = False
    for k, i in enumerate(tops, start=1):
        nxt = tops[k] if k < len(tops) else None
        end = headings[nxt]["page"] - 1 if nxt is not None else last
        title = headings[i]["title"]
        # the back matter starts at the first annexure, references, index... after the body; none of it is used
        body_ended = body_ended or (body_started and bool(ends.match(title)))
        usable = not body_ended and not matter.search(title)
        body_started = body_started or usable
        seg_pages = pages[headings[i]["page"] - 1 : end]

        def make(seg_id: str, seg_title: str, piece: list[dict[str, Any]], heads: list[dict[str, Any]], usable: bool = usable) -> dict[str, Any]:
            return _segment(seg_id, file_name, doc_id, seg_title, piece, heads, usable)

        seg_id = f"{base}-{k + (k >= 99):02d}"  # -99 is the covers'
        whole = make(seg_id, title, seg_pages, headings[i:nxt])
        for piece in _split(seg_id, seg_pages, headings[i:nxt], make) if len(whole["text"]) > SPLIT_CHARS else [whole]:
            if usable and len(piece["text"]) > MAX_SECTION_CHARS:  # pieces no agent reads stay whole
                a, b = piece["pages"]
                segments += _windows(piece["segment_id"], piece["title"], pages[a - 1 : b], piece["headings"], make)
            else:
                segments.append(piece)
    segments.append(_segment(f"{base}-99", file_name, doc_id, "Covers", pages[last:], [], False))
    return [s for s in segments if s["text"]]  # an entry that shares its page with the next has no text of its own


def body_start(pages: list[dict[str, Any]], outline: list[list[Any]]) -> int:
    """The page printed '1', where the body starts when there's no usable TOC, if front matter shows before it (a
    contents page, or a boilerplate bookmark or heading) and it leaves at most a third of the PDF in front; else 1. So
    annexures numbered from 1 after an unnumbered body never turn the body into front matter."""
    first = next((p for p in pages if p["printed"] is not None), None)
    start = first["page"] - first["printed"] + 1 if first else 1
    if not (first and 1 < start <= first["page"] and start - 1 <= len(pages) / 3):
        return 1
    titles = [t for _, t, n in outline if n < start] + [_heading(t) or "" for p in pages[: start - 1] for _, t in p.get("headers", [])]
    return start if any(_toc_like(p["raw_text"]) for p in pages[: start - 1]) or any(BOILERPLATE.search(t) for t in titles) else 1


def segment_pdf(pages: list[dict[str, Any]], report: dict[str, Any] | None = None,
                outline: list[list[Any]] | None = None) -> list[dict[str, Any]]:
    """Segments of one PDF, cut along the first structure found: its printed TOC, its outline (bookmarks) or the
    headings the layout engine marked; else into runs of pages. Without a usable TOC, a PDF with no more than
    SPLIT_CHARS of text stays one segment, and in a larger one the pages before the page printed '1' are front matter
    (body_start). Covers are the unnumbered pages after the last printed page number. `report` receives how the PDF
    was cut (for data/ingest.jsonl)."""
    report = {} if report is None else report
    file_name, doc_id = pages[0]["file_name"], pages[0]["doc_id"]
    base = pdf_id(file_name)
    numbered = [p["page"] for p in pages if p["printed"] is not None]
    last = numbered[-1] if numbered and len(pages) - numbered[-1] <= COVER_PAGES else len(pages)
    toc_pages, dropped = find_toc_pages(pages), []
    toc_text = "\n".join(pages[n - 1]["raw_text"] for n in toc_pages)
    try:
        entries = read_toc(file_name, toc_text, dropped) if toc_pages else []
    except UnexpectedModelBehavior as exc:  # an answer that can't be parsed must not stop the other PDFs
        print(f"  {file_name}: TOC could not be parsed ({type(exc).__name__})")
        entries = []
    agreement, placed = locate(entries, pages, toc_pages[-1]) if entries else (0.0, [])
    unplaced = [e.title for e in entries if e not in [p[0] for p in placed]]
    report.update({"toc_pages": toc_pages, "toc_entries": len(entries), "placed": len(placed), "agreement": round(agreement, 2),
                   "dropped_titles": dropped, "unplaced_titles": unplaced})
    if len(placed) >= 3 and agreement >= 0.5:
        report["segmented_by"] = "TOC"
        keep_toc(file_name, toc_text, entries)
        return _along(pages, [{"title": label(e), "level": e.level, "page": start} for e, start in placed], last, base)
    big = sum(len(p["text"]) for p in pages[:last] if not p["garbled"]) > SPLIT_CHARS
    start, stem = body_start(pages, outline or []), Path(file_name).stem
    opening = {"title": f"Text of {stem}" if BOILERPLATE.search(stem) else stem, "level": 1, "page": start}  # never boilerplate
    bookmarks = [e for e in outline or [] if e[2] >= start]  # the body's own outline sets its levels
    for way, headings in (("outline", from_outline(bookmarks, last)), ("headings", from_layout(pages[start - 1 : last]))) if big else ():
        if headings:
            report["segmented_by"] = way
            print(f"  {file_name}: no usable TOC; cut along its {way}")
            if start > 1 and (headings[0]["page"] > start or headings[0]["level"] > 1):  # the body starts on page 1
                headings.insert(0, opening)
            return _along(pages, headings, last, base, toc=False)
    report["segmented_by"] = "pages" if big else "whole PDF"
    print(f"  {file_name}: no usable TOC (agreement {agreement:.0%}); " + ("cut into runs of pages" if big else "one segment for the whole PDF"))

    def make(seg_id: str, title: str, piece: list[dict[str, Any]], heads: list[dict[str, Any]]) -> dict[str, Any]:
        return _segment(seg_id, file_name, doc_id, title, piece, heads, True)

    front = [_segment(f"{base}-00", file_name, doc_id, "Front matter", pages[: start - 1], [], False)] if big and start > 1 else []
    segments = front + (_windows(f"{base}-01", stem, pages[start - 1 : last], [], make) if big else [make(f"{base}-01", stem, pages[:last], [])])
    segments.append(_segment(f"{base}-99", file_name, doc_id, "Covers", pages[last:], [], False))
    return [s for s in segments if s["text"]]


def _runs(text: str) -> set[int]:
    """A sample of the text's runs of SHINGLE words: 1 in SAMPLE, chosen by hash, so every text samples alike."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    hashes = (zlib.crc32(" ".join(words[i : i + SHINGLE]).encode()) for i in range(len(words) - SHINGLE + 1))
    return {h for h in hashes if h % SAMPLE == 0}


def left_out(segments: list[dict[str, Any]], budget: int) -> None:
    """Take used segments out of use, giving the reason in `left_out`. PDFs are read larger first, and each PDF's
    segments in a fixed order (a hash of the id):
    - a duplicate: most of its runs are in a segment used from a PDF read before it, so of two copies the larger PDF's
      is kept, unless its budget left that copy out;
    - over the budget: the segment that would take its PDF past `budget` characters, and every one after it (the
      first is always taken), so no PDF dominates the questions and a larger budget takes more of a PDF (a smaller
      PDF's copy of a segment it now takes becomes a duplicate). A budget of 0 takes every segment."""
    used = [s for s in segments if s["use_for_questions"]]
    size: Counter[str] = Counter()
    for s in used:
        size[s["file_name"]] += len(s["text"])
    owner: dict[int, str] = {}
    for name in sorted(size, key=lambda n: (-size[n], n)):
        mine: dict[int, str] = {}
        total, full = 0, False
        for s in sorted((s for s in used if s["file_name"] == name), key=lambda s: hashlib.sha256(s["segment_id"].encode()).digest()):
            runs = _runs(s["text"])
            other, n = (Counter(owner[h] for h in runs if h in owner).most_common(1) or [(None, 0)])[0]
            if len(runs) >= 5 and n >= DUPLICATE * len(runs):
                s.update(use_for_questions=False, left_out=f"duplicate of {other}")
                continue
            full = full or bool(budget and total and total + len(s["text"]) > budget)
            if full:
                s.update(use_for_questions=False, left_out="over the PDF's budget")
            else:
                total += len(s["text"])
                mine.update(dict.fromkeys(runs, name))
        owner = mine | owner  # a run keeps the PDF that had it first


def heading_path(segment: dict[str, Any], page: int) -> str:
    """'Chapter > Section > Sub-section' in force at a page, from the segment's headings."""
    stack: list[dict[str, Any]] = []
    for h in segment["headings"]:
        if h["page"] > page:
            break
        while stack and stack[-1]["level"] >= h["level"]:
            stack.pop()
        stack.append(h)
    return " > ".join(h["title"] for h in stack) or segment["title"]


def page_at(segment: dict[str, Any], pos: int) -> int:
    """The page a position falls on (a separator between pages counts with the page before it)."""
    return next((s["page"] for s in reversed(segment["page_spans"]) if s["start"] <= pos), segment["pages"][0])


def parts(segment: dict[str, Any], max_chars: int) -> list[dict[str, Any]]:
    """Consecutive parts of at most max_chars, cut at paragraph breaks where possible.
    Each part carries its heading path and the tail of the previous part as context."""
    text, cuts, start = segment["text"], [], 0
    while len(text) - start > max_chars:
        window = text[start : start + max_chars]
        cut = window.rfind("\n\n")  # a paragraph break in the second half...
        if cut < max_chars // 2:
            cut = window.rfind(". ") + 1  # ...else a sentence end...
        if cut < max_chars // 2:
            cut = max_chars  # ...else a hard cut
        cuts.append((start, start + cut))
        start += cut
    cuts.append((start, len(text)))
    return [
        {"start": s, "end": e, "text": text[s:e].strip(), "heading": heading_path(segment, page_at(segment, s)),
         "context": text[max(0, s - OVERLAP_CHARS) : s].strip() if s else ""}
        for s, e in cuts
    ]


PARAGRAPH = re.compile(r"(?:[^\n]|\n(?![ \t]*\n))+")  # lines up to a blank line
SENTENCE_END = re.compile(r"[.!?][\"”’)]?\s+(?=[\"“‘(]?[A-Z0-9])|[।॥]\s+")  # also the Hindi danda
# Not a sentence end: common abbreviations, Indian-English ones (Rs. 1,500; Govt. hospital; Sl. No.) and list numbers.
NOT_AN_END = re.compile(r"(?:\b(?:e\.g|i\.e|viz|etc|approx|nos?|fig|vs|dr|mr|mrs|ms|st|rs|re|govt|deptt?|sl|sh|smt|pvt|"
                        r"ltd|distt?|prof|asst|addl|dy|jt|para|sec|vol|al)|(?:^|\s)\d{1,2})\.$", re.I)
INITIAL = re.compile(r"\b[A-Z]\.$")  # "J. Smith"


def _units(para: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence of a paragraph; a table row (cells joined by " | ", bench/pdf.py) is one unit."""
    pieces: list[tuple[int, int, bool]] = []  # each table row alone, the lines between rows together
    for line in re.finditer(r"[^\n]*(?:\n|$)", para):
        if not line.group():
            break
        row = " | " in line.group()
        if pieces and not row and not pieces[-1][2]:
            pieces[-1] = (pieces[-1][0], line.end(), False)
        else:
            pieces.append((line.start(), line.end(), row))
    units = []
    for a, b, row in pieces:
        chunk = para[a:b]
        cuts = [] if row else [m.start() + 1 for m in SENTENCE_END.finditer(chunk)
                               if not NOT_AN_END.search(chunk[: m.start() + 1]) and not INITIAL.search(chunk[: m.start() + 1])]
        bounds = [0, *cuts, len(chunk)]
        units += [(a + x, a + y) for x, y in zip(bounds, bounds[1:])]
    return units


def sentences(text: str) -> list[dict[str, Any]]:
    """The text cut into paragraphs (at blank lines) and sentences, each with an id such as 'p3.s2' and
    its (start, end) in the text; each table row is a sentence of its own. Agents point at these ids and the
    quote is cut here, never retyped."""
    found = []
    for p, para in enumerate((m for m in PARAGRAPH.finditer(text) if m.group().strip()), start=1):
        s = 0
        for a, b in _units(para.group()):
            piece = para.group()[a:b]
            if not piece.strip():
                continue
            s += 1
            start = para.start() + a + len(piece) - len(piece.lstrip())
            found.append({"id": f"p{p}.s{s}", "start": start, "end": para.start() + a + len(piece.rstrip())})
    return found


def run_segments(refresh: bool = False) -> list[dict[str, Any]]:
    """Segments for every PDF -> data/segments.jsonl; how each PDF was read, cut and used -> data/ingest.jsonl."""
    pages = load_pages(refresh=refresh)
    by_pdf: dict[str, list[dict[str, Any]]] = {}
    for p in pages:
        by_pdf.setdefault(p["file_name"], []).append(p)
    found, reports = {}, {}
    for file_name, pdf_pages in sorted(by_pdf.items()):
        by_pdf[file_name] = sorted(pdf_pages, key=lambda p: p["page"])
        reports[file_name] = {}
        path = PDF_DIR / file_name
        found[file_name] = segment_pdf(by_pdf[file_name], reports[file_name], outline(path) if path.exists() else [])
    segments = [s for mine in found.values() for s in mine]
    if repeated := sorted(sid for sid, n in Counter(s["segment_id"] for s in segments).items() if n > 1):
        names = sorted({s["file_name"] for s in segments if s["segment_id"] in repeated})
        raise BenchError(f"segment ids repeat ({', '.join(repeated[:3])}): rename one of {', '.join(names[:4])}")
    left_out(segments, settings().max_pdf_chars)
    ingest = []
    for file_name, mine in found.items():
        ordered, used = by_pdf[file_name], [s for s in mine if s["use_for_questions"]]
        dropped = [s["left_out"] for s in mine if "left_out" in s]
        print(f"{file_name}: {len(mine)} segments ({len(used)} used for questions" + (f", {len(dropped)} left out" if dropped else "") + ")")
        ingest.append({"file_name": file_name, "doc_id": ordered[0]["doc_id"], "pages": len(ordered),
                       "status": dict(Counter(p.get("status", "garbled" if p["garbled"] else "text") for p in ordered)),
                       "tables": sum(p.get("tables", 0) for p in ordered), **reports[file_name], "segments": len(mine),
                       "used_for_questions": len(used), "used_chars": sum(len(s["text"]) for s in used),
                       "duplicates": sum(d.startswith("duplicate") for d in dropped),
                       "over_budget": sum(not d.startswith("duplicate") for d in dropped),
                       "largest_segment_chars": max((len(s["text"]) for s in mine), default=0)})
    write_jsonl(SEGMENTS, segments)
    write_jsonl(INGEST, ingest)
    return segments


def load_segments() -> list[dict[str, Any]]:
    if not SEGMENTS.exists():
        raise BenchError("data/segments.jsonl missing: run `bench segment` first")
    return read_jsonl(SEGMENTS)
