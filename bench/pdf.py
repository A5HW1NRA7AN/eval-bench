"""Clean page text from the PDFs, through PyMuPDF's layout engine: reading order, paragraphs and tables with
their headers kept; running headers, page numbers and stray glyphs removed; a status for every page."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf
import pymupdf4llm

from bench.config import DATA_DIR, PDF_DIR, BenchError

EDGE_LINES = 3  # lines at the top and bottom of a page's raw text where a printed page number may be
REPEATS = 4  # a running header/footer must repeat on this many pages
GLYPHS = {"yy", "□", "•"}  # bullet/end marks that come out as blocks of their own
SOURCE_NOTE = re.compile(r"^\s*(source|note|notes)\b", re.I)  # table sources and notes are content, never running lines
LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"})
NUMBER = re.compile(r"^[\d.,%()\-–—:/]+$|^NIL$")
PAGE_NO = re.compile(r"^\d{1,4}\b\s*|\s*\b\d{1,4}$")
BARE_INT = re.compile(r"^\d{1,4}$")
YEAR = re.compile(r"^(19|20)\d{2}$")
INDIC_SCRIPT = re.compile(r"[ऀ-෿]")  # Devanagari to Sinhala, Gujarati included
# Inside a word: a capital after a small letter, a digit between letters, or a symbol words never hold. Old Indian
# fonts (Gopika, SHREE-GUJ, LMG...) map their glyphs to such Latin junk ("Ãkþwyku{kt", "5X]VMDF\").
ODD = re.compile(r"[a-z][A-Z]|[A-Za-z]\d[A-Za-z]|[{}\[\]\\~$|^`¡„ÃÄÏÞßãäçëíïðñõöøùúûüýþÿ]")
ODD_SHARE = 0.2  # English pages measured at most 0.17 (a table of lab units), old-font pages at least 0.36
SCRIPT_WORDS = 30  # Latin words a page needs before its script is judged on the page alone
LEFT_OUT = {"garbled", "broken_font", "legacy_font", "not_english"}  # statuses whose text no stage reads
EXTRACTION = 3  # bump when extract() changes what it saves: pages saved by an older one are extracted again
PAGES = DATA_DIR / "pages.jsonl"


def read_jsonl(path: Path, missing_ok: bool = False) -> list[dict[str, Any]]:
    """The rows of a JSONL file; with missing_ok, [] for a file no stage has written yet. A bad line is an error,
    except a torn last line of the agent trace, which is appended to rather than rewritten."""
    if missing_ok and not path.exists():
        return []
    rows = []
    lines = path.read_text().split("\n")  # not splitlines(): JSON keeps U+0085 and U+2028 raw inside strings
    for n, line in enumerate(lines, start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                if n == len(lines) and path.name == "trace.jsonl":
                    break
                raise BenchError(f"{path.name} line {n} isn't valid JSON ({exc.msg}); re-run the stage that writes it") from exc
    return rows


def write_text(path: Path, text: str) -> None:
    """Write to a temporary file and rename it over the target, so a stop mid-write never loses the last version."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with tmp.open("w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:  # including Ctrl+C: the target keeps its last complete version
        tmp.unlink(missing_ok=True)
        raise


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _edges(lines: list[str]) -> list[str]:
    return lines if len(lines) <= 2 * EDGE_LINES else lines[:EDGE_LINES] + lines[-EDGE_LINES:]


def _key(line: str) -> str | None:
    """'Dairy Farming 12' and 'Page 3 of 69' share a key with their other pages (a page number at either end,
    or 'page N of M', doesn't count); number-only lines get none (table values), but a repeated header year does."""
    norm = " ".join(line.lower().split())
    if any(c.isalpha() for c in norm):
        return PAGE_NO.sub("#", re.sub(r"\bpage \d+ of \d+\b", "page # of #", norm))
    return norm if YEAR.match(norm) else None


def page_offsets(pages: list[list[str]]) -> set[int]:
    """Printed-minus-PDF page offsets: bare numbers at the edges of the raw text that advance with the page."""
    offsets: Counter[int] = Counter()
    for index, lines in enumerate(pages, start=1):
        offsets.update({int(l) - index for l in (l.strip() for l in _edges(lines)) if BARE_INT.match(l)})
    return {o for o, n in offsets.items() if n >= REPEATS}


def printed_number(lines: list[str], index: int, offsets: set[int]) -> int | None:
    """The page number printed on the page: an edge line holding a number that advances with the page."""
    edges = [l.strip() for l in _edges(lines)]
    return next((int(s) for s in edges if BARE_INT.match(s) and int(s) - index in offsets), None)


def garbled(text: str) -> bool:
    """Junk from a bad OCR layer ('0 CL o c —'): mostly 1-2 character tokens once numbers are set aside."""
    words = [t for t in text.split() if not NUMBER.match(t)]
    return len(words) >= 50 and sum(len(w) <= 2 for w in words) / len(words) > 0.6


def normalize(text: str) -> str:
    """One clean form of the text: soft hyphens and control characters dropped, OCR's line-end '¬' as a hyphen,
    ligatures spelled out, private-use bullet glyphs as '•', non-breaking spaces as spaces."""
    text = text.translate(LIGATURES).replace("\u00ad", "").replace("\u00a0", " ")
    text = re.sub(r"¬\s*", "-", text)
    text = re.sub(r"[\ue000-\uf8ff]", "•", text)
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)


def _line_text(line: dict[str, Any]) -> str:
    return " ".join(" ".join(s["text"] for s in line["spans"]).split())


def _box_text(box: dict[str, Any]) -> str:
    """A layout block's lines; a word broken at a line end ('milk-' + 'production') is joined, keeping the hyphen."""
    out = ""
    for line in (t for t in (_line_text(l) for l in box.get("textlines") or []) if t):
        out += line if not out else ("" if out.endswith("-") and line[:1].islower() else "\n") + line
    return out


def _table_text(table: dict[str, Any]) -> str:
    """A table as one line per row, its cells joined by ' | ' and its header rows kept as printed, so a row stays
    whole instead of breaking into one cell per line."""
    rows = [[" ".join(str(c or "").split()) for c in row] for row in table.get("extract") or []]
    return "\n".join(" | ".join(row) for row in rows if any(row))


def _blocks(page: dict[str, Any]) -> list[tuple[str, str]]:
    """(class, text) of a layout page's blocks in reading order, without page headers, footers and formulas."""
    blocks = []
    for box in page["boxes"]:
        kind = box["boxclass"]
        if kind in ("page-header", "page-footer", "formula"):
            continue
        text = _table_text(box["table"]) if kind == "table" and box.get("table") else _box_text(box)
        if text.strip() and text.strip() not in GLYPHS:
            blocks.append((kind, normalize(text).strip()))
    return blocks


def _join(blocks: list[str]) -> str:
    """Blocks separated by a blank line, except a block that continues the previous one's sentence."""
    out = ""
    for block in blocks:
        continues = out and not re.search(r"[.!?:;)\]]\s*$", out) and block[:1].islower()
        out += ("\n" if continues else "\n\n" if out else "") + block
    return out


def _latin_words(text: str) -> list[str]:
    """Words holding a Latin letter, accented ones included: some old fonts read as Latin-1 letters ('Õåð ç_äÔýÞ')."""
    return [w for w in text.split() if re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]", w)]


def script_status(text: str) -> str | None:
    """not_english when Indian-script letters outnumber Latin ones; legacy_font when over ODD_SHARE of SCRIPT_WORDS
    or more Latin words look like an old Indian font's glyphs read as Latin; else None."""
    indic, latin = len(INDIC_SCRIPT.findall(text)), len(re.findall(r"[A-Za-z]", text))
    if indic > latin and indic >= 20:
        return "not_english"
    words = _latin_words(text)
    if len(words) >= SCRIPT_WORDS and sum(bool(ODD.search(w)) for w in words) > ODD_SHARE * len(words):
        return "legacy_font"
    return None


def page_status(page: pymupdf.Page, text: str) -> str:
    """What a page holds, by code: text, blank, image_only (a scan or picture with no text layer), garbled
    (a bad OCR layer), broken_font (text that extracts as replacement characters), not_english or legacy_font."""
    if text.count("\ufffd") > max(5, len(text) // 100):
        return "broken_font"
    if garbled(text.replace("|", " ")):  # table cell separators aren't words
        return "garbled"
    if status := script_status(text):
        return status
    if len(text.strip()) >= 100:
        return "text"
    area = page.rect.width * page.rect.height or 1
    covered = sum(abs(pymupdf.Rect(i["bbox"])) for i in page.get_image_info())
    return "image_only" if covered / area > 0.2 or len(page.get_drawings()) > 50 else "blank" if not text.strip() else "text"


def _headers(page: dict[str, Any]) -> list[list[Any]]:
    """[level, text] of each heading the layout engine marked on a page (1 is the largest), for cutting a PDF
    that has no usable table of contents (bench/segments.py)."""
    found = [[box.get("header_level") or 1, " ".join(normalize(_box_text(box)).split())]
             for box in page["boxes"] if box["boxclass"] == "section-header"]
    return [h for h in found if 0 < len(h[1]) <= 150 and not NUMBER.match(h[1])]


def extract(path: Path) -> list[dict[str, Any]]:
    """Every page of one PDF: clean text from PyMuPDF's layout engine (reading order, page headers and footers
    left out, tables written row by row under their headers), the raw text (for the table of contents), the
    printed page number, the headings marked on it and a status. Running lines the layout engine misses are
    removed when they repeat at the top or bottom of REPEATS pages."""
    doc_id = hashlib.sha256(path.read_bytes()).hexdigest()
    layout = json.loads(pymupdf4llm.to_json(str(path), use_ocr=False, show_progress=False))["pages"]
    with pymupdf.open(path) as doc:
        raw = [page.get_text() for page in doc]
        lines = [[l for l in text.splitlines() if l.strip()] for text in raw]
        offsets = page_offsets(lines)
        blocks = [_blocks(page) for page in layout]
        edges = Counter(k for page in blocks for _, text in page[:1] + page[-1:] if (k := _key(text)) and len(text) <= 80)
        running = {k for k, n in edges.items() if n >= REPEATS}
        pages = []
        for index, (page, page_blocks, page_layout) in enumerate(zip(doc, blocks, layout), start=1):
            last = len(page_blocks) - 1
            kept = [(kind, text) for i, (kind, text) in enumerate(page_blocks)
                    if not (i in (0, last) and len(text) <= 80 and not SOURCE_NOTE.match(text)
                            and (_key(text) in running or (BARE_INT.match(text) and int(text) - index in offsets)))]
            text = _join([t for _, t in kept])
            status = page_status(page, text)
            pages.append({"doc_id": doc_id, "file_name": path.name, "page": index,
                          "printed": printed_number(lines[index - 1], index, offsets), "text": text, "raw_text": raw[index - 1],
                          "status": status, "garbled": status in LEFT_OUT, "tables": sum(kind == "table" for kind, _ in page_blocks),
                          "headers": _headers(page_layout), "extraction": EXTRACTION})
    # in a PDF mostly in an old font or an Indian script, a page too short to judge alone follows the PDF
    unread = Counter(p["status"] for p in pages if p["status"] in ("legacy_font", "not_english"))
    if unread.total() > sum(p["status"] in ("text", "legacy_font", "not_english") for p in pages) / 2:
        for p in pages:
            words = _latin_words(p["text"])
            if (p["status"] in ("text", "image_only") and len(words) < SCRIPT_WORDS
                    and (INDIC_SCRIPT.search(p["text"]) or any(ODD.search(w) for w in words))):
                p.update(status=unread.most_common(1)[0][0], garbled=True)
    return pages


def outline(path: Path) -> list[list[Any]]:
    """The PDF's own outline (bookmarks): [level, title, page] entries, [] if it has none."""
    with pymupdf.open(path) as doc:
        return doc.get_toc(simple=True)


def pdf_files() -> list[Path]:
    """The PDFs in pdfs/ itself, '.PDF' included; hidden files (macOS '._' copies) left out."""
    if not PDF_DIR.is_dir():
        return []
    return sorted(p for p in PDF_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".pdf" and not p.name.startswith("."))


def load_pages(refresh: bool = False) -> list[dict[str, Any]]:
    """All pages of every PDF in pdfs/, kept in data/pages.jsonl. A PDF is extracted only when it is new, its
    content changed (doc_id) or its pages came from an older extract(); refresh extracts every PDF. The file is
    saved after each PDF, so a stop keeps the ones already done."""
    pdfs = pdf_files()
    folders = [d for d in PDF_DIR.iterdir() if d.is_dir() and not d.name.startswith(".")] if PDF_DIR.is_dir() else []  # linked ones too
    nested = sorted(p.relative_to(PDF_DIR) for d in folders for p in d.rglob("*") if p.suffix.lower() == ".pdf" and p.is_file()
                    and not any(part.startswith(".") for part in p.relative_to(d).parts))
    if nested:
        raise BenchError(f"{len(nested)} PDFs sit in subfolders ({nested[0]}...): move them into {PDF_DIR.name}/ itself, "
                         "with unique names")
    if not pdfs:
        raise BenchError(f"no PDFs in {PDF_DIR}")
    by_pdf: dict[str, list[dict[str, Any]]] = {}
    for p in [] if refresh else read_jsonl(PAGES, missing_ok=True):
        by_pdf.setdefault(p["file_name"], []).append(p)
    names = [path.name for path in pdfs]
    changed = set(by_pdf) != set(names)
    for path in pdfs:
        saved = by_pdf.get(path.name)
        try:  # an empty, truncated, password-protected or unreadable file stops the stage with its name
            if saved and saved[0].get("extraction") == EXTRACTION and saved[0]["doc_id"] == hashlib.sha256(path.read_bytes()).hexdigest():
                continue
            print(f"  extracting {path.name}")
            by_pdf[path.name], changed = extract(path), True
        except Exception as exc:
            raise BenchError(f"{path.name} can't be read ({type(exc).__name__}: {exc}): repair or remove it") from exc
        write_jsonl(PAGES, [p for name in names if name in by_pdf for p in by_pdf[name]])
    pages = [p for name in names for p in by_pdf[name]]
    if changed:
        write_jsonl(PAGES, pages)
    return pages
