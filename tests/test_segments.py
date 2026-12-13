import unicodedata

import pytest

from bench import segments
from bench.config import BenchError
from bench.segments import (
    BOILERPLATE,
    TocEntry,
    heading_path,
    keep_valid,
    label,
    locate,
    normalize,
    page_at,
    parts,
    segment_pdf,
    sentences,
)

SENT = "Give the calf colostrum within two hours of birth for good immunity. "  # 69 chars


def _pages(n=30, headings=None):
    headings = headings or {}
    return [{"doc_id": "d" * 64, "file_name": "book.pdf", "page": i, "printed": i, "garbled": False,
             "raw_text": f"{headings.get(i, 'body')}\n{SENT * 3}", "text": f"{headings.get(i, 'body')}\n\n{SENT * 3}"}
            for i in range(1, n + 1)]


def test_titles_must_be_in_the_toc_text_and_pages_never_go_back():
    toc = "Contents\n1 Breeds of Cattle ........ 1\n2 Housing ..... 14\n3 Feeding ..... 9"
    entries = [TocEntry(number="1", title="Breeds of Cattle", printed_page=1, level=1),
               TocEntry(number="x", title="Invented chapter", printed_page=5, level=1),
               TocEntry(number="2", title="Housing", printed_page=14, level=0),
               TocEntry(number="1", title="Breeds of Cattle", printed_page=1, level=1),  # repeats a used line
               TocEntry(number="3", title="Feeding", printed_page=9, level=1)]  # page goes backwards
    kept = keep_valid(entries, toc)
    assert [e.title for e in kept] == ["Breeds of Cattle", "Housing"] and kept[1].level == 1
    assert normalize("Maize……… 6") == "maize 6"


def test_offset_is_found_from_titles_in_the_body():
    pages = _pages(headings={9: "Breeds of Cattle", 16: "Feeding Pregnant Animals", 22: "Housing of Dairy Animals"})
    entries = [TocEntry(number="1", title="Breeds of Cattle", printed_page=1, level=1),
               TocEntry(number="2", title="Feeding Pregnant Animals", printed_page=8, level=1),
               TocEntry(number="3", title="Housing of Dairy Animals", printed_page=14, level=1)]
    agreement, placed = locate(entries, pages, after=3)
    assert agreement == 1.0 and [start for _, start in placed] == [9, 16, 22]


def test_moved_entries_return_to_toc_order_and_unpaged_ones_are_found_by_their_heading():
    toc = ("Contents\nPART – I : PREVALENCE\n1.0 Executive summary 4\nPART – II : CONTROL\n9.0 Use of binders 16\n"
           "IV LIST OF TABLES\nV LIST OF FIGURES\nGLOSSARY\nPART-III : Frequently asked questions")
    as_parsed = [TocEntry(number="1.0", title="Executive summary", printed_page=4, level=2),  # the model moved the Part labels
                 TocEntry(number="PART – I : PREVALENCE", title="PREVALENCE", printed_page=None, level=1),
                 TocEntry(number="9.0", title="Use of binders", printed_page=16, level=2),
                 TocEntry(number="PART – II : CONTROL", title="CONTROL", printed_page=None, level=1),
                 TocEntry(number="IV", title="LIST OF TABLES", printed_page=None, level=1),  # no heading: follows 9.0
                 TocEntry(number="V", title="LIST OF FIGURES", printed_page=None, level=1),  # no heading: dropped
                 TocEntry(number="", title="GLOSSARY", printed_page=None, level=1),
                 TocEntry(number="PART-III", title="Frequently asked questions", printed_page=None, level=1)]
    kept = keep_valid(as_parsed, toc)
    assert [label(e) for e in kept] == ["PART – I : PREVALENCE", "1.0 Executive summary", "PART – II : CONTROL",
                                        "9.0 Use of binders", "IV LIST OF TABLES", "V LIST OF FIGURES", "GLOSSARY",
                                        "PART-III Frequently asked questions"]
    pages = _pages(headings={4: "PART – I\nPREVALENCE", 5: "Executive summary", 16: "PART – II\nCONTROL",
                             17: "Use of binders", 25: "GLOSSARY", 28: "PART-III\nFREQUENTLY ASKED\nQUESTIONS (FAQs)"})
    _, placed = locate(kept, pages, after=3)
    assert [(e.title, start) for e, start in placed] == [
        ("PREVALENCE", 4), ("Executive summary", 5), ("CONTROL", 16), ("Use of binders", 17), ("LIST OF TABLES", 18),
        ("GLOSSARY", 25), ("Frequently asked questions", 28)]


def test_segments_follow_top_level_entries_and_mark_boilerplate(monkeypatch):
    pages = _pages(headings={3: "Contents", 9: "Breeds of Cattle", 11: "Indigenous breeds", 16: "Annexure-I Semen Banks",
                             20: "Milk tables"})
    pages[2]["raw_text"] = "Contents\n" + "\n".join(f"Entry {i} ........ {i}" for i in range(10))
    pages[28]["printed"] = pages[29]["printed"] = None  # unnumbered covers at the end
    toc = [TocEntry(number="1", title="Breeds of Cattle", printed_page=1, level=1),
           TocEntry(number="1.1", title="Indigenous breeds", printed_page=3, level=2),
           TocEntry(number="Annexure-I", title="Semen Banks", printed_page=8, level=1),
           TocEntry(number="SECTION-I", title="Milk tables", printed_page=12, level=1)]  # after an annexure: back matter
    monkeypatch.setattr(segments, "read_toc", lambda name, text, dropped=None: toc)
    found = segment_pdf(pages)
    assert [(s["title"], s["pages"], s["use_for_questions"]) for s in found] == [
        ("Front matter", [1, 8], False), ("1 Breeds of Cattle", [9, 15], True), ("Annexure-I Semen Banks", [16, 19], False),
        ("SECTION-I Milk tables", [20, 28], False), ("Covers", [29, 30], False)]
    assert heading_path(found[1], 12) == "1 Breeds of Cattle > 1.1 Indigenous breeds"
    for s in found:  # page_spans point at each page's text inside the segment
        assert all(s["text"][ps["start"] : ps["end"]] == pages[ps["page"] - 1]["text"] for ps in s["page_spans"])


def test_big_segments_split_at_paragraphs_with_context_and_headings(monkeypatch):
    pages = _pages(headings={9: "Breeds of Cattle", 11: "Indigenous breeds"})
    toc = [TocEntry(number="1", title="Breeds of Cattle", printed_page=1, level=1),
           TocEntry(number="1.1", title="Indigenous breeds", printed_page=3, level=2),
           TocEntry(number="2", title="Housing", printed_page=40, level=1)]
    monkeypatch.setattr(segments, "read_toc", lambda name, text, dropped=None: toc)
    pages[2]["raw_text"] = "Contents\n" + "\n".join(f"Entry {i} ........ {i}" for i in range(10))
    seg = next(s for s in segment_pdf(pages) if s["title"] == "1 Breeds of Cattle")
    cut = parts(seg, max_chars=700)
    assert len(cut) > 3 and cut[0]["context"] == "" and cut[1]["context"]
    assert all(len(p["text"]) <= 700 for p in cut)
    assert cut[-1]["heading"] == "1 Breeds of Cattle > 1.1 Indigenous breeds"
    assert parts(seg, max_chars=10**9)[0]["text"] == seg["text"].strip()  # a small segment is one part


def test_an_unpaged_entry_is_never_placed_past_the_next_paged_one():
    entries = [TocEntry(number="1", title="Breeds of Cattle", printed_page=1, level=1),
               TocEntry(number="", title="Summary", printed_page=None, level=1),  # its title line only appears much later
               TocEntry(number="2", title="Housing of Dairy Animals", printed_page=8, level=1)]
    pages = _pages(headings={9: "Breeds of Cattle", 16: "Housing of Dairy Animals", 25: "Summary"})
    _, placed = locate(entries, pages, after=3)
    assert [(e.title, start) for e, start in placed] == [("Breeds of Cattle", 9), ("Housing of Dairy Animals", 16)]


def test_boilerplate_titles_are_matched_at_their_start():
    assert all(BOILERPLATE.match(t) for t in ("VI GLOSSARY", "8. References", "Annexure-I Semen Banks", "IV LIST OF TABLES"))
    assert not any(BOILERPLATE.match(t) for t in ("5 Temperature Humidity Index", "Mineral contents of feeds"))


def test_a_title_wrapped_around_its_page_number_is_kept():
    toc = "3. Managing Dairy Animals for Optimum Productivity 46\nand Health\n4. Housing 58"
    entry = TocEntry(number="3", title="Managing Dairy Animals for Optimum Productivity and Health", printed_page=46, level=1)
    assert keep_valid([entry], toc) == [entry]


def test_sentences_are_numbered_by_paragraph_and_point_into_the_text():
    text = ("1. \nWhat is the limit?\n\nBIS has set 20 µg/kg (ppb) for feed, e.g. cattle feed. The FDA set the \n"
            "same limit. Dr. Rao agrees.\n\nIt peaks after 24 hrs. Clearance takes 4 days.")
    found = sentences(text)
    cut = {s["id"]: text[s["start"] : s["end"]] for s in found}
    assert list(cut) == ["p1.s1", "p2.s1", "p2.s2", "p2.s3", "p3.s1", "p3.s2"]
    assert cut["p1.s1"] == "1. \nWhat is the limit?"  # a list number is not a sentence end
    assert cut["p2.s1"] == "BIS has set 20 µg/kg (ppb) for feed, e.g. cattle feed."  # nor is "e.g."
    assert cut["p2.s3"] == "Dr. Rao agrees." and cut["p3.s2"] == "Clearance takes 4 days."


def test_one_misread_page_number_drops_only_that_entry():
    toc = "1 Breeds 1\n2 Feeding 5\n3 Housing & Hygiene 900\n4 Health 9\n5 Records 14"
    entries = [TocEntry(number=str(n), title=t, printed_page=p, level=1)
               for n, (t, p) in enumerate([("Breeds", 1), ("Feeding", 5), ("Housing and Hygiene", 900), ("Health", 9),
                                           ("Records", 14)], start=1)]
    dropped = []
    assert [e.title for e in keep_valid(entries, toc, dropped)] == ["Breeds", "Feeding", "Health", "Records"]
    assert dropped and "Housing" in dropped[0]  # "&" in the TOC matches "and" in the parse


def test_indian_abbreviations_do_not_end_a_sentence_but_a_danda_does():
    text = "Pay Rs. 500 to the Govt. of India through the Distt. office. Then wait.\n\nपहला वाक्य। दूसरा वाक्य।"
    assert [text[s["start"] : s["end"]] for s in sentences(text)] == [
        "Pay Rs. 500 to the Govt. of India through the Distt. office.", "Then wait.", "पहला वाक्य।", "दूसरा वाक्य।"]


def test_page_at_counts_a_separator_with_the_page_before():
    seg = {"pages": [3, 4], "page_spans": [{"page": 3, "start": 0, "end": 10}, {"page": 4, "start": 12, "end": 20}]}
    assert [page_at(seg, pos) for pos in (0, 9, 11, 12, 19)] == [3, 3, 3, 4, 4]


def test_a_long_chapter_is_split_at_its_sections_and_short_ones_are_grouped(monkeypatch):
    pages = _pages(headings={9: "Breeds of Cattle", 11: "Exotic breeds", 12: "Crossbreds", 16: "Buffaloes", 22: "Housing"})
    pages[2]["raw_text"] = "Contents\n" + "\n".join(f"Entry {i} ........ {i}" for i in range(10))
    toc = [TocEntry(number="1", title="Breeds of Cattle", printed_page=1, level=1),
           TocEntry(number="1.1", title="Exotic breeds", printed_page=3, level=2),
           TocEntry(number="1.2", title="Crossbreds", printed_page=4, level=2),
           TocEntry(number="1.3", title="Buffaloes", printed_page=8, level=2),
           TocEntry(number="2", title="Housing", printed_page=14, level=1)]
    monkeypatch.setattr(segments, "read_toc", lambda name, text, dropped=None: toc)
    monkeypatch.setattr(segments, "SPLIT_CHARS", 1_000)
    monkeypatch.setattr(segments, "MIN_PIECE", 300)  # one page holds ~220 characters
    report = {}
    found = {s["segment_id"]: (s["title"], s["pages"]) for s in segment_pdf(pages, report) if s["title"].startswith("1 ")}
    assert found == {"book-01-1": ("1 Breeds of Cattle", [9, 10]),
                     "book-01-2": ("1 Breeds of Cattle > 1.1 Exotic breeds", [11, 15]),  # one short page takes the next section
                     "book-01-3": ("1 Breeds of Cattle > 1.3 Buffaloes", [16, 21])}
    assert report["segmented_by"] == "TOC" and report["agreement"] == 1.0 and report["placed"] == 5


def test_many_short_sections_do_not_collapse_back_into_one(monkeypatch):
    monkeypatch.setattr(segments, "MIN_PIECE", 500)
    pages = _pages()[8:20]  # 12 pages of ~220 characters, a section on each
    headings = [{"title": "5 Tables", "level": 1, "page": 9}] + [{"title": f"Table {n}", "level": 2, "page": n} for n in range(10, 21)]
    make = lambda sid, title, piece, heads: {"segment_id": sid, "pages": [piece[0]["page"], piece[-1]["page"]],
                                             "text": "".join(p["text"] for p in piece)}
    pieces = segments._split("book-05", pages, headings, make)
    assert [p["pages"] for p in pieces] == [[9, 11], [12, 14], [15, 17], [18, 20]]


def test_ids_stay_apart_for_names_that_are_not_plain_ascii_and_repeats_stop_the_stage(monkeypatch):
    assert segments.pdf_id("9. Handbook-of-Good-Dairy.pdf") == "9-handbook-of-good-dairy"  # as before
    a, b = segments.pdf_id("KU-ગળસુંઢો.pdf"), segments.pdf_id("KU-રસીકરણ.pdf")
    assert a.startswith("ku-") and b.startswith("ku-") and a != b and segments.pdf_id("આદર્શ પશુપાલન.pdf").startswith("pdf-")
    assert segments.pdf_id("Café.pdf") == segments.pdf_id(unicodedata.normalize("NFD", "Café.pdf"))  # the name, however spelt
    two = [{**p, "file_name": name} for name in ("Book A.pdf", "book_a.pdf") for p in _pages(n=4)]
    monkeypatch.setattr(segments, "load_pages", lambda refresh=False: two)
    with pytest.raises(BenchError, match="rename one of Book A.pdf, book_a.pdf"):
        segments.run_segments()


def _cut(monkeypatch, pages, outline=None):
    monkeypatch.setattr(segments, "SPLIT_CHARS", 1_000)  # one page holds ~220 characters
    monkeypatch.setattr(segments, "MIN_PIECE", 600)  # above MIN_TEXT, as in real runs
    monkeypatch.setattr(segments, "MAX_SECTION_CHARS", 2_000)
    report = {}
    found = segment_pdf(pages, report, outline)
    for s in found:  # every page in exactly one segment, and none used is too long
        assert all(s["text"][ps["start"] : ps["end"]] == pages[ps["page"] - 1]["text"] for ps in s["page_spans"])
    assert sorted(ps["page"] for s in found for ps in s["page_spans"]) == [p["page"] for p in pages]
    assert all(len(s["text"]) <= 2_000 for s in found if s["use_for_questions"])
    return report["segmented_by"], [(s["title"], s["pages"], s["use_for_questions"]) for s in found]


def test_without_a_toc_a_pdf_is_cut_along_its_outline_then_its_headings_then_runs_of_pages(monkeypatch):
    outline = [[1, "Breeds", 3], [2, "Exotic breeds", 6], [3, "Too deep", 7], [1, "Feeding", 12], [1, "Index", 28]]
    way, found = _cut(monkeypatch, _pages(), outline)
    assert way == "outline" and found == [
        ("Front matter", [1, 2], False), ("Breeds", [3, 5], True), ("Breeds > Exotic breeds", [6, 11], True),
        ("Feeding (pages 12-15)", [12, 15], True), ("Feeding (pages 16-19)", [16, 19], True),
        ("Feeding (pages 20-23)", [20, 23], True), ("Feeding (pages 24-27)", [24, 27], True), ("Index", [28, 30], False)]
    pages = _pages()
    for page, level, title in ((4, 1, "Chapter A"), (7, 2, "Sub A"), (8, 3, "Too deep"), (12, 1, "Chapter B"), (13, 1, "Chapter B"),
                               (20, 1, "Chapter C"), (24, 2, "References")):
        pages[page - 1]["headers"] = [[level, title]]
    way, found = _cut(monkeypatch, pages)
    assert way == "headings" and found == [  # levels are ignored: "Sub A" takes the short "Too deep" piece after it
        ("Front matter", [1, 3], False), ("Chapter A", [4, 6], True), ("Sub A", [7, 11], True),
        ("Chapter B", [12, 19], True), ("Chapter C", [20, 23], True), ("References", [24, 30], False)]  # "Chapter B" on page 13 counts once
    way, found = _cut(monkeypatch, _pages())
    assert way == "pages" and [p for _, p, _ in found] == [[1, 4], [5, 8], [9, 12], [13, 16], [17, 20], [21, 24], [25, 30]]
    assert _cut(monkeypatch, _pages(n=4)) == ("whole PDF", [("book", [1, 4], True)])


def test_short_pieces_along_layout_headings_are_joined_but_never_with_boilerplate(monkeypatch):
    pages = _pages()
    for page in pages:
        page["headers"] = [[1, "References" if page["page"] == 16 else f"Class {page['page']}"]]
    way, found = _cut(monkeypatch, pages)  # a page holds ~214 characters, MIN_PIECE is 600: three pages a piece
    assert way == "headings" and [(t, p) for t, p, _ in found] == [
        ("Class 1", [1, 3]), ("Class 4", [4, 6]), ("Class 7", [7, 9]), ("Class 10", [10, 12]), ("Class 13", [13, 15]),
        ("References", [16, 16]), ("Class 17", [17, 19]), ("Class 20", [20, 22]), ("Class 23", [23, 25]), ("Class 26", [26, 30])]
    assert [u for t, _, u in found if t == "References"] == [False]


def _section(sid, name, text):
    return {"segment_id": sid, "file_name": name, "text": text, "use_for_questions": True}


def test_a_section_repeating_another_pdf_is_left_out_and_each_pdf_keeps_to_its_budget():
    text = lambda tag: " ".join(f"{tag}{i}" for i in range(400))  # 400 words no other text shares
    found = [_section("big-1", "big.pdf", text("a")), _section("big-2", "big.pdf", text("b")), _section("big-3", "big.pdf", text("c")),
             _section("small-1", "small.pdf", text("a")), _section("small-2", "small.pdf", " ".join(text("a").split()[:200] + text("d").split()[200:])),
             _section("twin2-1", "twin2.pdf", text("e")), _section("twin1-1", "twin1.pdf", text("e"))]
    segments.left_out(found, budget=0)
    gone = {s["segment_id"]: s.get("left_out") for s in found if not s["use_for_questions"]}
    assert gone == {"small-1": "duplicate of big.pdf", "twin2-1": "duplicate of twin1.pdf"}  # of equal twins, the first name stays
    budget, out = len(text("a")) + len(text("b")) + 10, []
    for _ in range(2):  # the same section every time: the order is a hash of the id
        again = [_section(f"big-{n}", "big.pdf", text(tag)) for n, tag in enumerate("abc", start=1)]
        segments.left_out(again, budget)
        out.append([(s["segment_id"], s["left_out"]) for s in again if not s["use_for_questions"]])
    assert out[0] == out[1] and len(out[0]) == 1 and out[0][0][1] == "over the PDF's budget"


def test_a_toc_that_cut_its_pdf_is_kept_so_a_rerun_on_any_model_cuts_the_same_way(monkeypatch):
    calls, answer = [], []
    monkeypatch.setattr(segments.llm, "agent", lambda *args: None)
    monkeypatch.setattr(segments.llm, "call", lambda *args, **kwargs: calls.append(1) or segments.TocEntries(entries=list(answer)))
    pages = _pages(headings={9: "Breeds", 16: "Feeding", 22: "Housing"})
    pages[2]["raw_text"] = "Contents\n" + "\n".join(f"{t} ........ {n}" for t, n in (("Breeds", 1), ("Feeding", 8), ("Housing", 14), *(
        (f"Part {i}", i) for i in range(6))))
    answer[:] = [TocEntry(number="", title=t, printed_page=n, level=1) for t, n in (("Breeds", 1), ("Feeding", 8))]
    report = {}
    segment_pdf(pages, report)  # a night-time model reads two entries: too few to cut the PDF, so nothing is kept
    assert report["segmented_by"] != "TOC" and not segments.TOCS.exists()
    answer.append(TocEntry(number="", title="Housing", printed_page=14, level=1))
    segment_pdf(pages, report)  # the next model reads all three: kept
    assert report["segmented_by"] == "TOC" and len(calls) == 2 and len(segments.TOCS.read_text().splitlines()) == 1
    answer.clear()
    segment_pdf(pages, report)  # later runs, on any model, use the kept parse and ask nothing
    assert report["segmented_by"] == "TOC" and len(calls) == 2


def test_headings_of_any_level_cut_the_body_and_annexures_marked_above_it_are_left_out(monkeypatch):
    pages = _pages()
    for page, level, title in ((5, 2, "Chapter 1"), (10, 2, "Chapter 2"), (12, 1, "Figure 2 Ear tag applicator"), (15, 2, "Chapter 3"),
                               (17, 1, "Anim Sci 1971; 41:1008-1010."), (19, 1, "References"), (20, 1, "Annexure - I"),
                               (25, 1, "Annexure - II"), (28, 1, "Breed data of 2019")):
        pages[page - 1]["headers"] = [[level, title]]
    way, found = _cut(monkeypatch, pages)  # a caption and a reference line cut nothing
    assert way == "headings" and [(t, p, u) for t, p, u in found if t != "Front matter"] == [
        ("Chapter 1", [5, 9], True), ("Chapter 2", [10, 14], True), ("Chapter 3", [15, 18], True), ("References", [19, 19], False),
        ("Annexure - I", [20, 24], False), ("Annexure - II", [25, 27], False),
        ("Breed data of 2019", [28, 30], False)]  # the first annexure after the body ends it, even after a short References


def test_section_99_never_takes_the_covers_id(monkeypatch):
    pages = _pages(n=105)
    for p in pages:
        p["headers"] = [[1, f"Topic {p['page']}"]]
    for p in pages[103:]:
        p["printed"] = None  # two unnumbered pages at the end: the covers
    monkeypatch.setattr(segments, "SPLIT_CHARS", 1_000)
    monkeypatch.setattr(segments, "MIN_PIECE", 100)  # a page holds ~220 characters: a section a page
    ids = {s["title"]: s["segment_id"] for s in segment_pdf(pages)}
    assert len(ids) == 104 and ids["Covers"] == "book-99" and ids["Topic 99"] == "book-100" and ids["Topic 98"] == "book-98"


def test_an_outline_skips_a_lone_root_and_bookmarks_on_the_covers_and_needs_three_start_pages(monkeypatch):
    pages = _pages(n=20)
    for p in pages[18:]:
        p["printed"] = None  # pages 19-20 are covers
    outline = [[1, "Book title", 1], [2, "Breeds", 3], [2, "Feeding", 8], [2, "Housing", 13], [2, "Back cover", 19]]
    way, found = _cut(monkeypatch, pages, outline)
    assert way == "outline" and found == [("Front matter", [1, 2], False), ("Breeds", [3, 7], True), ("Feeding", [8, 12], True),
                                          ("Housing", [13, 18], True), ("Covers", [19, 20], False)]
    same_page = [[1, "Preface", 1], [1, "Chapter 1", 1], [1, "Chapter 2", 1], [1, "Index", 1]]
    assert _cut(monkeypatch, _pages(), same_page)[0] == "pages"


def test_without_a_toc_the_pages_before_page_1_are_front_matter(monkeypatch):
    pages = _pages()
    for p in pages:
        p["printed"] = p["page"] - 4 if p["page"] > 4 else None  # page 5 is printed 1
    for page, title in ((1, "Annual Report 2023"), (3, "F O R E W O R D"), (4, "C O N T E N T S"), (7, "Chapter 1"), (12, "Chapter 2"),
                        (18, "Chapter 3"), (24, "Chapter 4")):
        pages[page - 1]["headers"] = [[1, title]]
    way, found = _cut(monkeypatch, pages)  # the body starts on page 5, before its first heading: the PDF's name heads it
    assert way == "headings" and found == [("Front matter", [1, 4], False), ("book", [5, 11], True), ("Chapter 2", [12, 17], True),
                                           ("Chapter 3", [18, 23], True), ("Chapter 4", [24, 30], True)]
    named = [{**p, "file_name": "Annexure 5 guidelines.pdf"} for p in pages]  # a name that reads as back matter
    assert _cut(monkeypatch, named)[1][1] == ("Text of Annexure 5 guidelines", [5, 11], True)
    late = _pages()
    for p in late:
        p["printed"] = p["page"] - 19 if p["page"] > 19 else None  # only pages from 20 on are numbered
    assert segments.body_start(pages, []) == 5 and segments.body_start(late, []) == 1  # never over a third of the PDF
    guide = _pages()  # an unnumbered body, then annexures numbered from 1: no sign of front matter, so no front matter
    for p in guide:
        p["printed"] = p["page"] - 10 if p["page"] > 10 else None
    for page, title in ((2, "Scope"), (6, "Procedure"), (11, "Annexure I"), (21, "Annexure II")):
        guide[page - 1]["headers"] = [[1, title]]
    assert segments.body_start(guide, []) == 1 and segments.body_start(guide, [[1, "Copyright", 1]]) == 11
    assert segments._heading("F O R E W O R D") == "FOREWORD" and segments.BOILERPLATE.search("FOREWORD")
    assert segments._heading("Fig. 3") is segments._heading("Box IV: Key points") is None
    assert segments._heading("Table-1 Breeds") is segments._heading("Theriogenology 2005;64:1234-45.") is None
    kept = ("Tables of feed values", "Growth during 2010-2015", "Vitamin A and B", "Session 2: 10-12", "Chapter 3: 1990-2000", "Boxing")
    assert [segments._heading(t) for t in kept] == list(kept)


def test_a_toc_entry_without_a_page_or_a_heading_is_placed_only_if_it_is_back_matter():
    pages = _pages(headings={9: "Breeds", 11: "Exotic", 16: "Feeding", 18: "Rations"})
    entries = [TocEntry(number="1", title="Breeds", printed_page=1, level=1), TocEntry(number="1.1", title="Exotic", printed_page=3, level=2),
               TocEntry(number="2", title="Feeding", printed_page=8, level=1), TocEntry(number="2.1", title="Rations", printed_page=10, level=2),
               TocEntry(number="", title="Contributors", printed_page=None, level=1),  # dropped, as before: not a table annex
               TocEntry(number="", title="Glossary", printed_page=None, level=1)]
    _, placed = segments.locate(entries, pages, 0)
    assert [(e.title, start) for e, start in placed] == [("Breeds", 9), ("Exotic", 11), ("Feeding", 16), ("Rations", 18), ("Glossary", 19)]


def test_a_larger_budget_only_adds_sections_and_a_copy_the_budget_left_out_keeps_its_twin():
    text = lambda tag, n: " ".join(f"{tag}{i}" for i in range(n))
    sizes = dict(zip("abcdefgh", (400, 100, 300, 200, 500, 150, 250, 350)))
    book = lambda: [_section(f"big-{tag}", "big.pdf", text(tag, n)) for tag, n in sizes.items()]

    def used(budget, extra=()):
        found = book() + list(extra)
        segments.left_out(found, budget)
        return found, {s["segment_id"] for s in found if s["use_for_questions"]}

    taken = [used(budget)[1] for budget in range(1_000, 20_000, 500)]
    assert all(a <= b for a, b in zip(taken, taken[1:])) and taken[0] and taken[-1] == {f"big-{t}" for t in sizes}
    found, _ = used(5_000)
    over = next(s["text"] for s in found if s.get("left_out") == "over the PDF's budget")
    kept = next(s["text"] for s in found if s["use_for_questions"])
    found, _ = used(5_000, [_section("small-1", "small.pdf", over), _section("small-2", "small.pdf", kept)])
    assert {s["segment_id"]: s.get("left_out") for s in found if s["file_name"] == "small.pdf"} == {
        "small-1": None, "small-2": "duplicate of big.pdf"}


def test_page_runs_keep_the_headings_in_force_and_never_pass_the_cap(monkeypatch):
    monkeypatch.setattr(segments, "SPLIT_CHARS", 1_000)
    monkeypatch.setattr(segments, "MIN_PIECE", 600)
    monkeypatch.setattr(segments, "MAX_SECTION_CHARS", 2_000)
    make = lambda sid, title, piece, heads: {"pages": [piece[0]["page"], piece[-1]["page"]], "headings": [h["title"] for h in heads]}
    heads = [{"title": "1 Dairy", "level": 1, "page": 1}, {"title": "1.1 Calves", "level": 2, "page": 2},
             {"title": "1.2 Heifers", "level": 2, "page": 9}]
    runs = segments._windows("book-01", "1 Dairy", _pages(n=12), heads, make)  # four pages of ~220 characters a run
    assert runs == [{"pages": [1, 4], "headings": ["1 Dairy", "1.1 Calves"]}, {"pages": [5, 8], "headings": ["1 Dairy", "1.1 Calves"]},
                    {"pages": [9, 12], "headings": ["1 Dairy", "1.1 Calves", "1.2 Heifers"]}]
    big = _pages(n=3)
    big[1]["text"], big[2]["text"] = "x" * 1_900, "y" * 300  # a short last run doesn't join a run it would take past the cap
    assert [r["pages"] for r in segments._windows("b", "B", big, [], make)] == [[1, 1], [2, 2], [3, 3]]


def test_dropped_front_bookmarks_leave_the_body_its_own_levels(monkeypatch):
    pages = _pages()
    for p in pages:
        p["printed"] = p["page"] - 4 if p["page"] > 4 else None  # page 5 is printed 1
    outline = [[1, "Cover", 1], [1, "Copyright", 2], [1, "Foreword", 3], [1, "Dairy Animal Care", 5], [2, "1 Breeds", 5],
               [2, "2 Feeding", 11], [2, "3 Housing", 17], [2, "Index", 25]]
    way, found = _cut(monkeypatch, pages, outline)  # the root left alone is the title: its chapters are the top level
    assert way == "outline" and found == [("Front matter", [1, 4], False), ("1 Breeds", [5, 10], True), ("2 Feeding", [11, 16], True),
                                          ("3 Housing", [17, 24], True), ("Index", [25, 30], False)]


def test_matter_words_for_bookmarks_and_headings_leave_a_toc_cut_as_it_was():
    assert all(BOILERPLATE.search(t) for t in ("Front Cover", "Cover", "Table of Contents", "Back Matter", "Front matter"))
    assert not BOILERPLATE.search("Cover crops for fodder") and segments.END_MATTER.match("Back Matter")
    assert segments.END_MATTER.match("8. Index") and not segments.END_MATTER.match("1.15 Annexure-I Drugs usage in ruminants")
    heads = [{"title": t, "level": 1, "page": n} for t, n in (("1 Breeds", 1), ("2 Copyright and patents", 11), ("3 Housing", 21))]
    assert [s["use_for_questions"] for s in segments._along(_pages(), heads, 30, "book")] == [True, True, True]


def test_a_short_last_run_never_joins_past_the_cap_with_its_separators(monkeypatch):
    monkeypatch.setattr(segments, "SPLIT_CHARS", 1_000)
    monkeypatch.setattr(segments, "MIN_PIECE", 600)
    monkeypatch.setattr(segments, "MAX_SECTION_CHARS", 2_000)
    pages = _pages(n=4)
    pages[1]["text"], pages[2]["text"], pages[3]["text"] = "x" * 1_700, "y" * 150, "z" * 148  # 1,998 characters, 2,002 joined
    make = lambda sid, title, piece, heads: [piece[0]["page"], piece[-1]["page"]]
    assert segments._windows("b", "B", pages, [], make) == [[1, 1], [2, 2], [3, 4]]
