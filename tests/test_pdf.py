import json

import pymupdf
import pytest

from bench import pdf
from bench.config import BenchError
from bench.pdf import _box_text, _headers, _join, _table_text, extract, garbled, normalize, script_status


def _pdf(tmp_path, pages=5):
    doc = pymupdf.open()
    for n in range(1, pages + 1):
        page = doc.new_page()
        page.insert_text((72, 40), "Dairy Farming")  # running header
        page.insert_textbox(pymupdf.Rect(72, 100, 520, 160), f"Paragraph one of page {n}.\nFeed {n + 1} kg of hay.")
        page.insert_text((72, 220), "yy")  # stray bullet glyph
        page.insert_textbox(pymupdf.Rect(72, 260, 520, 320), f"Give {n * 10} g of mineral mixture.\nSplit over {n} meals.")
        page.insert_textbox(pymupdf.Rect(72, 400, 520, 440), f"60-{70 + n}")  # a table value at the page edge
        page.insert_text((300, 800), str(n + 8))  # printed page number = PDF page + 8
    path = tmp_path / "book.pdf"
    doc.save(path)
    return path


def test_headers_page_numbers_and_glyphs_go_but_paragraphs_and_table_values_stay(tmp_path):
    page = extract(_pdf(tmp_path))[2]
    assert page["text"] == ("Paragraph one of page 3.\nFeed 4 kg of hay.\n\n"
                            "Give 30 g of mineral mixture.\nSplit over 3 meals.\n\n60-73")
    assert "Dairy Farming" in page["raw_text"] and not page["garbled"] and page["printed"] == 11


def test_garbled_flags_ocr_junk_but_not_tables_or_prose():
    assert garbled("0 CL o c — Z3 0 o -O C 3 l— 0 o c 0 0 p - d .3 0 .E " * 5)
    assert not garbled("34 Delhi - 0.00 NIL 0.00 35 Lakshadweep 3188 2865 - 13 " * 8)
    assert not garbled("Give the calf colostrum within two hours of birth for good immunity. " * 6)


def test_a_table_is_one_line_per_row_and_empty_rows_go():
    table = {"extract": [["Year", "Milk\n(MT)"], [None, ""], ["2023-24", "239.30"]]}
    assert _table_text(table) == "Year | Milk (MT)\n2023-24 | 239.30"


def test_text_is_normalized_and_broken_words_and_sentences_are_joined():
    assert normalize("eﬃcient milk­ production¬ \nrate  high\x07") == "efficient milk production-rate • high"
    box = {"textlines": [{"spans": [{"text": "milk-"}]}, {"spans": [{"text": "production rises"}]}, {"spans": [{"text": "Next"}]}]}
    assert _box_text(box) == "milk-production rises\nNext"
    assert _join(["It rises in", "summer months.", "New block.", "lower case after a stop."]) == \
        "It rises in\nsummer months.\n\nNew block.\n\nlower case after a stop."


def test_old_indian_fonts_and_indian_script_are_marked_but_english_is_not():
    gopika = "Ãkþwyku{kt f]r{ rLkðkhýLke yøkíÞíkk [h{ LkkLke {kuxe çkÄe s Wt{hLkk Ãkþwyku{kt nkuÞ Au. " * 3
    shree = "L$¡qëied, ap¡õa¡V$, kp¡X$ued ap¡õa¡V$, X$pBA¡dp¡r_ed ap¡õa¡V$ hN¡f¡dp„ `Z ap¡õafk_y„ âdpZ OÏ„ S> lp¡e R>¡. " * 3
    lmg = 'JW] N}W VF5TF 5X]VMDF\\ lJIF6 AFN GF ! DlCGF 5KL ;FDFgI ZLT[ VF ZMU YFI K[PXZLZDF\\ pHF"GF ' * 3
    assert script_status(gopika) == script_status(shree) == script_status(lmg) == "legacy_font"
    assert script_status("આ રોગમાં પશુને તાવ આવે છે અને દૂધ ઉત્પાદન ઘટે છે. " * 3) == "not_english"
    assert script_status("पशुओं को साफ पानी दें। " * 5) == "not_english"
    english = ("The pH of milk is 6.6 and IgG antibodies in colostrum protect the calf; give CaCO3 and NaCl as advised "
               "by the McDonald report. Feed 2 kg of concentrate per day to a cow yielding 10 litres. ") * 2
    assert script_status(english) is None and script_status("Gujarat | 12.3 | 14.5 | 2023 | Rs. 4,500 | 32% " * 10) is None
    assert script_status(english + " રસી") is None  # one Gujarati word in an English page
    assert script_status("Õåð ç_äÔýÞ ìäæõÞí ÜëìèÖí " * 10) == "legacy_font"  # an old font read as Latin-1 letters only


def test_in_a_pdf_mostly_in_an_old_font_a_short_page_with_its_junk_is_left_out_too(tmp_path):
    junk = "Ãkþwyku{kt f]r{ rLkðkhýLke yøkíÞíkk [h{ LkkLke {kuxe çkÄe s Wt{hLkk Ãkþwyku{kt nkuÞ Au."
    doc = pymupdf.open()
    for n, text in enumerate((junk * 4, junk * 4, junk * 4, junk, "Mastitis prevention and control in dairy animals"), start=1):
        page = doc.new_page()  # a running header and a page number, or the layout engine takes a lone line for a footer
        page.insert_text((72, 40), "Pashupalan")
        page.insert_textbox(pymupdf.Rect(72, 300, 520, 500), text)
        page.insert_text((300, 800), str(n))
    doc.save(tmp_path / "old.pdf")
    pages = extract(tmp_path / "old.pdf")  # page 4 holds 13 words, too few to judge alone; page 5 is English
    assert [p["status"] for p in pages] == ["legacy_font"] * 4 + ["text"] and [p["garbled"] for p in pages] == [True] * 4 + [False]
    doc = pymupdf.open()  # one old-font page among short English slides: not mostly unreadable, so the slides stay
    for n, text in enumerate((junk * 4, "Normal milk pH is 6.6 to 6.8 in a healthy cow", "Give 50 mL of calcium gel after calving",
                              "Clean and dry the teats before milking", "Strip the first milk into a cup"), start=1):
        page = doc.new_page()
        page.insert_text((72, 40), "Pashupalan")
        page.insert_textbox(pymupdf.Rect(72, 300, 520, 500), text)
        page.insert_text((300, 800), str(n))
    doc.save(tmp_path / "slides.pdf")
    assert [p["status"] for p in extract(tmp_path / "slides.pdf")] == ["legacy_font"] + ["text"] * 4


def test_headings_marked_by_the_layout_engine_are_kept():
    page = {"boxes": [{"boxclass": "section-header", "header_level": 2, "textlines": [{"spans": [{"text": "2.1  Housing"}]}]},
                      {"boxclass": "text", "textlines": [{"spans": [{"text": "Body text."}]}]},
                      {"boxclass": "section-header", "header_level": None, "textlines": [{"spans": [{"text": "12"}]}]}]}
    assert _headers(page) == [[2, "2.1 Housing"]]  # a bare number is not a heading


def test_only_new_changed_or_older_pdfs_are_extracted_and_subfolders_are_refused(monkeypatch):
    def write(name, words):
        doc = pymupdf.open()
        doc.new_page().insert_textbox(pymupdf.Rect(72, 100, 520, 400), f"{words}. Give the calf colostrum early.")
        doc.save(pdf.PDF_DIR / name)

    done = []
    real = pdf.extract
    monkeypatch.setattr(pdf, "extract", lambda path: done.append(path.name) or real(path))
    write("a.pdf", "Alpha")
    write("b.pdf", "Beta")
    assert {p["file_name"] for p in pdf.load_pages()} == {"a.pdf", "b.pdf"} and done == ["a.pdf", "b.pdf"]
    assert pdf.load_pages() and done == ["a.pdf", "b.pdf"]  # nothing changed: nothing extracted
    write("b.pdf", "Gamma")
    assert "Gamma" in next(p["raw_text"] for p in pdf.load_pages() if p["file_name"] == "b.pdf") and done[2:] == ["b.pdf"]
    rows = [json.loads(line) for line in pdf.PAGES.read_text().splitlines()]
    pdf.PAGES.write_text("".join(json.dumps({**r, "extraction": 1}) + "\n" for r in rows))  # saved by an older extract()
    (pdf.PDF_DIR / "b.pdf").unlink()
    assert [p["file_name"] for p in pdf.load_pages()] == ["a.pdf"] and done[3:] == ["a.pdf"]
    assert {json.loads(line)["file_name"] for line in pdf.PAGES.read_text().splitlines()} == {"a.pdf"}  # b's rows gone
    (pdf.PDF_DIR / "more").mkdir()
    write("more/c.pdf", "Delta")
    with pytest.raises(BenchError, match="subfolders"):
        pdf.load_pages()
    (pdf.PDF_DIR / "more" / "c.pdf").unlink()
    (pdf.PDF_DIR / ".Trash").mkdir()
    write(".Trash/old.pdf", "Old")  # hidden folders and macOS '._' copies are skipped
    (pdf.PDF_DIR / "._a.pdf").write_bytes(b"\x00\x05")
    write("B.PDF", "Epsilon")  # any case of '.pdf'
    assert [p["file_name"] for p in pdf.load_pages()] == ["B.PDF", "a.pdf"]
    (pdf.PDF_DIR.parent / "elsewhere").mkdir()
    write("../elsewhere/x.pdf", "Zeta")
    (pdf.PDF_DIR / "library").symlink_to(pdf.PDF_DIR.parent / "elsewhere", target_is_directory=True)
    with pytest.raises(BenchError, match="subfolders"):  # a linked folder is a subfolder too
        pdf.load_pages()
    (pdf.PDF_DIR / "library").unlink()
    (pdf.PDF_DIR / "a.pdf").chmod(0)
    with pytest.raises(BenchError, match="a.pdf can't be read"):  # extracted before, unreadable now
        pdf.load_pages()
    (pdf.PDF_DIR / "a.pdf").chmod(0o644)
    (pdf.PDF_DIR / "c.pdf").write_bytes(b"")
    with pytest.raises(BenchError, match="c.pdf can't be read"):
        pdf.load_pages()


def test_jsonl_rows_holding_unicode_line_separators_read_back_whole():
    rows = [{"raw_text": "a\x85b c d"}, {"raw_text": "next"}]  # the Merck manual has a U+0085 on one page
    pdf.write_jsonl(pdf.PAGES, rows)
    assert pdf.read_jsonl(pdf.PAGES) == rows
