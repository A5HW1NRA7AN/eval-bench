import json

import pytest

from bench import evaluate
from bench.config import BenchError
from bench.evaluate import HELD_OUT, OUTCOMES, answer_right, declined, holds, spans_of, split_of, words_of
from bench.pdf import write_jsonl
from bench.verify import uid

QUOTE = "Give the calf colostrum within two hours of birth so it gets antibodies early."


def test_the_split_holds_out_whole_sections():
    held = [f"book-{n:02d}" for n in range(200) if int(uid(f"book-{n:02d}")[:8], 16) % HELD_OUT == 0]
    assert 0.1 < len(held) / 200 < 0.3
    dev = next(f"book-{n:02d}" for n in range(200) if f"book-{n:02d}" not in held)
    one = {"question_id": f"{held[0]}:q01", "evidence": [{"segment_id": held[0]}]}
    hop = {"question_id": f"{dev}:h01", "evidence": [{"segment_id": dev}, {"segment_id": held[0]}]}  # touches a held-out section
    assert split_of(one) == split_of(hop) == "held-out" and split_of({"question_id": f"{dev}:q01", "evidence": []}) == "dev"


def test_holds_matches_another_systems_text_word_for_word():
    quote = "Aflatoxin M1 in milk should not exceed 0.5 micrograms per kilogram according to the FSSAI regulation of 2011"
    assert holds("... AFLATOXIN M1 in milk should not exceed 0.5 micrograms per kilogram ...", quote)  # a run of 10 words, any case
    assert holds("micrograms per kilogram, according to the FSSAI regulation of 2011.", quote[quote.index("0.5"):])  # the last 10 words
    assert holds("Gujarat 12.3 14.5 2023", "Gujarat | 12.3 | 14.5 | 2023") and not holds("Aflatoxin M1 is found in milk.", quote)


def test_numbers_match_whatever_their_separators_and_units():
    assert words_of("1,500 kg and 1,50,000 litres") == words_of("1500 kg and 150000 litres")
    assert words_of("Give 10kg daily") == words_of("give 10 kg daily") and words_of("247.87") == " 247.87 "
    assert words_of("3,4 days") == " 3 4 days "  # a single digit after the comma is a list, not thousands


def test_answers_are_right_only_with_every_span_and_declines_are_found():
    spans = spans_of("6 Kg dry; 15-20 Kg green fodder")
    assert answer_right("Feed 6 kg dry and 15-20 kg green fodder a day.", spans)
    assert not answer_right("Feed 6 kg dry fodder.", spans) and not answer_right("six kg dry; 15-20 kg green fodder", spans)  # a lower bound
    assert declined("Sorry, I don’t know.", "I don't know") and declined("Not in the documents", "I don't know|not in the documents")
    assert not declined("Feed colostrum early.", "I don't know") and not declined("anything", "")


def _golden(tmp_path, questions):
    path = tmp_path / "golden-qa_general_1pdfs_2026-12-07_abc.json"
    path.write_text(json.dumps({"golden": {"id": "abc", "name": path.stem, "track": "general", "templates": None, "question_set": "qs"},
                                "facts": [], "questions": questions}))
    return path


def _q(u, answer="within two hours of birth", evidence=True, **extra):
    return {"uid": u, "question_id": f"book-01:{u}", "type": "direct", "split": "dev", "question": f"question {u}", "answer": answer,
            "answerable": evidence, "evidence": [{"pdf": "book.pdf", "segment_id": "book-01", "quote": QUOTE}] if evidence else [], **extra}


def test_bench_score_reads_passages_answers_and_used_ranks(isolated):
    golden = _golden(isolated, [_q("u1"), _q("u2", answer="antibodies"), _q("u3"), _q("u4"), _q("u5"), _q("u6", evidence=False, answer=None)])
    results = isolated / "bot.jsonl"
    write_jsonl(results, [
        {"uid": "u1", "passages": [{"text": "Nothing here.", "score": 0.9}, {"text": QUOTE.upper(), "score": 0.8}],
         "answer": "Within two hours of birth.", "used": [2]},                          # right, from the passage holding it
        {"uid": "u2", "passages": [QUOTE], "answer": "Antibodies.", "used": [5]},      # plain text; used rank out of range: dropped
        {"uid": "u3", "passages": [QUOTE.replace("within two hours of birth", "soon")], "answer": "within two hours of birth"},
        {"uid": "u4", "passages": [QUOTE], "answer": "after a day", "used": [1]},      # wrong, though the passage was returned
        {"uid": "u6", "passages": ["Moringa seeds."], "answer": "I don't know"},
        {"uid": "stray", "passages": []}])                                              # u5 has no line: a miss
    folder = evaluate.score_results(results, golden, "bot", "I don't know")
    rows = {r["uid"]: r for r in (json.loads(x) for x in (folder / "results.jsonl").read_text().splitlines())}
    assert rows["u1"]["first_rank"] == 2 and rows["u1"]["outcome"] == OUTCOMES[0] and rows["u1"]["passages"][1]["used"]
    assert rows["u2"]["first_rank"] == 1 and rows["u2"]["used"] == [] and rows["u2"]["outcome"] == OUTCOMES[1]  # right, used none
    assert rows["u3"]["first_rank"] is None and rows["u3"]["outcome"] == OUTCOMES[1]  # the quote's words, but not the answer
    assert rows["u4"]["outcome"] == OUTCOMES[2] and not rows["u5"]["has_line"] and rows["u5"]["hit@10"] == 0.0
    assert rows["u6"]["declined"] and "outcome" not in rows["u6"]
    report = (folder / "report.md").read_text()
    assert "4 of 5 answerable questions have a line" in report and "1 lines with a uid not in the golden set" in report
    assert "| all | 5 | 0.40 | 0.60 | 0.60 | 0.60 | 0.50 |" in report and "1 of 1 were declined" in report
    assert "For 40% of the 5 answerable questions the first passage returned held the answer (between 12% and 77%)" in report
    assert 'How to read it: For "question u1" the first passage holding the answer came 2nd' in report and "## Glossary" in report
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["golden"]["id"] == "abc" and manifest["scoring"]["rule"] == "containment" and folder.name in evaluate.scored_runs()


def test_bench_score_refuses_repeated_or_unknown_lines(isolated):
    golden = _golden(isolated, [_q("u1")])
    results = isolated / "twice.jsonl"
    write_jsonl(results, [{"uid": "u1", "passages": []}, {"uid": "u1", "passages": []}])
    with pytest.raises(BenchError, match="more than once"):
        evaluate.score_results(results, golden)
    write_jsonl(results, [{"uid": "other", "passages": []}])
    with pytest.raises(BenchError, match="no line matches"):
        evaluate.score_results(results, golden)
    with pytest.raises(BenchError, match="not a golden set"):
        evaluate.score_results(results, results)


def test_compare_matches_runs_by_content_id_keeps_sets_apart_and_tests_the_change(isolated):
    def row(u, hit, **extra):
        return {"uid": u, "question_id": f"s:{u}", "type": "direct", "question": u, "answerable": True, "hit@1": hit, "hit@10": hit, "rr": hit, **extra}
    for name, hits, manifest in (("20261101-old", (1.0, 0.0), {"test_set": "old"}),
                                 ("20261102-new", (1.0, 1.0), {"golden": {"id": "new"}, "scoring": {"rule": "containment"}})):
        (evaluate.RUNS / name).mkdir(parents=True)
        (evaluate.RUNS / name / "manifest.json").write_text(json.dumps(manifest))
        write_jsonl(evaluate.RUNS / name / "results.jsonl", [row("u1", hits[0]), row("u2", hits[1]), row(f"only-{name}", 1.0),
                                                             row("t1", 1.0, template="animal_care")])
    (evaluate.RUNS / "hand-named").mkdir()
    write_jsonl(evaluate.RUNS / "hand-named" / "results.jsonl", [])
    text = evaluate.compare("20261101-old", "20261102-new")
    assert "scored by chunk position (bench evaluate, before 2026-12)" in text and "scored by containment" in text
    assert "answerable questions in both: 3; only in 20261101-old: 1; only in 20261102-new: 1" in text
    assert "| general | all | 2 | hit@10 | 0.50 | 1.00 | 0.50 | 1.000 |" in text and "| templates | all | 1 | hit@1 |" in text
    assert "## Found in the top 10 by 20261102-new only: 1\n\n- s:u2 (general direct)" in text
    assert evaluate.runs() == ["20261101-old", "20261102-new"] and evaluate.scored_runs() == ["20261102-new"]
    assert evaluate.mcnemar([0.0] * 10, [1.0] * 10) < 0.01 and evaluate.mcnemar([1.0, 0.0], [0.0, 1.0]) == 1.0


def test_plain_words_for_the_numbers():
    from bench.evaluate import BUCKETS, between, bucket, hit_curve, ordinal, worked_example
    assert [bucket(r) for r in (1, 2, 3, 4, 5, 6, 10, 11, None)] == [BUCKETS[0], BUCKETS[1], BUCKETS[1], BUCKETS[2], BUCKETS[2],
                                                                    BUCKETS[3], BUCKETS[3], BUCKETS[4], BUCKETS[4]]
    rows = [{"question": "When?", "first_rank": 2}, {"question": "How much?", "first_rank": 1}, {"question": "Who?", "first_rank": None}]
    curve = hit_curve(rows)
    assert [round(c["rate"], 2) for c in curve[:3]] == [0.33, 0.67, 0.67] and curve[-1]["n"] == 3 and curve[0]["low"] < 0.33 < curve[0]["high"]
    assert between(0.8812, 0.9649) == "between 88% and 96%" and [ordinal(n) for n in (1, 2, 3, 4, 11, 22)] == ["1st", "2nd", "3rd", "4th", "11th", "22nd"]
    assert worked_example(rows) == ('For "When?" the first passage holding the answer came 2nd, so it counts for hit@3, hit@5, hit@10 but not '
                                    "hit@1; its reciprocal rank is 1/2 = 0.50. hit@k is the share of questions that count, and MRR the mean "
                                    "of these reciprocal ranks.")
    assert worked_example([rows[2]]).endswith("its reciprocal rank is 0.") and worked_example([]) is None
