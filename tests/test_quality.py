"""`bench quality`: near-duplicates, the interval of a change, and comparing two measurements (the end-to-end run is in
test_run.py)."""

import json

import pytest
from typer.testing import CliRunner

from bench import cli, quality
from bench.config import BenchError
from bench.quality import change_interval, near_duplicates, number, share


def test_near_duplicates_tell_one_fact_asked_twice_from_two_facts_asked_alike():
    questions = [{"question": q, "fact_ids": [f]} for q, f in [
        ("colostrum calves birth hours feeding", "a"), ("feeding colostrum calves birth hours", "a"),  # one fact asked twice
        ("concentrate mixture litres dairy cows", "b"), ("concentrate mixture litres dairy cows summer", "c"),  # 5 of 6 words shared
        ("concentrate mixture litres dairy cows summer winter water", "e"),  # 6 of 8 with the one before: apart
        ("sheds cleaned daily floor drainage", "d")]]
    assert near_duplicates(questions) == (2, 2)


def test_the_first_try_counts_only_what_the_first_audit_rejected():
    def draft(n, **extra):
        return {"question": f"question number {n} about something different {'x' * n}", "fact_ids": [f"f{n}"], **extra}

    kept = [draft(1), draft(2, repair_of="answer not found in its facts' quotes")]
    rejected = [draft(3, repair_of="needs 2-8 words, has 9", reason="needs 2-8 words, has 10"),  # its repair failed too
                draft(4, review={"verdict": "rewrite"}, reason="too many of the question's words come from the quote"),
                draft(5, review={"verdict": "keep"}, reason="same as another question of the group")]
    m = {x["metric"]: (x["k"], x["n"]) for x in quality.question_metrics(kept, rejected)}
    assert m["passed the audit at the first try"] == (3, 5) and m["repairs that passed"] == (1, 2) and m["kept by the audit"] == (2, 5)
    assert m["failed at the first try: needs N-N words, has N"] == (1, 5) and "failed at the first try: same as another question of the group" not in m
    assert m["passed the first audit, then broken by the AI reviewer's rewrite"] == (1, 5)
    assert m["dropped as the same as another question of the group"] == (1, 5)


def test_the_interval_of_a_change_is_newcombes():
    assert change_interval({"k": 48, "n": 80}, {"k": 56, "n": 70}) == pytest.approx((0.0524, 0.3339), abs=1e-4)  # Newcombe 1998, method 10


def _measurement(run, tracks):
    data = {"run": run, "created": "2026-12-18T10:00:00", "workspace": "dev", "code": "abc1234", "models": ["m"],
            "config": {"question_types.toml": "aaa"}, "tracks": tracks, "left_out": {}}
    (quality.QUALITY / f"{run}.json").parent.mkdir(parents=True, exist_ok=True)
    (quality.QUALITY / f"{run}.json").write_text(json.dumps(data))


def test_a_comparison_marks_only_changes_beyond_chance_and_counts_a_missing_rule_as_none():
    _measurement("20261218-100000-1-before", {"general": [
        share("facts", "kept by the audit", 50, 100, "facts tried", "higher"),
        share("facts", "rejected: quote is a heading", 30, 100, "facts tried", "lower"),
        share("facts", "explanations (the rest are figures)", 40, 100, "kept facts", None),
        number("questions", "calls per kept question", 1.5, "lower")]})
    _measurement("20261218-110000-2-after", {"general": [
        share("facts", "kept by the audit", 80, 100, "facts tried", "higher"),  # better
        share("facts", "rejected: quote too long", 5, 100, "facts tried", "lower"),  # new: before had none, so worse
        share("facts", "explanations (the rest are figures)", 70, 100, "kept facts", None),  # no better way: unmarked
        number("questions", "calls per kept question", 1.2, "lower")],
        "templates": [share("facts", "kept by the audit", 1, 2, "facts tried", "higher")]})
    text = quality.compare("before", "after")
    assert "2 shares better and 1 worse of 4 compared" in text and "(here about 0)" in text
    assert "| facts | kept by the audit | 50.0% (50/100) | 80.0% (80/100) | +30.0 pts |" in text and text.count("| better |") == 2
    assert "| facts | rejected: quote is a heading | 30.0% (30/100) | 0.0% (0/100) | -30.0 pts |" in text  # no rejections of a rule: 0 of n
    assert "| facts | rejected: quote too long | 0.0% (0/100) | 5.0% (5/100) | +5.0 pts | +0.3 to +11.2 | worse |" in text
    assert "| explanations (the rest are figures) | 40.0% (40/100) | 70.0% (70/100) | +30.0 pts | +16.3 to +42.2 |  |" in text
    assert "| calls per kept question | 1.5 | 1.2 | -0.3 |  |  |" in text and "Only 20261218-110000-2-after measured this track." in text
    assert "changed: no code or steering file" in text
    with pytest.raises(BenchError, match="matches 2 measurements"):
        quality.load("20261218")
    assert quality.load(str(quality.QUALITY / "20261218-100000-1-before.json"))["run"] == "20261218-100000-1-before"  # a path works too


def test_nothing_to_measure_is_one_line():
    result = CliRunner().invoke(cli.app, ["quality"])
    assert result.exit_code == 1 and "no track passes its checks" in result.output
    result = CliRunner().invoke(cli.app, ["quality", "--compare", "a", "b", "--name", "x"])
    assert result.exit_code == 1 and "--compare only reads two" in result.output
