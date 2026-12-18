"""`bench quality`: how well the agents did their jobs, measured by code from the saved rows (no LLM), per track ->
data/quality/<run>.json. `--compare A B` shows what changed from one measurement to the next.

A metric is a share (k of n, with its 95% Wilson interval) or a plain number, and says which way is better, if either.
A comparison marks a share better or worse only when the 95% interval of its change (Newcombe's) leaves out zero.
Items of one section aren't independent, so the intervals are the least uncertainty there is, and about one share in 20
crosses by chance when nothing changed. Agent changes are judged on these and on people's verdicts, never on retrieval
scores.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from bench import config, llm
from bench.config import DATA_DIR, BenchError
from bench.evaluate import _git, wilson
from bench.facts import FACTS
from bench.pdf import read_jsonl, write_text
from bench.questions import question_rows
from bench.segments import SEGMENTS
from bench.templates import TEMPLATES_DIR, by_section, categorised, coverage, load_topics, pdf_rows, templates
from bench.verify import content_words, plain, reason_group

QUALITY = DATA_DIR / "quality"
NEAR = 0.8  # two questions are near-duplicates when they share this much of their content words (Jaccard)
STAGES = {"general": ["segment", "facts", "questions"], "templates": ["segment", "templates"]}


def share(stage: str, metric: str, k: int, n: int, of: str, better: str | None) -> dict[str, Any]:
    lo, hi = wilson(k, n)
    return {"stage": stage, "metric": metric, "k": k, "n": n, "of": of, "value": round(k / n, 4) if n else None,
            "interval": [round(lo, 4), round(hi, 4)] if n else None, "better": better}


def number(stage: str, metric: str, value: float, better: str | None = None) -> dict[str, Any]:
    return {"stage": stage, "metric": metric, "value": round(value, 4), "better": better}


def near_duplicates(questions: list[dict[str, Any]]) -> tuple[int, int]:
    """How many questions have a near-duplicate on the same facts (one fact asked twice), and how many one on other
    facts (in one library, two such questions can't both have one clear answer)."""
    words = [(content_words(q["question"]), set(q["fact_ids"])) for q in questions]
    order = sorted(range(len(words)), key=lambda i: len(words[i][0]))
    same, other = set(), set()
    for x, i in enumerate(order):
        a, facts = words[i]
        for j in order[x + 1:]:
            b = words[j][0]
            if len(a) < NEAR * len(b):
                break  # Jaccard is at most len(a) / len(b), and b only grows from here
            if a and len(a & b) >= NEAR * len(a | b):
                (same if facts == words[j][1] else other).update((i, j))
    return len(same), len(other)


def fact_metrics(kept: list[dict[str, Any]], rejected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tried, ai = len(kept) + len(rejected), Counter(f.get("review", {}).get("verdict") for f in kept)
    return [share("facts", "kept by the audit", len(kept), tried, "facts tried", "higher"),
            *(share("facts", f"rejected: {rule}", n, tried, "facts tried", "lower")
              for rule, n in Counter(reason_group(x["reason"]) for x in rejected).most_common()),
            share("facts", "flagged by the AI reviewer", ai["flag"], len(kept), "kept facts", "lower"),
            share("facts", "rewritten by the AI reviewer", ai["rewrite"], len(kept), "kept facts", "lower"),
            share("facts", "not answered by the AI reviewer", ai["unreviewed"], len(kept), "kept facts", "lower"),
            share("facts", "explanations (the rest are figures)", sum(f["kind"] == "explanation" for f in kept), len(kept), "kept facts", None)]


def question_metrics(kept: list[dict[str, Any]], rejected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    drafts, ai = kept + rejected, Counter(q.get("review", {}).get("verdict") for q in kept)
    first = Counter(reason_group(x["repair_of"]) for x in drafts if x.get("repair_of"))  # every draft the first audit rejects
    later = [x for x in rejected if not x.get("repair_of")]  # passed the first audit, rejected after it
    twice = sum(x["reason"].startswith("same as another question") for x in later)
    texts, (same, other) = Counter(plain(q["question"]) for q in kept), near_duplicates(kept)
    return [share("questions", "kept by the audit", len(kept), len(drafts), "drafts", "higher"),
            share("questions", "passed the audit at the first try", len(drafts) - sum(first.values()), len(drafts), "drafts", "higher"),
            *(share("questions", f"failed at the first try: {rule}", n, len(drafts), "drafts", "lower") for rule, n in first.most_common()),
            share("questions", "repairs that passed", sum(bool(q.get("repair_of")) for q in kept), sum(first.values()), "repairs", "higher"),
            share("questions", "passed the first audit, then broken by the AI reviewer's rewrite", len(later) - twice, len(drafts), "drafts", "lower"),
            *([share("questions", "dropped as the same as another question of the group", twice, len(drafts), "drafts", "lower")] if twice else []),
            share("questions", "flagged by the AI reviewer", ai["flag"], len(kept), "kept questions", "lower"),
            share("questions", "rewritten by the AI reviewer", ai["rewrite"], len(kept), "kept questions", "lower"),
            share("questions", "word for word the same as another", sum(n for n in texts.values() if n > 1), len(kept), "kept questions", "lower"),
            share("questions", "near-duplicates on the same facts", same, len(kept), "kept questions", "lower"),
            share("questions", "near-duplicates on other facts", other, len(kept), "kept questions", "lower")]


def general_metrics() -> list[dict[str, Any]]:
    """Facts, the question plan and questions of the general track."""
    segments = [s for s in read_jsonl(SEGMENTS, missing_ok=True) if s["use_for_questions"]]
    rows = {r["segment_id"]: r for r in read_jsonl(FACTS, missing_ok=True)}
    mine = [rows[s["segment_id"]] for s in segments if s["segment_id"] in rows]
    facts, groups = [f for r in mine for f in r["facts"]], question_rows()
    questions, items = [q for r in groups for q in r["questions"]], [it for r in groups for it in r["plan"]["items"]]
    calls = [c for r in groups for c in r["plan"]["calls"]]
    refused, with_facts = sum(len(r["plan"]["invalid"]) for r in groups), {r["segment_id"] for r in mine if r["facts"]}
    chars, planned, filled = sum(len(s["text"]) for s in segments), Counter(it["type"] for it in items), Counter(q["type"] for q in questions)
    used = {f for q in questions for f in q["fact_ids"]}
    return [*fact_metrics(facts, [x for r in mine for x in r["rejected"]]),
            share("facts", "fact budget filled", len(facts), sum(r["max_facts"] for r in mine), "facts asked for", "higher"),
            share("facts", "sections with facts", len(with_facts), len(segments), "sections", "higher"),
            number("facts", "facts per 10,000 characters", 10_000 * len(facts) / chars if chars else 0),
            number("facts", "failed calls", sum(len(r.get("failed_calls", [])) for r in mine), "lower"),
            share("plan", "plan calls with no usable answer (code planned them)", sum(c["by"] == "code" for c in calls), len(calls), "plan calls", "lower"),
            share("plan", "items code added for sections the plan left out",
                  sum(it["by"] == "code" for it in items) - sum(c["items"] for c in calls if c["by"] == "code"), len(items), "items", "lower"),
            share("plan", "orchestrator items code refused", refused, refused + sum(it["by"] == "orchestrator" for it in items),
                  "orchestrator items", "lower"),
            share("questions", "items filled", len(questions), len(items), "items", "higher"),
            *(share("questions", f"{t} items filled", filled[t], n, f"{t} items", "higher") for t, n in planned.items()),
            *question_metrics(questions, [x for r in groups for x in r["rejected"]]),
            share("questions", "sections with questions", len({f.rsplit(":", 1)[0] for q in questions for f in q["fact_ids"]} & with_facts),
                  len(with_facts), "sections with facts", "higher"),
            share("questions", "facts used by a question", len(used & {f["fact_id"] for f in facts}), len(facts), "kept facts", "higher"),
            number("questions", "calls per kept question", sum(sum(r["calls"].values()) for r in groups) / max(len(questions), 1), "lower"),
            number("questions", "failed calls", sum(len(r["failed_calls"]) for r in groups), "lower")]


def template_metrics() -> list[dict[str, Any]]:
    """Categorising, readers, the plan, facts, questions and intent coverage of the templates track."""
    rows, tmpls = pdf_rows(), templates()
    segments = [s for s in read_jsonl(SEGMENTS, missing_ok=True) if s["use_for_questions"]]
    sections = categorised(rows)
    asked = [c for c in sections.values() if c["by"] != "you"]
    entries = [e for r in rows for e in r["entries"]]
    kept = [e for e in entries if not e.get("dropped")]
    picks = [e["pick"] for e in kept if e.get("pick")]
    calls = [c for r in rows for plans in r["plans"].values() for c in plans]
    questions = [q for r in rows for q in r["questions"]]
    stated = [c for c in coverage(segments, {}, {}, tmpls, load_topics(), by_section(rows), sections) if c["status"] != "not stated"]

    def covered(name: str | None = None) -> dict[str, Any]:
        mine = [c for c in stated if name in (None, c["template"])]
        return share("intents", f"{name + ': ' if name else ''}stated intents covered by a question",
                     sum(c["status"] == "covered" for c in mine), len(mine), f"{name + ' ' if name else ''}stated intents", "higher")

    return [share("categorise", "sections given a template", sum(bool(c["templates"]) for c in sections.values()), len(sections), "sections", None),
            share("categorise", "sections categorised by the rules (the orchestrator gave none)", sum(c["by"] == "rules" for c in asked), len(asked),
                  "sections you didn't set", "lower"),
            *(number("categorise", f"sections given {name}", n) for name, n in Counter(t for c in sections.values() for t in c["templates"]).items()),
            share("read", "entries kept by code", len(kept), len(entries), "entries", "higher"),
            *(share("read", f"dropped: {why}", n, len(entries), "entries", "lower")
              for why, n in Counter(e["dropped"] for e in entries if e.get("dropped")).most_common()),
            share("plan", "entries picked", len(picks), len(kept), "kept entries", None),
            share("plan", "plan calls with no usable answer (code picked every entry)", sum(c["by"] == "code" for c in calls), len(calls),
                  "plan calls", "lower"),
            share("plan", "picks made by code", sum(p["by"] == "code" for p in picks), len(picks), "picks", "lower"),
            share("plan", "subjects the text doesn't name (the reader's kept)", sum("proposed" in p for p in picks),
                  sum(p["by"] == "orchestrator" for p in picks), "orchestrator picks", "lower"),
            *fact_metrics([f for r in rows for f in r["facts"]], [x for r in rows for x in r["rejected_facts"]]),
            *question_metrics(questions, [x for r in rows for x in r["rejected"]]),
            number("questions", "cells (template, intent, subject)", len({(q["template"], q["intent"], q["subject"].lower()) for q in questions})),
            number("questions", "calls per kept question", sum(sum(r["calls"].values()) for r in rows) / max(len(questions), 1), "lower"),
            number("questions", "failed calls", sum(len(r["failed_calls"]) for r in rows), "lower"),
            covered(), *(covered(name) for name in dict.fromkeys(c["template"] for c in stated)),
            share("intents", "stated but missing (no fact)", sum(c["status"] == "stated but missing" for c in stated), len(stated),
                  "stated intents", "lower")]


METRICS = {"general": general_metrics, "templates": template_metrics}


def measure(name: str = "") -> Path:
    """Measure every track whose stages pass their checks (so no number comes from rows made with other inputs), plus
    the error rate people found in its review sample -> data/quality/<run>[-<name>].json."""
    from bench.checks import all_checks
    from bench.export import error_rate, load_reviews, review_sample, steering

    tracks, left_out = {}, {}
    for track, stages in STAGES.items():
        if failed := [f"{stage}: {check}" for stage, checks in all_checks(stages).items() for check, ok, _ in checks if not ok]:
            left_out[track] = failed[0]
            continue
        review = error_rate(review_sample(track), load_reviews())
        tracks[track] = [*METRICS[track](), share("review", "sample questions people found wrong or needing a fix", review["errors"],
                                                  review["reviewed"], "reviewed sample questions", "lower")]
    if not tracks:
        raise BenchError("no track passes its checks (" + "; ".join(f"{t}: {why}" for t, why in left_out.items()) + "): run `bench check`")
    rows = {"general": read_jsonl(FACTS, missing_ok=True) + question_rows(), "templates": pdf_rows()}
    run = "-".join([llm.RUN_ID, *filter(None, [re.sub(r"[^\w.-]+", "-", name).strip("-.")])])
    data = {"run": run, "created": datetime.now().isoformat(timespec="seconds"), "workspace": config.WORKSPACE or "main", "code": _git(),
            "models": sorted({r.get("model") or "?" for t in tracks for r in rows[t]}), "config": steering(sorted(p.stem for p in TEMPLATES_DIR.glob("*.toml"))),  # by file: one that won't parse leaves out only its track
            "tracks": tracks, "left_out": left_out}
    path = QUALITY / f"{run}.json"
    write_text(path, json.dumps(data, indent=1, ensure_ascii=False))
    return path


def _value(m: dict[str, Any] | None) -> str:
    if m is None or m["value"] is None:
        return "—"
    return f"{m['value']:.1%} ({m['k']}/{m['n']})" if "k" in m else f"{m['value']:g}"


def table(metrics: list[dict[str, Any]]) -> list[str]:
    """Metrics as a Markdown table."""
    return ["| stage | metric | value | of | 95% interval | better |", "|---|---|---|---|---|---|",
            *(f"| {m['stage']} | {m['metric']} | {_value(m)} | {m.get('of', '')} | "
              + (f"{m['interval'][0]:.1%}-{m['interval'][1]:.1%}" if m.get("interval") else "") + f" | {m['better'] or ''} |" for m in metrics)]


def report(data: dict[str, Any]) -> str:
    """One measurement as Markdown, a table per track."""
    lines = [f"# Quality {data['run']}", "", f"Workspace {data['workspace']}, code {data['code']}, models {', '.join(data['models'])}, "
             f"{data['created'].replace('T', ' ')}.", ""]
    for track, metrics in data["tracks"].items():
        lines += [f"## {track}", "", *table(metrics), ""]
    return "\n".join(lines + [f"Left out: {track} fails a check ({why})." for track, why in data["left_out"].items()])


def load(name: str) -> dict[str, Any]:
    """A measurement by its name in data/quality/ (a unique part of it is enough), or by the path of its file."""
    if (path := Path(name)).suffix == ".json" and path.exists():
        return json.loads(path.read_text())
    names = sorted(p.stem for p in QUALITY.glob("*.json"))
    found = [name] if name in names else [n for n in names if name in n]
    if len(found) != 1:
        raise BenchError(f"{name!r} matches {len(found)} measurements in data/quality/ (newest: {', '.join(names[-3:]) or 'none'})")
    return json.loads((QUALITY / f"{found[0]}.json").read_text())


def change_interval(a: dict[str, Any], b: dict[str, Any]) -> tuple[float, float]:
    """95% interval of b's share minus a's (Newcombe's hybrid score interval, for independent samples)."""
    (la, ua), (lb, ub) = wilson(a["k"], a["n"]), wilson(b["k"], b["n"])
    pa, pb = a["k"] / a["n"], b["k"] / b["n"]
    return pb - pa - math.hypot(pb - lb, ua - pa), pb - pa + math.hypot(ub - pb, pa - la)


def _nothing(metrics: dict[tuple, dict[str, Any]], other: dict[str, Any]) -> dict[str, Any] | None:
    """A share a measurement lacks because nothing counted (a rule nothing failed): 0 of the n of its stage's like shares."""
    base = next((m for m in metrics.values() if "k" in other and m["stage"] == other["stage"] and m.get("of") == other["of"]), None)
    return {**other, "k": 0, "n": base["n"], "value": 0.0 if base["n"] else None} if base else None


def compare(first: str, second: str) -> str:
    """Markdown: each track's metrics in two measurements, the change, and for shares its 95% interval, marked better
    or worse when the interval leaves out zero."""
    a, b = load(first), load(second)
    changed = ([f"code {a['code']} -> {b['code']}"] if a["code"] != b["code"] else []) + [
        name for name in dict.fromkeys([*a["config"], *b["config"]]) if a["config"].get(name) != b["config"].get(name)]
    marks: Counter[str] = Counter()
    body, compared = [], 0
    for track in dict.fromkeys([*a["tracks"], *b["tracks"]]):
        ma, mb = ({(m["stage"], m["metric"]): m for m in d["tracks"].get(track, [])} for d in (a, b))
        if not (ma and mb):
            body += [f"## {track}", "", f"Only {(b if mb else a)['run']} measured this track.", ""]
            continue
        body += [f"## {track}", "", "| stage | metric | before | after | change | 95% interval | |", "|---|---|---|---|---|---|---|"]
        for key in dict.fromkeys([*ma, *mb]):
            x, y = ma.get(key) or _nothing(ma, mb[key]), mb.get(key) or _nothing(mb, ma[key])
            change = interval = mark = ""
            if x and y and x["value"] is not None and y["value"] is not None:
                if "k" in x:
                    lo, hi = change_interval(x, y)
                    compared += 1
                    change, interval = f"{(y['k'] / y['n'] - x['k'] / x['n']) * 100:+.1f} pts", f"{lo * 100:+.1f} to {hi * 100:+.1f}"
                    if x["better"] and (lo > 0 or hi < 0):
                        mark = "better" if (lo > 0) == (x["better"] == "higher") else "worse"
                        marks[mark] += 1
                else:
                    change = f"{y['value'] - x['value']:+g}"
            body.append(f"| {key[0]} | {key[1]} | {_value(x)} | {_value(y)} | {change} | {interval} | {mark} |")
        body.append("")
    head = [f"# Quality: {a['run']} -> {b['run']}", "",
            *(f"- {d['run']}: workspace {d['workspace']}, code {d['code']}, models {', '.join(d['models'])}, {d['created'].replace('T', ' ')}"
              for d in (a, b)), f"- changed: {', '.join(changed) or 'no code or steering file'}", "",
            f"{marks['better']} shares better and {marks['worse']} worse of {compared} compared: their 95% interval leaves out no change. "
            f"About one in 20 crosses by chance when nothing changed (here about {compared / 20:.0f}), and items of one section aren't "
            "independent: check that a change fits what was changed.", ""]
    return "\n".join(head + body)
