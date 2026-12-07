"""Score a search system or a chatbot against a golden set by the text it returned (`bench score`), and compare two
scorings (`bench compare`). No index of ours and no judging is needed.

A results file (JSONL) has one line per question: {"uid", "passages": [text, or {"text", "source", "score"}, ...]
best first, "answer": the system's answer (optional), "used": 1-based ranks of the passages the answer came from
(optional)}.
- A passage **holds the answer** when it holds an evidence quote (all of it, or a run of WINDOW of its words) and one
  of the answer's spans, compared word by word: case, punctuation, thousands separators and table layout don't count.
- An answer is **right** when it holds every span of the golden answer. Rewording counts as wrong, so this is a lower
  bound.
- A chatbot's answer falls in one of four OUTCOMES, by whether it is right and whether it came from a passage that
  holds the answer; an unanswerable question should be declined.
Every answerable question of the golden set is scored; one with no line is a miss. Each scoring is kept in
data/runs/<run>-<name>/: the scored rows, the report, manifest.json and stats.json. Questions are never kept, dropped
or changed because of these results.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from bench import llm
from bench.config import DATA_DIR, ROOT, BenchError
from bench.pdf import read_jsonl, write_jsonl, write_text
from bench.verify import uid

KS = (1, 3, 5, 10)
METRICS = [f"hit@{n}" for n in KS] + ["rr"]
RUNS = DATA_DIR / "runs"
SMALL = 30  # groups with fewer questions are marked: their scores move a lot from run to run
HELD_OUT = 5  # one section in this many is held out, with all its questions: tune a search system on dev only
WINDOW = 10  # words: a returned passage holds a quote if it holds a run of this many of its words
KEPT = 10  # passages kept per scored question (and any the answer used), for the drill-down
OUTCOMES = ("right, from a passage that holds the answer", "right, but not from such a passage",
            "wrong, though a passage holding the answer was returned", "wrong, and no passage held the answer")
RULE = "containment"  # how a passage is matched; runs scored before 2026-12 matched chunks by position instead


def split_of(question: dict[str, Any]) -> str:
    """dev or held-out, by section: one section in HELD_OUT is held out with every question that touches it (its own
    section, or any of its evidence's), so no dev question shares a passage with a held-out one, run after run."""
    sections = {question["question_id"].rsplit(":", 1)[0]} | {ev["segment_id"] for ev in question["evidence"]}
    return "held-out" if any(int(uid(s)[:8], 16) % HELD_OUT == 0 for s in sections) else "dev"


def words_of(text: str) -> str:
    """The text's words and numbers in lower case, between single spaces: case, punctuation, line breaks, table pipes
    and thousands separators (1,500 and 1,50,000) don't count, and a number joined to its unit is split (10kg)."""
    text = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", text.lower())
    text = re.sub(r"(?<=\d)(?=[a-z])", " ", text)
    return " " + " ".join(re.findall(r"\w+(?:\.\d+)*", text)) + " "


def holds(passage: str, quote: str) -> bool:
    """Whether a returned passage holds the quote: all of it, or a run of WINDOW of its words (a passage cut elsewhere
    than our sections may hold only part of a long quote), the last run included."""
    words, text = words_of(quote).split(), words_of(passage)
    last = max(len(words) - WINDOW, 0)
    return any(f" {' '.join(words[i : i + WINDOW])} " in text for i in sorted({*range(0, last + 1, WINDOW // 2), last}))


def spans_of(answer: str | None) -> list[str]:
    """The golden answer's spans ("; " joins several), normalised as words_of does."""
    return [w for p in (answer or "").split(";") if (w := words_of(p).strip())]


def holds_answer(text: str, question: dict[str, Any], spans: list[str]) -> bool:
    """A passage holds the answer: an evidence quote and, when the answer has spans, one of them."""
    return any(holds(text, ev["quote"]) for ev in question["evidence"]) and (not spans or any(f" {s} " in words_of(text) for s in spans))


def answer_right(answer: str, spans: list[str]) -> bool:
    """Every span of the golden answer is in the system's answer, word for word (a lower bound: rewording fails)."""
    return bool(spans) and all(f" {s} " in words_of(answer) for s in spans)


def declined(answer: str, decline: str) -> bool:
    """The answer says it doesn't know: it holds one of the decline phrases (several are joined by |)."""
    return any((p := words_of(phrase).strip()) and f" {p} " in words_of(answer) for phrase in decline.split("|"))


def summary(results: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """Mean of each metric over all results, then per value of `key` (e.g. type): one row each."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        groups[r[key]].append(r)
    return [{key: name, "n": len(rows), **{m: sum(r[m] for r in rows) / len(rows) for m in METRICS}}
            for name, rows in [("all", results), *sorted(groups.items())]]


def wilson(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of a proportion (Wilson score interval)."""
    if not n:
        return 0.0, 0.0
    p, d = successes / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def with_intervals(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summary rows with 95% intervals on hit@1 and hit@10, and a mark on groups smaller than SMALL."""
    out = []
    for row in rows:
        low1, high1 = wilson(row["hit@1"] * row["n"], row["n"])
        low10, high10 = wilson(row["hit@10"] * row["n"], row["n"])
        out.append({**row, "hit@1 95%": f"{low1:.2f}-{high1:.2f}", "hit@10 95%": f"{low10:.2f}-{high10:.2f}",
                    "note": f"n<{SMALL}" if row["n"] < SMALL else ""})
    return out


BUCKETS = ("1st", "2nd-3rd", "4th-5th", "6th-10th", "not in the top 10")  # where the first passage holding the answer came
GLOSSARY = {
    "hit@k": "the share of questions where a passage holding the answer was among the first k the system returned",
    "MRR": "the mean of 1 / the rank of the first such passage (1 if it came first, 1/2 if second, 0 if never): one number for how high it comes",
    "95% interval": "the range the true rate likely lies in, given how many questions were asked: fewer questions, wider range",
    "dev / held-out": "one section in 5 is held out with every question touching it; tune a system on dev and report held-out",
    "answer right": "the system's answer holds every part of the golden answer word for word; rewording counts as wrong, so this is a floor",
}


def bucket(first_rank: int | None) -> str:
    """Where the first passage holding the answer came: one of BUCKETS."""
    if not first_rank or first_rank > 10:
        return BUCKETS[4]
    return BUCKETS[0] if first_rank == 1 else BUCKETS[1] if first_rank <= 3 else BUCKETS[2] if first_rank <= 5 else BUCKETS[3]


def hit_curve(answerable: list[dict[str, Any]], ks: range = range(1, 11)) -> list[dict[str, Any]]:
    """hit@k for k = 1…10 with its 95% interval: how the share found grows as you read further down the results."""
    n = len(answerable)
    out = []
    for k in ks:
        found = sum(bool(r["first_rank"]) and r["first_rank"] <= k for r in answerable)
        low, high = wilson(found, n)
        out.append({"k": k, "rate": found / n if n else 0.0, "low": low, "high": high, "n": n})
    return out


def between(low: float, high: float) -> str:
    """An interval in words: 'between 88% and 96%'."""
    return f"between {low:.0%} and {high:.0%}"


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def worked_example(answerable: list[dict[str, Any]]) -> str | None:
    """How to read the numbers, told with a question of this scoring: one found 2nd or 3rd if any, else 1st, else a miss."""
    pick = (next((r for r in answerable if r["first_rank"] in (2, 3)), None) or next((r for r in answerable if r["first_rank"] == 1), None)
            or next(iter(answerable), None))
    if pick is None:
        return None
    rank = pick["first_rank"]
    if not rank:
        return (f"For \"{pick['question']}\" no returned passage held the answer, so it counts as a miss for every hit@k and its "
                "reciprocal rank is 0.")
    counted = [f"hit@{k}" for k in KS if rank <= k]
    missed = [f"hit@{k}" for k in KS if rank > k]
    return (f"For \"{pick['question']}\" the first passage holding the answer came {ordinal(rank)}, so it counts for "
            f"{', '.join(counted)}" + (f" but not {', '.join(missed)}" if missed else "") + f"; its reciprocal rank is 1/{rank} = {1 / rank:.2f}. "
            "hit@k is the share of questions that count, and MRR the mean of these reciprocal ranks.")


def test_set_id(questions: list[dict[str, Any]]) -> str:
    """One id for the exact set of questions: it changes when any question is added, removed or changed."""
    return uid(sorted(q.get("uid", "") for q in questions))


def groupby(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r.get(key, "?")].append(r)
    return groups


def _git() -> str:
    """The commit the code was at, marked when files were changed since (read-only git)."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "bench", "templates", "question_types.toml", "vocab.toml"],
                               cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head.stdout.strip() + ("+changes" if dirty.stdout.strip() else "")


def _table(rows: list[dict[str, Any]]) -> list[str]:
    head = list(rows[0])
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    return lines + ["| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in row.values()) + " |" for row in rows]


def load_golden(path: Path) -> dict[str, Any]:
    """A golden set written by `bench golden`."""
    if not path.exists():
        raise BenchError(f"{path} not found")
    golden = json.loads(path.read_text())
    if not isinstance(golden, dict) or "golden" not in golden or "questions" not in golden:
        raise BenchError(f"{path.name} is not a golden set (write one with `bench golden`)")
    return golden


def passages_of(line: dict[str, Any]) -> list[dict[str, Any]]:
    """A line's passages as dicts {text, source, score}; plain-text passages (older files) are accepted."""
    return [p if isinstance(p, dict) else {"text": p} for p in line.get("passages", [])]


def score_question(q: dict[str, Any], line: dict[str, Any] | None, track: str, decline: str) -> dict[str, Any]:
    """One golden question scored against its line of the results file (None: the system returned nothing)."""
    passages, spans = passages_of(line or {}), spans_of(q.get("answer"))
    used = [n for n in (line or {}).get("used", []) if isinstance(n, int) and 1 <= n <= len(passages)]
    held = [q["answerable"] and holds_answer(p.get("text", ""), q, spans) for p in passages]
    first = next((n for n, h in enumerate(held, start=1) if h), None)
    row: dict[str, Any] = {
        "uid": q["uid"], "question_id": q["question_id"], "type": q["type"], "split": q.get("split") or split_of(q), "set": track,
        **({"template": q["template"], "intent": f"{q['template']}.{q['intent']}"} if q.get("template") else {}),
        "question": q["question"], "golden_answer": q.get("answer"), "answerable": q["answerable"],
        "pdf": q["evidence"][0]["pdf"] if q["evidence"] else "none", "expected": [ev["quote"] for ev in q["evidence"]],
        "has_line": line is not None, "first_rank": first, "rr": 1 / first if first else 0.0,
        **{f"hit@{k}": float(first is not None and first <= k) for k in KS},
        "passages": [{"rank": n, **p, "holds": h, "used": n in used} for n, (p, h) in enumerate(zip(passages, held), start=1)
                     if n <= KEPT or n in used]}
    if len(q["evidence"]) > 1:
        row["all_facts@10"] = float(all(any(holds(p.get("text", ""), ev["quote"]) for p in passages[:10]) for ev in q["evidence"]))
    if passages and all(isinstance(p.get("score"), (int, float)) for p in passages):
        row["top_score"] = passages[0]["score"]
    if line is not None and "answer" in line:
        answer = str(line["answer"] or "")
        row |= {"answer": answer, "used": used}
        if q["answerable"]:
            right = answer_right(answer, spans)
            grounded = any(held[n - 1] for n in used) if "used" in line else first is not None
            row |= {"answer_right": right, "outcome": OUTCOMES[0 if right and grounded else 1 if right else 2 if first else 3]}
        else:
            row["declined"] = declined(answer, decline)
    return row


def score_results(results: Path, golden_path: Path, name: str = "", decline: str = "") -> Path:
    """Score a results file against a golden set; keep the scoring in data/runs/<run>-<name>/ and return the folder."""
    golden = load_golden(golden_path)
    header, questions = golden["golden"], golden["questions"]
    if not results.exists():
        raise BenchError(f"{results} not found")
    raw = read_jsonl(results)
    seen = Counter(line.get("uid") for line in raw)
    if repeated := sorted(u for u, n in seen.items() if n > 1):
        raise BenchError(f"{results.name}: a uid appears more than once ({', '.join(map(str, repeated[:3]))}); give one line per question")
    lines = {line.get("uid"): line for line in raw}
    known = {q["uid"] for q in questions}
    if not lines.keys() & known:
        raise BenchError(f"{results.name}: no line matches a question of {golden_path.name} by uid")
    scored = [score_question(q, lines.get(q["uid"]), header["track"], decline) for q in questions]
    label = re.sub(r"[^\w.-]+", "-", name or results.stem).strip("-")
    folder = RUNS / f"{llm.RUN_ID}-{label}"
    report = report_lines(scored, header, results, label, decline, len(lines.keys() - known))
    stats = {"retrieval": retrieval_tables([r for r in scored if r["answerable"]]),
             "answers": {"outcomes": dict(Counter(r["outcome"] for r in scored if "outcome" in r)),
                         "declined": sum(bool(r.get("declined")) for r in scored), "unanswerable_answered": sum("declined" in r for r in scored)}}
    manifest = {"run": folder.name, "name": label, "time": datetime.now().isoformat(timespec="seconds"), "code": _git(),
                "golden": {k: header.get(k) for k in ("id", "name", "track", "templates", "question_set")} | {"file": golden_path.name},
                "results_file": results.name, "lines": len(lines), "questions": len(scored),
                "scoring": {"rule": RULE, "window": WINDOW, "decline": decline or None}}
    write_jsonl(folder / "results.jsonl", scored)
    write_text(folder / "report.md", "\n".join(report))
    write_text(folder / "manifest.json", json.dumps(manifest, indent=1, ensure_ascii=False))
    write_text(folder / "stats.json", json.dumps(stats, indent=1, ensure_ascii=False))
    return folder


def retrieval_tables(answerable: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The retrieval tables: by type, PDF, split and (templates track) intent."""
    out = {key: with_intervals(summary(answerable, key)) for key in ("type", "pdf", "split")}
    if any("intent" in r for r in answerable):
        out["intent"] = with_intervals(summary(answerable, "intent"))
    return out


def report_lines(scored: list[dict[str, Any]], header: dict[str, Any], results: Path, label: str, decline: str, unknown: int) -> list[str]:
    """The scoring report, in plain words beside each table."""
    answerable = [r for r in scored if r["answerable"]]
    unanswerable = [r for r in scored if not r["answerable"]]
    lines = [f"# {label}: scored against {header['name']}", "",
             f"- Results: `{results.name}`; golden set `{header['id']}` ({header['track']} track"
             + (f": {', '.join(header['templates'])}" if header.get("templates") else "") + f"), {len(scored)} questions.",
             f"- {sum(r['has_line'] for r in answerable)} of {len(answerable)} answerable questions have a line in the results; "
             "a question with no line counts as a miss." + (f" {unknown} lines with a uid not in the golden set were skipped." if unknown else ""),
             f"- A passage holds the answer when it holds the evidence quote (or a run of {WINDOW} of its words) and a span of the "
             "golden answer, word for word; case, punctuation and table layout don't count.", ""]
    if not answerable:
        return lines + ["No answerable questions to score."]
    tables = retrieval_tables(answerable)
    found1, found10 = (sum(bool(r["first_rank"]) and r["first_rank"] <= k for r in answerable) for k in (1, 10))
    lines += ["## In short", "",
              f"For {found1 / len(answerable):.0%} of the {len(answerable)} answerable questions the first passage returned held the answer "
              f"({between(*wilson(found1, len(answerable)))}); for {found10 / len(answerable):.0%} one of the first ten did "
              f"({between(*wilson(found10, len(answerable)))}).", "", f"How to read it: {worked_example(answerable)}", ""]
    lines += ["## Finding the passage that holds the answer", "",
              "hit@k: the share of questions where a passage holding the answer is among the first k returned (hit@5 = 0.90 "
              "means 9 questions in 10). rr: 1 / the rank of the first such passage, 0 if none (MRR when averaged). 95%: the "
              f"range the true rate likely lies in (Wilson interval); groups under {SMALL} questions are marked.", "",
              *_table(tables["type"]), "", "By the PDF holding the evidence:", "", *_table(tables["pdf"]), "",
              f"By split (one section in {HELD_OUT} is held out with every question touching it: tune on dev, report held-out):", "",
              *_table(tables["split"]), ""]
    if "intent" in tables:
        lines += ["By template intent:", "", *_table(tables["intent"]), ""]
    multi = [r for r in answerable if "all_facts@10" in r]
    if multi:
        lines += [f"Questions with several facts that found every fact in the top 10: {sum(r['all_facts@10'] for r in multi):.0f} of {len(multi)}.", ""]
    answered = [r for r in answerable if "outcome" in r]
    if answered:
        counts = Counter(r["outcome"] for r in answered)
        lines += ["## Answers", "",
                  "An answer is right when it holds every part of the golden answer, word for word. This is a lower bound: a "
                  "correct answer in other words (\"every six months\" for \"once in 6 months\") counts as wrong.", "",
                  *_table([{"outcome": o, "n": counts[o], "share": counts[o] / len(answered)} for o in OUTCOMES]), "",
                  *_table([{"type": t, "n": len(rs), "right": sum(r["answer_right"] for r in rs) / len(rs)}
                           for t, rs in [("all", answered), *sorted(groupby(answered, "type").items())]]), ""]
    if unanswerable:
        lines += ["## Unanswerable questions", ""]
        replied = [r for r in unanswerable if "declined" in r]
        if replied:
            lines += [f"{sum(r['declined'] for r in replied)} of {len(replied)} were declined (\"{decline}\"); the rest were answered anyway:", ""]
            lines += [f"- {r['question']} → {r['answer'][:160]}" for r in replied if not r["declined"]][:40] + [""]
        elif all("top_score" in r for r in answerable + unanswerable):
            median = statistics.median(r["top_score"] for r in answerable)
            confident = sum(r["top_score"] >= median for r in unanswerable)
            lines += [f"{len(unanswerable)} questions the library can't answer. Median top score: "
                      f"{statistics.median(r['top_score'] for r in unanswerable):.3f}, against {median:.3f} for answerable questions; "
                      f"{confident} of {len(unanswerable)} score at least that median, where the search looks as sure of having no answer "
                      "as of a real one.", ""]
    lines += ["## Glossary", "", *[f"- **{term}**: {meaning}." for term, meaning in GLOSSARY.items()], ""]
    misses = [r for r in answerable if r["first_rank"] is None or r["first_rank"] > 10]
    lines += [f"## Misses: {len(misses)} of {len(answerable)} questions had no passage holding the answer in the top 10", ""]
    for r in misses[:60]:
        lines += [f"### {r['question_id']} ({r['type']})", f"- Question: {r['question']}", f"- Answer: {r['golden_answer']}"]
        lines += [f"- Expected: \"{' '.join(quote.split())[:240]}\"" for quote in r["expected"]]
        lines += [f"  {p['rank']}. {(p.get('source') or {}).get('pdf', '')}: {' '.join(p.get('text', '').split())[:160]}…" for p in r["passages"][:3]]
        lines.append("")
    return lines


def run_results(name: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A kept scoring's rows and manifest, by its folder name in data/runs/."""
    folder = RUNS / name
    if not (folder / "results.jsonl").exists():
        raise BenchError(f"no run {name!r} in data/runs/ (newest: {', '.join(runs()[-5:]) or 'none'})")
    manifest = folder / "manifest.json"
    return read_jsonl(folder / "results.jsonl"), (json.loads(manifest.read_text()) if manifest.exists() else {})


def runs() -> list[str]:
    """The kept runs (each has a manifest and scored rows), oldest first: a run's name starts with its time."""
    return sorted(p.parent.name for p in RUNS.glob("*/manifest.json") if (p.parent / "results.jsonl").exists())


def scored_runs() -> list[str]:
    """The runs `bench score` kept against a golden set, oldest first."""
    return [r for r in runs() if "golden" in json.loads((RUNS / r / "manifest.json").read_text())]


def mcnemar(a: list[float], b: list[float]) -> float:
    """Exact two-sided McNemar p-value for paired hits (0 or 1): how likely a change this large is by chance."""
    gained, lost = sum(y > x for x, y in zip(a, b)), sum(x > y for x, y in zip(a, b))
    n = gained + lost
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n) if n else 1.0


def set_of(result: dict[str, Any]) -> str:
    """general or templates; runs before 2026-12 marked template questions by their template only."""
    return result.get("set") or ("templates" if "template" in result else "general")


def compare(a: str, b: str) -> str:
    """Markdown: two runs on the questions both scored (matched by content id), per set and type, with McNemar's p
    for each hit rate, and the questions one found in the top 10 and the other didn't."""
    (ra, ma), (rb, mb) = run_results(a), run_results(b)
    ka, kb = ({r["uid"]: r for r in rs if r.get("uid") and r.get("answerable", True)} for rs in (ra, rb))
    both = sorted(ka.keys() & kb.keys())

    def about(n: str, m: dict[str, Any]) -> str:
        golden = m.get("golden") or {}
        rule = (m.get("scoring") or {}).get("rule") or "chunk position (bench evaluate, before 2026-12)"
        return f"- {n}: golden set `{golden.get('id') or m.get('test_set', '?')}`, scored by {rule}, code `{m.get('code', '?')}`"

    lines = [f"# Compare {a} with {b}", "", about(a, ma), about(b, mb),
             f"- answerable questions in both: {len(both)}; only in {a}: {len(ka.keys() - kb.keys())}; only in {b}: {len(kb.keys() - ka.keys())}", ""]
    if not both:
        return "\n".join(lines + ["No question in common: the runs scored different questions."])
    rows = []
    for kind in ("general", "templates"):
        mine = [u for u in both if set_of(ka[u]) == kind]
        for name, ids in [] if not mine else [("all", mine), *sorted(groupby([{"uid": u, "type": ka[u]["type"]} for u in mine], "type").items())]:
            ids = ids if name == "all" else [x["uid"] for x in ids]
            for m in ("hit@1", "hit@10", "rr"):
                x, y = ([k[u][m] for u in ids] for k in (ka, kb))
                rows.append({"set": kind, "type": name, "n": len(ids), "metric": m, a: sum(x) / len(ids), b: sum(y) / len(ids),
                             "change": (sum(y) - sum(x)) / len(ids), "p (McNemar)": f"{mcnemar(x, y):.3f}" if m != "rr" else ""})
    lines += _table(rows) + ["", "p (McNemar): the chance of a change this large in paired hits if the two runs were equally good.", ""]
    for label, gained in ((f"Found in the top 10 by {b} only", True), (f"Found in the top 10 by {a} only", False)):
        flips = [u for u in both if bool(kb[u]["hit@10"]) == gained and bool(ka[u]["hit@10"]) != gained]
        lines += [f"## {label}: {len(flips)}", ""] + [f"- {ka[u]['question_id']} ({set_of(ka[u])} {ka[u]['type']}): {ka[u]['question']}"
                                                      for u in flips[:40]] + [""]
    return "\n".join(lines)
