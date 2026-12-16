"""`bench ui`: a Streamlit app over the whole pipeline, per workspace. It reads data/ with the stages' own loaders and
makes every change by running a `bench` command (a subprocess under the same data lock, logged to data/ui/), so it
can't corrupt a run or change what a row's fingerprint covers. Streamlit is an optional extra: uv run --extra ui bench ui.
"""

from __future__ import annotations

import fcntl
import html
import importlib
import io
import os
import pkgutil
import re
import shlex
import signal
import subprocess
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import bench
from bench import config

STAGES = {"1 Segment": ["segment"], "2 Facts": ["facts"], "3 Questions": ["questions"], "Template questions": ["templates", "run"],
          "Run general track": ["run", "--track", "general"],
          "Run templates track": ["run", "--track", "templates"], "Run both tracks": ["run"], "Export workbook": ["export"],
          "Template coverage": ["templates", "coverage"]}
TAKES_DOC = {"facts", "questions", "templates run"}  # commands with --doc
TAKES_FORCE = {"questions", "templates run"}  # --force from the UI; facts are left out: redoing them restales everything after
TRACE_TAIL = 500  # agent calls shown, newest first (the trace only grows)


def workspaces() -> list[str]:
    return ["main"] + sorted(p.name for p in config.WORKSPACES.glob("*") if (p / "pdfs").is_dir())


def use(name: str) -> None:
    """Point every bench module at a workspace ('main' is the repo's pdfs/ and data/): set BENCH_WORKSPACE, reload
    config, then every other bench module twice, so each picks up the paths of the modules it imports from."""
    wanted = "" if name == "main" else name
    if config.WORKSPACE == wanted and "bench.export" in sys.modules:
        return
    if wanted:
        os.environ["BENCH_WORKSPACE"] = wanted
    else:
        os.environ.pop("BENCH_WORKSPACE", None)
    importlib.reload(config)
    others = [m.name for m in pkgutil.iter_modules(bench.__path__) if m.name not in ("config", "ui", "__main__")]
    for _ in range(2):
        for module in others:
            importlib.reload(importlib.import_module(f"bench.{module}"))


def busy() -> str | None:
    """The bench command holding this workspace's data lock ("pid N: bench ..."), or None."""
    lock = config.DATA_DIR / ".lock"
    if not lock.exists():
        return None
    with lock.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.seek(0)
            return f.read().strip() or "a bench command"
        fcntl.flock(f, fcntl.LOCK_UN)
    return None


def stop(running: str) -> None:
    """Interrupt the running bench command's process group, as Ctrl-C would: it saves what it finished and frees the lock."""
    if found := re.match(r"pid (\d+)", running):
        os.killpg(os.getpgid(int(found.group(1))), signal.SIGINT)


def env(provider: str) -> dict[str, str]:
    return {**os.environ, "LLM_PROVIDER": provider, "NO_COLOR": "1", "COLUMNS": "160", "PYTHONUNBUFFERED": "1"}


def start(args: list[str], provider: str) -> Path:
    """Run `bench <args>` in the background, in a process group of its own; its output (and exit code) goes to
    data/ui/<time>-<command>.log."""
    folder = config.DATA_DIR / "ui"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"{datetime.now():%Y%m%d-%H%M%S}-{'-'.join(a for a in args if not a.startswith('-'))[:40]}.log"
    command = shlex.join([sys.executable, "-m", "bench", *args])
    with log.open("w") as f:
        f.write(f"$ bench {shlex.join(args)}  (LLM_PROVIDER={provider}, workspace {config.WORKSPACE or 'main'})\n")
        f.flush()
        subprocess.Popen(["/bin/sh", "-c", f'{command}; echo "[exit $?]"'], cwd=config.ROOT, env=env(provider),
                         stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    return log


def now(args: list[str], text: str | None = None) -> tuple[bool, str]:
    """Run a quick `bench <args>` (a settings change, a score, a template save with `text` on its input) and wait: (ok, its output)."""
    done = subprocess.run([sys.executable, "-m", "bench", *args], cwd=config.ROOT, env=env(os.environ.get("LLM_PROVIDER", "ollama")),
                          input=text, capture_output=True, text=True, timeout=300, check=False)
    return done.returncode == 0, (done.stdout + done.stderr).strip()


PAINT = """<style>
.review-text {white-space: pre-wrap; font-size: 0.9em; line-height: 1.6; max-height: 78vh; overflow-y: auto; padding: 8px 10px;
              border: 1px solid rgba(128,128,128,.35); border-radius: 6px}
.review-text .fact {color: #111; border-radius: 2px}
.review-text .f0 {background: #fde68a} .review-text .f1 {background: #bfdbfe} .review-text .f2 {background: #bbf7d0}
.review-text .f3 {background: #fbcfe8} .review-text .f4 {background: #ddd6fe} .review-text .f5 {background: #fed7aa}
.review-text .f6 {background: #a5f3fc} .review-text .f7 {background: #d9f99d}
.review-text .ans {text-decoration: underline 2px; text-underline-offset: 3px; font-weight: 600}
.review-text .rej {border-bottom: 2px dotted #c62828}
.review-text .sel {outline: 2px solid #e11d48; outline-offset: 1px}
</style>"""
COLOURS = 8  # fact colours, cycled


def painted(text: str, spans: list[tuple[int, int, str, str]]) -> str:
    """The text as HTML with each span (start, end, CSS classes, tooltip) marked. Where spans overlap, the piece carries
    every class and every tooltip, so nothing hides another."""
    spans = [(max(0, a), min(len(text), b), c, t) for a, b, c, t in spans if a < b]
    cuts = sorted({0, len(text), *(x for a, b, _, _ in spans for x in (a, b))})
    out = []
    for a, b in zip(cuts, cuts[1:]):
        on = [(c, t) for s, e, c, t in spans if s <= a and b <= e]
        piece = html.escape(text[a:b])
        if on:
            classes = " ".join(dict.fromkeys(" ".join(c for c, _ in on).split()))
            tip = html.escape(" | ".join(dict.fromkeys(t for _, t in on if t)), quote=True)
            piece = f'<span class="{classes}" title="{tip}">{piece}</span>'
        out.append(piece)
    return f"<div class='review-text'>{''.join(out)}</div>"


def answer_spans(question: dict[str, Any], segment_id: str) -> list[tuple[int, int]]:
    """Where each part of a question's answer sits in this section: inside its evidence quotes, found as the audit finds it."""
    from bench.verify import find
    out = []
    for ev in question.get("evidence", []):
        if ev["segment_id"] != segment_id:
            continue
        for part in (question.get("answer") or "").split(";"):
            if hit := find(part.strip(), ev["quote"]):
                out.append((ev["start"] + hit[0], ev["start"] + hit[1]))
    return out


def tail_rows(path: Path, n: int) -> list[dict[str, Any]]:
    """The last n rows of a JSONL file, read from its end (the trace is tens of MB and only grows)."""
    import json
    if not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(size - 4_000_000, 0))
        lines = f.read().decode(errors="replace").split("\n")[1 if size > 4_000_000 else 0 :]  # see pdf.read_jsonl
    rows = []
    for line in lines[-n - 1 :]:
        try:
            rows.append(json.loads(line))
        except ValueError:  # a line cut at the start of the read, or still being written
            continue
    return rows[-n:]


def zipped(files: list[Path]) -> bytes:
    """The files as one zip, made in memory: the UI writes nothing to data/."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.name)
    return buffer.getvalue()


def endpoint_up() -> bool:
    """Whether the self-hosted 31B (GEMMA_URL in .env) answers now; it is down at night. The key is never shown."""
    from urllib.request import Request, urlopen

    from dotenv import dotenv_values
    found = dotenv_values(config.ROOT / ".env")
    url, key = os.environ.get("GEMMA_URL") or found.get("GEMMA_URL"), os.environ.get("GEMMA_API_KEY") or found.get("GEMMA_API_KEY")
    try:
        with urlopen(Request(url.rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}"}), timeout=3) as reply:
            return reply.status == 200
    except (OSError, ValueError, AttributeError):  # down, refused, a bad URL, or none set
        return False


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="eval-bench", layout="wide")
    up = st.cache_data(ttl=60, show_spinner=False)(endpoint_up)()
    with st.sidebar:
        st.title("eval-bench")
        names = workspaces()
        wanted = st.session_state.get("ws", "main")
        name = st.selectbox("Workspace", names, index=names.index(wanted) if wanted in names else 0)
        st.session_state["ws"] = name
        with st.expander("New workspace"):
            new = st.text_input("Name (letters, digits, - and _)")
            if st.button("Create") and new:
                if not new.replace("-", "").replace("_", "").isalnum() or new == "main":
                    st.error("Use letters, digits, - and _ only")
                else:
                    for sub in ("pdfs", "data"):
                        (config.WORKSPACES / new / sub).mkdir(parents=True, exist_ok=True)
                    st.session_state["ws"] = new
                    st.rerun()
        use(name)
        provider = st.radio("Model", ["gemma", "ollama"], index=0 if up else 1,
                            format_func=lambda p: f"31B ({'up' if up else 'down'})" if p == "gemma" else "12B (local)")
        running = busy()
        if running:
            st.warning(f"Running: {running}")
            if st.button("Stop"):
                stop(running)
                st.rerun()
        else:
            st.success("Idle")

    from bench.pdf import read_jsonl

    @st.cache_data(max_entries=32, show_spinner=False)
    def rows_at(path: str, mtime: float) -> list[dict[str, Any]]:  # cached until the file changes
        return read_jsonl(Path(path), missing_ok=True)

    def rows(path: Path) -> list[dict[str, Any]]:
        return rows_at(str(path), path.stat().st_mtime if path.exists() else 0.0)

    tabs = st.tabs(["Overview", "Pipeline", "PDFs", "Review", "Templates", "Results", "Configure", "Agent calls", "Compare"])
    for tab, page in zip(tabs, (overview, pipeline, pdfs, review, templates_tab, results, configure, agent_calls, compare)):
        with tab:
            page(st, rows, running=running, provider=provider)


def overview(st: Any, rows: Any, **_: Any) -> None:
    import json

    import pandas as pd

    from bench import checks, evaluate, export, facts, pdf, questions, segments, templates
    segs = rows(segments.SEGMENTS)
    cols = st.columns(6)
    cols[0].metric("PDFs", len(pdf.pdf_files()))
    cols[1].metric("Sections", len(segs), f"{sum(s['use_for_questions'] for s in segs)} for questions", delta_color="off")
    cols[2].metric("Facts", sum(len(r["facts"]) for r in rows(facts.FACTS)))
    cols[3].metric("General questions", sum(len(r["questions"]) for r in questions.question_rows()))
    cols[4].metric("Template questions", sum(len(r["questions"]) for r in templates.pdf_rows()))
    cols[5].metric("Golden sets", len(export.golden_sets()))
    if st.button("Run all checks"):
        st.dataframe(pd.DataFrame([{"stage": s, "ok": "✓" if ok else "✗", "check": n, "detail": d}
                                   for s, cs in checks.all_checks().items() for n, ok, d in cs]), hide_index=True, width="stretch")
    if scored := list(reversed(evaluate.scored_runs())):
        st.subheader("Scorings")
        table = []
        for run in scored:
            m, stats = json.loads((evaluate.RUNS / run / "manifest.json").read_text()), evaluate.RUNS / run / "stats.json"
            every = json.loads(stats.read_text())["retrieval"]["type"][0] if stats.exists() else {}
            g = m["golden"]
            table.append({"scoring": m.get("name", run), "track": g["track"] + (f" ({', '.join(g['templates'])})" if g.get("templates") else ""),
                          "when": m.get("time", "")[:16].replace("T", " "), "questions": every.get("n"),
                          **{k: every.get(k) for k in ("hit@1", "hit@5", "hit@10")}, "MRR": every.get("rr")})
        st.dataframe(pd.DataFrame(table).style.format({m: "{:.0%}" for m in ("hit@1", "hit@5", "hit@10")} | {"MRR": "{:.2f}"}, na_rep=""),
                     hide_index=True, width="stretch")


def pipeline(st: Any, rows: Any, running: str | None, provider: str, **_: Any) -> None:
    from bench import export
    cols = st.columns([3, 1])
    doc = cols[0].text_input("PDF filter", placeholder="part of a file name")
    force = cols[1].checkbox("Force redo")
    cols = st.columns(5)
    for k, (label, args) in enumerate(STAGES.items()):
        if cols[k % 5].button(label, disabled=bool(running), width="stretch"):
            command = " ".join(args)
            extra = (["--doc", doc] if doc and command in TAKES_DOC else []) + (["--force"] if force and command in TAKES_FORCE else [])
            st.session_state["log"] = str(start([*args, *extra], provider))
            st.rerun()
    logs = sorted((config.DATA_DIR / "ui").glob("*.log"), reverse=True)
    if logs:
        log_name = st.selectbox("Log", [p.name for p in logs], index=next((i for i, p in enumerate(logs) if str(p) == st.session_state.get("log")), 0))

        @st.fragment(run_every=3)
        def tail(log: Path) -> None:  # an argument, not a closure: Streamlit reruns the fragment with the same arguments
            st.code("\n".join(log.read_text(errors="replace").splitlines()[-200:]) or "(starting)", language=None)

        tail(config.DATA_DIR / "ui" / log_name)
    st.subheader("Golden sets")
    from bench.templates import templates
    cols = st.columns([1, 2, 1, 1, 1])
    track = cols[0].radio("Track", ["general", "templates"], horizontal=True)
    chosen = cols[1].multiselect("Templates", sorted(templates()), placeholder="all switched on", disabled=track != "templates", key="golden-templates")
    approved = cols[2].checkbox("Approved only")
    sample = cols[3].number_input("Sample", min_value=0, value=0, step=50, help="Questions to draw; 0 for all")
    if cols[4].button("Write", disabled=bool(running), width="stretch"):
        ok, out = now(["golden", "--track", track, *(["--templates", ",".join(chosen)] if chosen and track == "templates" else []),
                       *(["--approved-only"] if approved else []), *(["--sample", str(sample)] if sample else [])])
        (st.success if ok else st.error)(out)
    if sets := export.golden_sets():
        pick = st.selectbox("Golden set", sets, format_func=lambda p: p.name, key="golden-files")
        files = [f for f in [pick, *export.downloads(pick)] if f.exists()]
        files += [f for f in pick.parent.glob(pick.stem + ".*") if f != pick]  # an older set's combined CSV
        cols = st.columns(len(files) + 1)
        for col, path in zip(cols, files):
            rest = path.name[len(pick.stem):]
            col.download_button(f"set{rest}" if rest.startswith(".") else rest[1:], path.read_bytes(), file_name=path.name, key=f"dl-{path.name}")
        cols[-1].download_button("all (.zip)", zipped(files), file_name=f"{pick.stem}.zip", key=f"zip-{pick.name}")
    if export.WORKBOOK.exists():
        st.download_button("Workbook (.xlsx)", export.WORKBOOK.read_bytes(), file_name=export.WORKBOOK.name)


def pdfs(st: Any, rows: Any, running: str | None, **_: Any) -> None:
    import pandas as pd

    from bench import pdf, segments
    found, pages, segs = pdf.pdf_files(), rows(pdf.PAGES), rows(segments.SEGMENTS)
    ingest, table = {r["file_name"]: r for r in rows(segments.INGEST)}, []
    for p in found:
        r, mine = ingest.get(p.name), [x for x in pages if x["file_name"] == p.name]
        table.append({"pdf": p.name, "MB": round(p.stat().st_size / 1e6, 1), "pages": len(mine),
                      "unreadable pages": sum(x.get("status") not in ("text", "blank") for x in mine),
                      "cut along": r and r.get("segmented_by"), "sections": sum(s["file_name"] == p.name for s in segs),
                      "used": r and r.get("used_for_questions"), "left out": r and r.get("duplicates", 0) + r.get("over_budget", 0)})
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    if pages:
        cols = st.columns([3, 1])
        name = cols[0].selectbox("Page text: PDF", sorted({x["file_name"] for x in pages}))
        numbers = [x["page"] for x in pages if x["file_name"] == name]
        number = cols[1].number_input("Page", min(numbers), max(numbers), min(numbers))
        page = next((x for x in pages if x["file_name"] == name and x["page"] == number), None)
        if page:
            st.caption(f"Printed page {page.get('printed')} · {page.get('status', 'garbled' if page.get('garbled') else 'text')}")
            left, right = st.columns(2)
            left.text_area("Clean text", page["text"], height=300)
            right.text_area("Raw text", page.get("raw_text", ""), height=300)
    uploads = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True, disabled=bool(running))
    if uploads and st.button("Save PDFs"):
        config.PDF_DIR.mkdir(parents=True, exist_ok=True)
        for up in uploads:
            (config.PDF_DIR / Path(up.name).name).write_bytes(up.getvalue())
        st.success(f"Saved {len(uploads)} PDFs")


VERDICTS = (("✓ Approve", "approved"), ("✗ Wrong", "wrong"), ("⚠ Needs fix", "needs-fix"), ("Clear", "clear"))
SHOWN = {"approved": "✓ approved", "wrong": "✗ wrong", "needs-fix": "⚠ needs fix"}


def judge(st: Any, uid: str, item_id: str, reviews: dict[str, dict], earlier: dict[str, tuple[str, dict]]) -> None:
    """A person's verdict on one fact or question: its state, a note, and the buttons (`bench review`, its own lock,
    so you can review during a run). A verdict given to an earlier version at the same id is shown beside it."""
    mine = reviews.get(uid, {})
    if not mine and (old := earlier.get(item_id)) and old[0] != uid:
        st.caption(f"Earlier version: {SHOWN.get(old[1]['verdict'], old[1]['verdict'])} · \"{old[1]['text'][:120]}\""
                   + (f" · {old[1]['note']}" if old[1].get("note") else ""))
    cols = st.columns([4, 1, 1, 1, 1])
    note = cols[0].text_input("Note", value=mine.get("note", ""), key=f"note-{uid}", label_visibility="collapsed",
                              placeholder=SHOWN.get(mine.get("verdict"), "not reviewed") + " · note")
    for col, (label, verdict) in zip(cols[1:], VERDICTS):
        if col.button(label, key=f"{verdict}-{uid}", disabled=verdict == "clear" and not mine,
                      type="primary" if mine.get("verdict") == verdict else "secondary"):
            ok, out = now(["review", uid, "--verdict", verdict, "--note", note])
            if not ok:
                st.session_state["said-r"] = out
            st.rerun()


def review(st: Any, rows: Any, **_: Any) -> None:
    from bench import export, facts, questions, segments, templates
    used = [s for s in rows(segments.SEGMENTS) if s["use_for_questions"]]
    if not used:
        st.info("No sections yet")
        return
    cols = st.columns([1, 2, 2, 3])
    track = cols[0].radio("Track", ["general", "templates"])
    only = cols[0].toggle("Sample only", help=f"The {export.REVIEW_SAMPLE} questions whose verdicts measure the track's error rate")
    tmpl_rows = templates.pdf_rows()
    names = sorted(templates.templates())
    chosen = cols[1].multiselect("Templates", names, default=names, disabled=track != "templates")
    sample: set[str] | None = None
    if only:  # only the sections, questions and facts of the review sample
        sample = set(export.review_sample(track))
        pool = [q for r in questions.question_rows() for q in r["questions"]] if track == "general" else templates.current_questions()
        touched = {sid for q in pool if q["uid"] in sample
                   for sid in {q.get("segment_id") or q["question_id"].rsplit(":", 1)[0], *(ev["segment_id"] for ev in q["evidence"])}}
        used = [s for s in used if s["segment_id"] in touched]
        if not used:
            st.info("No questions to review yet")
            return
    pdf_name = cols[2].selectbox("PDF", sorted({s["file_name"] for s in used}))
    mine = [s for s in used if s["file_name"] == pdf_name]
    sid = cols[3].selectbox("Section", [s["segment_id"] for s in mine],
                            format_func=lambda x: f"{x} · {next(s['title'] for s in mine if s['segment_id'] == x)}")
    section = next(s for s in mine if s["segment_id"] == sid)
    reviews = export.load_reviews()
    earlier = {r["id"]: (u, r) for u, r in reviews.items() if r.get("id")}
    if track == "general":
        frow = {r["segment_id"]: r for r in rows(facts.FACTS)}.get(sid, {"facts": [], "rejected": []})
        kept, rejected_facts = frow["facts"], frow["rejected"]
        qrows = questions.question_rows()
        plan = {(r["group"], it["id"]): it for r in qrows for it in r["plan"]["items"]}
        asked = [{**q, "_why": plan.get((r["group"], q.get("item")), {})} for r in qrows for q in r["questions"]
                 if q.get("segment_id") == sid or any(ev["segment_id"] == sid for ev in q["evidence"])]
        rejected_q = [x for r in qrows for x in r["rejected"] if (x.get("segment_id") or (x["fact_ids"] or [":"])[0].rsplit(":", 1)[0]) == sid]
        all_items = [f["uid"] for r in rows(facts.FACTS) for f in r["facts"]] + [q["uid"] for r in qrows for q in r["questions"]]
    else:
        here = templates.by_section(tmpl_rows).get(sid, {"facts": [], "questions": [], "rejected_facts": [], "rejected": []})
        kept = [f for f in here["facts"] if f["template"] in chosen]
        rejected_facts = [x for x in here["rejected_facts"] if x.get("template") in chosen]
        rejected_q = [x for x in here["rejected"] if x.get("template") in chosen]
        entries = {e["id"]: e for r in tmpl_rows if r["file_name"] == pdf_name for e in r["entries"]}
        asked = [q for q in here["questions"] if q["template"] in chosen]
        all_items = [x["uid"] for x in templates.current_questions("facts") + templates.current_questions() if x["template"] in chosen]
        cat = next((r["sections"].get(sid) for r in tmpl_rows if r["file_name"] == pdf_name), None)
        st.caption(f"Templates: {', '.join(cat['templates']) or 'none'} ({cat['by']})" if cat else "Templates: not run yet")

    if sample is not None:
        asked = [q for q in asked if q["uid"] in sample]
        kept = [f for f in kept if f["fact_id"] in {i for q in asked for i in q["fact_ids"]}]
    shown_items = [f["uid"] for f in kept] + [q["uid"] for q in asked]
    done_here = sum(u in reviews for u in shown_items)
    done_all = sum(u in reviews for u in all_items)
    cols = st.columns(2)
    cols[0].progress(done_here / len(shown_items) if shown_items else 0.0, text=f"Section: {done_here} of {len(shown_items)} reviewed")
    if sample is not None:
        e = export.error_rate(sorted(sample), reviews)
        cols[1].progress(e["reviewed"] / e["size"] if e["size"] else 0.0, text=f"Sample: {e['reviewed']} of {e['size']} reviewed"
                         + (f" · error rate {e['error_rate']:.0%} ({e['interval'][0]:.0%}-{e['interval'][1]:.0%})" if e["reviewed"] else ""))
    else:
        cols[1].progress(done_all / len(all_items) if all_items else 0.0, text=f"Track: {done_all} of {len(all_items)} reviewed")
    if said := st.session_state.pop("said-r", None):
        st.error(said)

    number = {f["fact_id"]: k for k, f in enumerate(kept, start=1)}
    focus = st.selectbox("Highlight", ["nothing"] + [f"F{number[f['fact_id']]}: {f['claim'][:80]}" for f in kept]
                         + [f"{q['question_id']}: {q['question'][:80]}" for q in asked])
    spans = []
    for f in kept:
        k = number[f["fact_id"]]
        outlined = " sel" if focus.startswith(f"F{k}:") else ""
        spans.append((f["start"], f["end"], f"fact f{(k - 1) % COLOURS}{outlined}", f"F{k}: {f['claim']}"))
    for q in asked:
        outlined = " sel" if focus.startswith(f"{q['question_id']}:") else ""
        spans += [(a, b, f"ans{outlined}", f"answer to {q['question_id']}: {q['question']}") for a, b in answer_spans(q, sid)]
    for x in rejected_facts:
        where = (x["start"], x["end"]) if "start" in x else find_in(x.get("quote", ""), section["text"])
        if where:
            spans.append((*where, "rej", f"rejected fact: {x['reason']}"))

    left, right = st.columns([3, 2])
    with left:
        st.caption("colour: fact · underline: answer · red dots: rejected (hover for details)")
        st.markdown(PAINT + painted(section["text"], spans), unsafe_allow_html=True)
    with right:
        by_fact = {f["fact_id"]: [] for f in kept}
        elsewhere = []
        for q in asked:
            (by_fact[q["fact_ids"][0]] if q["fact_ids"] and q["fact_ids"][0] in by_fact else elsewhere).append(q)
        for f in kept:
            k = number[f["fact_id"]]
            with st.container(border=True):
                st.markdown(f"**F{k}** · {f['claim']}")
                if track == "templates":
                    e = entries.get(f.get("entry"), {})
                    why = (f"{f['template']}.{f['intent']} · subject **{f['subject']}** · reader: \"{e.get('detail', '')}\""
                           + (f" · brief: {f['brief']}" if f.get("brief") else ""))
                else:
                    why = f"{f.get('kind', '')} · topic: {f.get('topic', '')}"
                st.caption(f"{why} · pages {f['pages'][0]}-{f['pages'][-1]} · AI reviewer: {f.get('review', {}).get('verdict', '-')}")
                judge(st, f["uid"], f["fact_id"], reviews, earlier)
                for q in by_fact[f["fact_id"]]:
                    question_card(st, q, track, reviews, earlier)
        if elsewhere:
            with st.container(border=True):
                st.markdown("**Across sections**")
                for q in elsewhere:
                    question_card(st, q, track, reviews, earlier)
        rejected = [("fact", x.get("claim", ""), x["reason"]) for x in rejected_facts] + [("question", x["question"], x["reason"]) for x in rejected_q]
        with st.expander(f"Rejected ({len(rejected)})"):
            for what, text, reason in rejected:
                st.markdown(f"- *{what}:* {text}  \n  {reason}")


def find_in(quote: str, text: str) -> tuple[int, int] | None:
    from bench.verify import find
    return find(quote, text) if quote else None


def question_card(st: Any, q: dict[str, Any], track: str, reviews: dict[str, dict], earlier: dict[str, tuple[str, dict]]) -> None:
    """A question under its fact: the question and answer, why it was written, the AI reviewer's flag and your verdict."""
    st.markdown(f"↳ **{q['question_id']}** ({q['type']}) {q['question']}  \n"
                f"answer: *{q.get('answer') or ('none: asks about ' + q['absent_term'] if q.get('absent_term') else '')}*")
    plan = q.get("_why") or {}
    why = (f"planned by {plan.get('by')}" + (f" · brief: {plan['brief']}" if plan.get("brief") else "")
           + (f" · {plan['replaces']} → {plan['absent_term']}" if plan.get("absent_term") else "")) if track == "general" else (
        f"{q['template']}.{q['intent']} · subject {q['subject']}")
    review = q.get("review", {})
    st.caption(f"{why} · facts {', '.join(q['fact_ids'])} · AI reviewer: {review.get('verdict', '-')}"
               + (f" ({review['reason']})" if review.get("reason") else "") + (f" · repair of: {q['repair_of']}" if q.get("repair_of") else ""))
    judge(st, q["uid"], q["question_id"], reviews, earlier)


RAMP = ("#1757ac", "#257de0", "#519ced", "#84b9f3", "#9c9c9c")  # where the answer came, best first (one blue ramp), then grey for a miss
LINE = "#257de0"  # a single series: the palette's first slot
PAIR = ("#257de0", "#f47230")  # two runs side by side: the palette's first two slots
QUARTERS = [0, 0.25, 0.5, 0.75, 1]  # percentage ticks: fewer, so none collide


def compared(st: Any, a: str, b: str) -> None:
    """Two runs' hit@k curves on the questions both scored: the higher line finds answers sooner."""
    import altair as alt
    import pandas as pd

    from bench import evaluate
    (ra, _), (rb, _) = evaluate.run_results(a), evaluate.run_results(b)
    ka, kb = ({r["uid"]: r for r in rs if r.get("uid") and r.get("answerable", True)} for rs in (ra, rb))
    both = sorted(ka.keys() & kb.keys())
    if not both:
        return
    names = [describe(a), describe(b)]
    curve = pd.DataFrame([{**c, "run": name, "95% interval": evaluate.between(c["low"], c["high"])}
                          for name, k in zip(names, (ka, kb)) for c in evaluate.hit_curve([k[u] for u in both])])
    st.subheader(f"hit@k on the {len(both)} questions both scored")
    color = alt.Color("run:N", scale=alt.Scale(domain=names, range=list(PAIR)), legend=alt.Legend(title=None, orient="top", labelLimit=420))
    base = alt.Chart(curve).encode(x=alt.X("k:Q", scale=alt.Scale(domain=[1, 10]), axis=alt.Axis(tickCount=10, title="results read (k)")),
                                   y=alt.Y("rate:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", values=QUARTERS, title="answer found in the first k")),
                                   color=color)
    st.altair_chart((base.mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=64, filled=True)).encode(
        tooltip=["run:N", alt.Tooltip("k:Q", title="results read"), alt.Tooltip("rate:Q", format=".0%", title="found"), "95% interval:N"])
        ).properties(height=280), width="stretch")


def describe(run: str) -> str:
    """A scored run as the reader knows it: its name, the golden set's track and templates, and when."""
    import json

    from bench import evaluate
    m = json.loads((evaluate.RUNS / run / "manifest.json").read_text())
    g = m.get("golden") or {}
    if not g:
        return f"{run} (bench evaluate, before golden sets)"
    track = g.get("track", "?") + (f" ({', '.join(g['templates'])})" if g.get("templates") else "")
    return f"{m.get('name', run)} · {track} · {run[:13]}"


def scored_charts(st: Any, answerable: list[dict[str, Any]], key: str, groups: list[str]) -> None:
    """The scoring as charts, each with what it shows in plain words: where the answer came per group, the hit@k curve,
    and hit@5 per group with its interval. Every chart has hover values and a table underneath."""
    import altair as alt
    import pandas as pd

    from bench import evaluate
    label = "question type" if key == "type" else "template intent"
    first = {g: sum(r["first_rank"] == 1 for r in answerable if r[key] == g) / max(1, sum(r[key] == g for r in answerable)) for g in groups}
    order = sorted(groups, key=lambda g: -first[g])
    dist = pd.DataFrame([{label: g, "where": b, "rank": i, "questions": sum(evaluate.bucket(r["first_rank"]) == b for r in answerable if r[key] == g)}
                         for g in groups for i, b in enumerate(evaluate.BUCKETS)])
    dist["share"] = dist["questions"] / dist.groupby(label)["questions"].transform("sum").clip(lower=1)
    st.subheader("Where the answer was found")
    st.altair_chart(alt.Chart(dist).mark_bar(size=18).encode(
        y=alt.Y(f"{label}:N", sort=order, title=None),
        x=alt.X("share:Q", stack="normalize", axis=alt.Axis(format="%", values=QUARTERS, title="share of questions")),
        color=alt.Color("where:N", sort=list(evaluate.BUCKETS), scale=alt.Scale(domain=list(evaluate.BUCKETS), range=list(RAMP)),
                        legend=alt.Legend(title="first passage holding the answer", orient="top")),
        order=alt.Order("rank:Q"),
        tooltip=[f"{label}:N", "where:N", "questions:Q", alt.Tooltip("share:Q", format=".0%")]).properties(height=30 * len(groups) + 40),
        width="stretch")

    curve = pd.DataFrame(evaluate.hit_curve(answerable))
    curve["95% interval"] = [evaluate.between(lo, hi) for lo, hi in zip(curve["low"], curve["high"])]
    st.subheader("hit@k")
    base = alt.Chart(curve).encode(x=alt.X("k:Q", scale=alt.Scale(domain=[1, 10]), axis=alt.Axis(tickCount=10, title="results read (k)")))
    st.altair_chart((base.mark_area(opacity=0.12, color=LINE).encode(y=alt.Y("low:Q", scale=alt.Scale(domain=[0, 1]),
                                                                            axis=alt.Axis(format="%", values=QUARTERS, title="answer found in the first k")), y2="high:Q")
                     + base.mark_line(color=LINE, strokeWidth=2, point=alt.OverlayMarkDef(size=64, filled=True, color=LINE)).encode(
                         y="rate:Q", tooltip=[alt.Tooltip("k:Q", title="results read"), alt.Tooltip("rate:Q", format=".0%", title="found"),
                                              "95% interval:N"])).properties(height=280), width="stretch")

    rows5 = []
    for g in groups:
        mine = [r for r in answerable if r[key] == g]
        hit = sum(bool(r["first_rank"]) and r["first_rank"] <= 5 for r in mine)
        low, high = evaluate.wilson(hit, len(mine))
        rows5.append({label: g + (" *" if len(mine) < evaluate.SMALL else ""), "hit@5": hit / len(mine), "low": low, "high": high,
                      "questions": len(mine), "95% interval": evaluate.between(low, high)})
    five = pd.DataFrame(rows5).sort_values("hit@5", ascending=False)
    st.subheader(f"hit@5 by {label}")
    y = alt.Y(f"{label}:N", sort=list(five[label]), title=None)
    bars = alt.Chart(five).mark_bar(size=16, cornerRadiusEnd=4, color=LINE).encode(
        y=y, x=alt.X("hit@5:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", values=QUARTERS, title="hit@5")),
        tooltip=[f"{label}:N", alt.Tooltip("hit@5:Q", format=".0%"), "95% interval:N", "questions:Q"])
    rule = alt.Chart(five).mark_rule(color="#666666").encode(y=y, x="low:Q", x2="high:Q")
    text = alt.Chart(five).mark_text(align="left", dx=6).encode(y=y, x="high:Q", text=alt.Text("hit@5:Q", format=".0%"))
    st.altair_chart((bars + rule + text).properties(height=30 * len(groups) + 40), width="stretch")
    with st.expander("Table"):
        st.dataframe(five.drop(columns=["low", "high"]).style.format({"hit@5": "{:.0%}"}), hide_index=True, width="stretch")


def answer_charts(st: Any, answerable: list[dict[str, Any]], unanswerable: list[dict[str, Any]]) -> None:
    """A chatbot's answers: the four outcomes, and the unanswerable questions it declined."""
    import altair as alt
    import pandas as pd

    from bench import evaluate
    answered = [r for r in answerable if "outcome" in r]
    if not answered:
        return
    st.subheader("Answers")
    df = pd.DataFrame([{"outcome": o, "questions": sum(r["outcome"] == o for r in answered)} for o in evaluate.OUTCOMES])
    df["share"] = df["questions"] / len(answered)
    y = alt.Y("outcome:N", sort=list(evaluate.OUTCOMES), title=None, axis=alt.Axis(labelLimit=360))
    bars = alt.Chart(df).mark_bar(size=16, cornerRadiusEnd=4, color=LINE).encode(
        y=y, x=alt.X("share:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", values=QUARTERS, title="share of answers")),
        tooltip=["outcome:N", "questions:Q", alt.Tooltip("share:Q", format=".0%")])
    text = bars.mark_text(align="left", dx=6).encode(text=alt.Text("share:Q", format=".0%"))
    st.altair_chart((bars + text).properties(height=170), width="stretch")
    replied = [r for r in unanswerable if "declined" in r]
    if replied:
        declined = sum(r["declined"] for r in replied)
        st.metric("Unanswerable questions declined", f"{declined} of {len(replied)}")


def results(st: Any, rows: Any, **_: Any) -> None:
    import pandas as pd

    from bench import evaluate
    scored = list(reversed(evaluate.scored_runs()))
    if not scored:
        st.info("No scorings yet")
        return
    run = st.selectbox("Scoring", scored, format_func=describe)
    found = rows(evaluate.RUNS / run / "results.jsonl")
    key = "intent" if any("intent" in r for r in found) else "type"
    groups = sorted({r[key] for r in found if r["answerable"]})
    cols = st.columns([3, 2])
    chosen = cols[0].multiselect("Question types" if key == "type" else "Template intents", groups, default=groups)
    split = cols[1].radio("Split", ["both", "dev", "held-out"], horizontal=True)
    answerable = [r for r in found if r["answerable"] and r[key] in chosen and split in ("both", r["split"])]
    unanswerable = [r for r in found if not r["answerable"] and split in ("both", r["split"])]
    if not answerable:
        st.info("No answerable questions here")
        return
    n = len(answerable)
    tiles = st.columns(5)
    for col, k in zip(tiles, (1, 5, 10)):
        hit = sum(bool(r["first_rank"]) and r["first_rank"] <= k for r in answerable)
        col.metric(f"hit@{k}", f"{hit / n:.0%}", help=f"95% interval: {evaluate.between(*evaluate.wilson(hit, n))}")
    tiles[3].metric("MRR", f"{sum(r['rr'] for r in answerable) / n:.2f}")
    tiles[4].metric("Questions", n)
    scored_charts(st, answerable, key, chosen)
    answer_charts(st, answerable, unanswerable)

    st.subheader("Questions")
    misses = st.checkbox("Misses only (not in the top 10)")
    shown = [r for r in answerable + unanswerable if not misses or (r["answerable"] and not r["hit@10"])]
    pick = st.dataframe(pd.DataFrame([{"id": r["question_id"], key: r.get(key), "split": r["split"], "question": r["question"],
                                       "found at": evaluate.bucket(r["first_rank"]) if r["answerable"] else "(unanswerable)",
                                       **({"outcome": r.get("outcome") or ("declined" if r.get("declined") else "answered anyway" if "declined" in r else "")}
                                          if any("answer" in x for x in found) else {})} for r in shown]),
                        hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row")
    if pick.selection.rows:
        question_detail(st, shown[pick.selection.rows[0]])


def question_detail(st: Any, r: dict[str, Any]) -> None:
    """One scored question: the golden answer and quote, the system's answer, and every passage it returned, the ones
    holding the answer in green with the quote and the answer marked inside."""
    from bench.verify import find
    st.markdown("**Golden answer:** " + (r.get("golden_answer") or "(none: the documents can't answer this)"))
    for quote in r["expected"]:
        st.caption(f"Quote: \"{' '.join(quote.split())}\"")
    if "answer" in r:
        st.markdown(f"**System's answer:** {r['answer'] or '(empty)'}" + (f"  \n*{r['outcome']}*" if r.get("outcome") else ""))
    st.markdown(f"**Passages** ({len(r['passages'])}) · ✅ holds the answer · ● used in the answer")
    for p in r["passages"]:
        source, text = p.get("source") or {}, p.get("text", "")
        marks = [(a, b, "fact f2", "the evidence quote") for q in r["expected"] if (hit := find(q, text)) for a, b in [hit]]
        marks += [(a, b, "ans", "the answer") for part in (r.get("golden_answer") or "").split(";") if (hit := find(part.strip(), text)) for a, b in [hit]]
        head = (f"{p['rank']}. {'● ' if p.get('used') else ''}{source.get('pdf', '')} p{(source.get('pages') or ['?'])[0]}"
                + (f" · score {p['score']:.3f}" if isinstance(p.get("score"), (int, float)) else ""))
        with st.container(border=True):
            st.markdown(("✅ " if p.get("holds") else "") + head)
            st.markdown(PAINT + painted(text, marks if p.get("holds") else []), unsafe_allow_html=True)


def templates_tab(st: Any, rows: Any, running: str | None, provider: str, **_: Any) -> None:
    import pandas as pd

    from bench import pdf, segments, templates
    try:
        tmpls, topics, made = templates.templates(), templates.load_topics(), templates.pdf_rows()
    except config.BenchError as exc:
        st.error(str(exc))
        return
    numbers = {n: Counter() for n in tmpls}
    for r in made:
        for c in r["sections"].values():
            for n in c["templates"]:
                if n in numbers:
                    numbers[n]["sections"] += 1
        for field, label in (("facts", "facts"), ("questions", "questions"), ("rejected_facts", "rejected"), ("rejected", "rejected")):
            for x in r[field]:
                if x.get("template") in numbers:
                    numbers[x["template"]][label] += 1
    st.dataframe(pd.DataFrame([{"template": n, "on": templates.is_on(topics, n, t), "intents": len(t.intents),
                                "sections": numbers[n]["sections"], "facts": numbers[n]["facts"], "questions": numbers[n]["questions"],
                                "rejected by the audit": numbers[n]["rejected"]} for n, t in tmpls.items()]
                              + [{"template": f"{n} (draft)"} for n in templates.drafts()]), hide_index=True, width="stretch")

    def change(args: list[str], text: str | None = None) -> None:
        st.session_state["said-t"] = now(args, text)

    st.subheader("Edit")
    files = [("final", n) for n in tmpls] + [("draft", n) for n in templates.drafts()]
    if files:
        label = st.selectbox("Template", [f"{kind}: {n}" for kind, n in files])
        kind, name = label.split(": ")
        path = (templates.TEMPLATES_DIR if kind == "final" else templates.DRAFTS_DIR) / f"{name}.toml"
        text = st.text_area("TOML", path.read_text(), height=480, key=f"edit-{label}", disabled=kind == "final")
        try:
            parsed = templates.parse(text, name)
            st.success(f"Valid: {len(parsed.intents)} intents ({', '.join(parsed.intents)})")
        except config.BenchError as exc:
            st.error(str(exc))
        cols = st.columns(3)
        if kind == "draft":
            if cols[0].button("Save draft", disabled=bool(running)):
                change(["templates", "save", name, "-"], text)
            if cols[1].button("Finalise", disabled=bool(running)):
                change(["templates", "finalise", name])
                st.rerun()
        elif cols[0].button("Revise as a draft", disabled=bool(running) or name in templates.drafts()):
            change(["templates", "revise", name])
            st.rerun()
    if said := st.session_state.pop("said-t", None):
        (st.success if said[0] else st.error)(said[1] or "done")

    st.subheader("New draft from a PDF")
    cols = st.columns([2, 3, 1])
    new_name = cols[0].text_input("Name", placeholder="e.g. breeding", key="draft-name")
    doc = cols[1].selectbox("PDF", [p.name for p in pdf.pdf_files()], key="draft-pdf")
    if cols[2].button("Draft", disabled=bool(running) or not new_name or not doc):
        st.session_state["log"] = str(start(["templates", "draft", new_name, "--doc", doc], provider))
        st.info("Drafting: log in the Pipeline tab")

    st.subheader("Switches")
    for tname, t in tmpls.items():
        on = templates.is_on(topics, tname, t)
        cols = st.columns([1, 4])
        if cols[0].toggle(tname, value=on, key=f"t-{tname}", disabled=bool(running)) != on:
            change(["templates", "on" if not on else "off", tname])
            st.rerun()
        with cols[1].expander(t.description[:90]):
            for iname in t.intents:
                ion = templates.is_on(topics, tname, t, iname)
                if st.toggle(iname, value=ion, key=f"i-{tname}-{iname}", disabled=bool(running) or not on) != ion:
                    change(["templates", "on" if not ion else "off", tname, iname])
                    st.rerun()
    st.subheader("A section's templates")
    used = [s["segment_id"] for s in rows(segments.SEGMENTS) if s["use_for_questions"]]
    if used:
        cols = st.columns([2, 3, 1])
        sid = cols[0].selectbox("Section", used)
        current = topics["sections"].get(sid)
        names = cols[1].multiselect("Templates", list(tmpls), default=current or [], placeholder="none", key="section-templates")
        if cols[2].button("Save", disabled=bool(running)):
            change(["templates", "assign", sid, ",".join(names) or "none"])
        if current is not None and cols[2].button("Auto", disabled=bool(running)):
            change(["templates", "assign", sid, "auto"])


def configure(st: Any, rows: Any, running: str | None, **_: Any) -> None:
    import pandas as pd

    from bench import pdf, questions, templates
    topics = templates.load_topics()

    def change(args: list[str]) -> None:
        st.session_state["said"] = now(args)

    st.subheader("Multi-hop groups")
    if topics["groups"]:
        st.dataframe(pd.DataFrame([{"group": g, "pdfs": ", ".join(ps)} for g, ps in topics["groups"].items()]), hide_index=True)
    cols = st.columns([2, 4, 1])
    gname = cols[0].text_input("Group")
    members = cols[1].multiselect("PDFs", [p.name for p in pdf.pdf_files()],
                                  default=topics["groups"].get(gname, []))
    if cols[2].button("Save group", disabled=bool(running) or not gname):
        change(["group", gname, ",".join(members) or "none"])
    if said := st.session_state.pop("said", None):
        (st.success if said[0] else st.error)(said[1] or "done")
    with st.expander("question_types.toml and vocab.toml"):
        st.code(config.QUESTION_TYPES.read_text(), language="toml")
        st.code(questions.VOCAB.read_text(), language="toml")


def agent_calls(st: Any, rows: Any, **_: Any) -> None:
    import pandas as pd

    from bench import llm
    trace = list(reversed(tail_rows(llm.TRACE, TRACE_TAIL)))
    pick = st.dataframe(pd.DataFrame([{"time": t["time"], "role": t["role"], "label": t["label"], "model": t["model"], "seconds": t["seconds"],
                                       "in": t.get("input_tokens"), "out": t.get("output_tokens"), "error": t.get("error")} for t in trace]),
                        hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row")
    if pick.selection.rows:
        call = trace[pick.selection.rows[0]]
        left, right = st.columns(2)
        left.text_area("Prompt", call.get("prompt", ""), height=400)
        right.json(call.get("output") or {"error": call.get("error")})


def compare(st: Any, rows: Any, **_: Any) -> None:
    from bench import evaluate, export
    kept = list(reversed(evaluate.runs()))
    if len(kept) >= 2:
        cols = st.columns(2)
        a = cols[0].selectbox("Run A", kept, index=1, format_func=describe)
        b = cols[1].selectbox("Run B", kept, index=0, format_func=describe)
        if st.button("Compare"):
            try:
                compared(st, a, b)
                st.markdown(evaluate.compare(a, b))
            except config.BenchError as exc:
                st.error(str(exc))
    st.subheader("Score a results file")
    goldens = export.golden_sets()
    if not goldens:
        st.info("No golden sets yet")
        return
    cols = st.columns(3)
    golden = cols[0].selectbox("Golden set", [p.name for p in goldens])
    name = cols[1].text_input("Name", placeholder="e.g. dense, chatbot", key="score-name")
    decline = cols[2].text_input("Decline phrase", "I don't know")
    upload = st.file_uploader("Results file", type=["jsonl"])
    if upload and st.button("Score it"):
        target = config.DATA_DIR / "ui" / Path(upload.name).name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(upload.getvalue())
        ok, out = now(["score", str(target), "--golden", str(export.GOLDEN / golden), "--decline", decline, *(["--name", name] if name else [])])
        (st.markdown if ok else st.error)(out)


if __name__ == "__main__":
    main()
