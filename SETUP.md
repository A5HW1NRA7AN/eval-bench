# Setup and usage

How to install eval-bench, run the pipeline and read its results. For what the project is and how it works, see the [README](README.md).

## Contents

1. [Requirements](#1-requirements)
2. [Install](#2-install)
3. [Configure](#3-configure)
4. [Add PDFs](#4-add-pdfs)
5. [Run the pipeline](#5-run-the-pipeline)
6. [Check, review and export golden sets](#6-check-review-and-export-golden-sets)
7. [Web UI](#7-web-ui)
8. [Workspaces](#8-workspaces)
9. [Choose the model](#9-choose-the-model)
10. [Templates, groups and question types](#10-templates-groups-and-question-types)
11. [Score a search system or chatbot](#11-score-a-search-system-or-chatbot)
12. [Compare scorings](#12-compare-scorings)
13. [Re-runs, caching and fingerprints](#13-re-runs-caching-and-fingerprints)
14. [Tests](#14-tests)
15. [Contributing](#15-contributing)
16. [Troubleshooting](#16-troubleshooting)

## 1. Requirements

| Tool | Used for |
|---|---|
| [uv](https://docs.astral.sh/uv/) | Python 3.11–3.13 and the dependencies (`.python-version` picks 3.12) |
| [Ollama](https://ollama.com) | the local fallback LLM `gemma4:12b` (about 8 GB) |

To use the primary model, the self-hosted Gemma 4 31B, you also need its URL and key from the team. Without them, everything runs on the local 12B.

## 2. Install

```bash
git clone <this repository> eval-bench && cd eval-bench

uv sync --locked                 # the dependencies, exactly as in uv.lock
ollama pull gemma4:12b           # the local LLM (skip it if you'll only use the 31B)
```

**Ollama's context length must be at least 32K.** Set it in the Ollama app's settings, or start the server with `OLLAMA_CONTEXT_LENGTH=32768 ollama serve`. The code can't set it per request.

Check that Ollama is up: `ollama list` shows `gemma4:12b`.

## 3. Configure

```bash
cp .env.example .env
```

`.env` is git-ignored: keys stay in it and are never committed. Every setting:

| Setting | Default | What it does |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` (the local 12B) or `gemma` (the self-hosted 31B) |
| `OLLAMA_URL` | `http://localhost:11434/v1` | Ollama's OpenAI-compatible API |
| `OLLAMA_MODEL` | `gemma4:12b` | the local LLM |
| `GEMMA_URL` | *(blank)* | the 31B endpoint, an OpenAI-compatible URL ending in `/v1` (from the team) |
| `GEMMA_API_KEY` | *(blank)* | its key (from the team) |
| `GEMMA_MODEL` | `gemma-4-31b-it` | the remote model's name |
| `LLM_REASONING` | `none` | the `reasoning_effort` sent to the model; leave it empty to send none |
| `LLM_CONCURRENCY` | per model, see [§9](#9-choose-the-model) | LLM calls at once |
| `ORCHESTRATOR_TEXT_CHARS` | per model, see [§9](#9-choose-the-model) | how much PDF text the template orchestrator may read |
| `MAX_PDF_CHARS` | `300000` | characters of sections one PDF may give questions from (its first section is always taken), see [§4](#4-add-pdfs); `0` means no cap |

## 4. Add PDFs

Copy the PDFs into `pdfs/` itself, each with its own name: a PDF in a subfolder stops the run. The folder is git-ignored, so PDFs are never committed.

The pipeline reads each PDF's text layer and doesn't run OCR. Every page gets a status; the text of `garbled`, `broken_font`, `legacy_font` and `not_english` pages is left out, and the captions on `image_only` pages are kept:

| Status | The page |
|---|---|
| `text` | has text in English |
| `image_only` | is a scan or a picture, with no text layer |
| `blank` | has no text |
| `garbled` | has a bad OCR layer |
| `broken_font` | extracts as replacement characters |
| `legacy_font` | is Indian-language text in an old font, which extracts as Latin junk such as `Ãkþwyku{kt` |
| `not_english` | is in an Indian script, such as Gujarati or Devanagari |

**Sections.** A PDF with a printed table of contents is cut into one section per chapter. Without one, a PDF of up to 30,000 characters stays one section, and a larger one is cut along its bookmarks, else the headings marked in its layout, else runs of pages of about 30,000 characters. A section longer than 60,000 characters is cut into runs of pages.

**What gets questions.** Front matter (in a large PDF without a table of contents, the pages before the page printed 1, when a contents page or a heading such as Foreword shows they are front matter), boilerplate, back matter, covers and very short sections don't. Nor does a section whose text is 80% or more in a larger PDF (an older edition, say), or one past its PDF's budget: each PDF gives questions from at most `MAX_PDF_CHARS` (300,000) characters of sections, taken in a fixed order, so one big book doesn't crowd out the booklets. `bench check segment` shows the totals, and the UI's PDFs tab shows, per PDF, its unreadable pages, how it was cut and how many sections were used and left out; `data/segments.jsonl` gives each section's reason.

## 5. Run the pipeline

The questions come in two **tracks** that are never mixed: the *general* track (facts, then general questions, covering every section) and the *templates* track (questions aimed at what people ask about a kind of document, see [§10](#10-templates-groups-and-question-types)). Run one or both:

```bash
uv run bench run                     # both tracks: segment → facts → questions → templates run
uv run bench run --track general     # segment → facts → questions
uv run bench run --track templates   # segment → templates run
```

Each stage's output is checked before the next one starts. A run ends by writing one golden set per track it ran (see [§6](#6-check-review-and-export-golden-sets)), then the workbook.

Or run one stage at a time:

| Command | Needs | Writes to `data/` |
|---|---|---|
| `uv run bench segment` | the LLM, for printed tables of contents | `pages.jsonl`, `tocs.jsonl`, `ingest.jsonl`, `segments.jsonl` |
| `uv run bench facts` | the LLM | `facts.jsonl` |
| `uv run bench questions` | the LLM | `questions.jsonl` |
| `uv run bench templates run` | the LLM | `templates.jsonl` |

Useful options:

| Option | Applies to | Effect |
|---|---|---|
| `--doc <text>` | facts, questions, templates run | only PDFs whose file name contains the text |
| `--force` | facts, questions, templates run | redo rows that are already current |
| `--max-facts N` | facts | facts per section (default: one per 3,000 characters, 3–15) |
| `--refresh` | segment | extract every PDF's pages again (new, changed and removed PDFs are picked up anyway) |
| `bench -v <command>` | any | also print each agent's prompt and answer |
| `bench --no-cache <command>` | any | ask the model again instead of using cached answers |

**Stopping and resuming.** `segment` saves after extracting each PDF, `facts` after every section, `questions` after every group of PDFs, and `templates run` after every PDF, so Ctrl-C never loses finished work or corrupts a file. Each one starts with a line such as `[12/296] <section> · 10m 05s · ETA 4h 21m`: the time so far, and the time left at the average pace so far. A section that fails (say, the endpoint is down) is left for later; after 3 failures in a row the stage stops. Run the same command again to resume.

An answer the model gives that can't be read, even when asked again as plain text, doesn't stop a stage: the section, group or PDF keeps what the other calls gave, the call is recorded on its row (`failed_calls`), and the next run redoes that row. The calls before it come from the cache; once it answers, the calls that build on it are asked again. `bench check` counts such calls per section, group or PDF.

Only one writing command runs at a time per data folder.

### Running a large library

A library of dozens of PDFs takes hours of model time. To get through it in one go:

1. **Give it a workspace** ([§8](#8-workspaces)): copy the PDFs flat into `workspaces/<name>/pdfs/`, and copy `data/cache/` into `workspaces/<name>/data/`, so answers already paid for are reused wherever the prompts are the same.
2. **Segment first**: `BENCH_WORKSPACE=<name> uv run bench segment`, then read `BENCH_WORKSPACE=<name> uv run bench check segment` and the UI's PDFs tab to see what was read, how each PDF was cut, and what was used and left out.
3. **Keep the machine awake**: on macOS, run under `caffeinate -i`, for example `BENCH_WORKSPACE=<name> caffeinate -i uv run bench run --track general`. To run from the UI, start the UI that way: `caffeinate -i uv run --extra ui bench ui`. Keep a laptop's lid open: `caffeinate` doesn't stop a closed lid from sleeping the Mac.
4. **Use the 31B only** (`LLM_PROVIDER=gemma`). When its endpoint goes down in the evening, the stage stops after 3 failures in a row; run the same command the next morning and it carries on. Don't switch to the 12B halfway: the golden set would mix models.
5. **Leave the code alone until it ends**: no edits to `bench/`, `question_types.toml`, `vocab.toml` or `templates/`, and no branch switches. Fingerprints don't reliably catch a change made mid-run: facts rows cover only the prompt texts, and question and template rows read their builders' code from disk as each row is saved, so a run could mix rows made by old and new code.

## 6. Check, review and export golden sets

```bash
uv run bench check                                          # every stage's saved output, without the LLM (or one stage: bench check facts)
uv run bench quality --name baseline                        # how well the agents did, by code from the rows -> data/quality/
uv run bench quality --compare baseline after               # what changed between two measurements, with 95% intervals
uv run bench export                                         # everything in one workbook: data/bench.xlsx
uv run bench golden --track general                         # the general track's golden set
uv run bench golden --track templates                       # the templates track: every switched-on template
uv run bench golden --track templates --templates animal_care,govt_scheme   # only these templates
uv run bench review <uid> [<uid> ...] --verdict approved    # or wrong, needs-fix, clear; --note "why"
uv run bench golden --track general --approved-only         # only the facts and questions you approved
uv run bench golden --track general --sample 300            # a stratified sample of 300 questions and their facts (--seed for another)
```

**A golden set** is what you hand over: one track's questions and facts, never both tracks in one file. It is written to `data/golden/` as JSON, named after what it holds, for example `golden-qa_templates-animal_care_4pdfs_2026-12-07_56d517a0d433.json`:
- **Name:** the track (and its templates), the sample size if drawn, how many PDFs, the date, and an id computed from the content, the verdicts and the sample.
- **JSON:** a `golden` header, then `questions` (answer, evidence, the facts they come from, split, verdict) and `facts` (claim, verbatim quote, PDF, pages, position). The header holds the track, templates, PDFs, models and code version; counts by PDF, type, template, intent, split and verdict; the review sample and its error rate (below); the generation numbers and the quality metrics (`bench quality`, below) of the whole track; `corpus`, every PDF read with its doc_id and its pages by status; and `config`, a hash of `question_types.toml`, `vocab.toml`, `topics.json` and, for the templates track, every final template.
- **Downloads** beside it, each named `<set>_<file>`. In the UI's Pipeline tab, each one downloads separately or all together as a zip. Cells can't run as formulas.

  | File | What it holds |
  |---|---|
  | `questions.csv` | the questions alone: uid, question, answer, type, split, answerable (for an evaluation repo; `bench score` matches results by uid) |
  | `questions-with-sources.csv` | each question with its facts (uids and claims), PDF, pages, section, quote, template, intent and subject, split, and verdicts |
  | `facts.csv` | every fact: claim, quote, PDF, pages, section, template, intent and subject (or topic), verdicts |
  | `stats.md`, `stats.json` | the header as a page and as JSON: the counts, the review's error rate, the generation numbers and quality metrics, the corpus and the config |
- **A sample** (`--sample N`) draws N questions stratified by PDF, type and split, each in proportion (the per-PDF budget, `MAX_PDF_CHARS`, already keeps one PDF from crowding out the rest). Its facts are the ones its questions use. A larger sample holds a smaller one, and the same seed always draws the same sample.
- **Never overwritten.** Exporting an unchanged set reuses its files and only writes downloads it lacks (so a set from before downloads gets them); any change (a new question, a verdict) makes new files.
- **Refused** while the track fails a check.

**Your review.** The UI's **Review** tab, or `bench review`, records a verdict on any fact or question by its `uid` (in the golden files and the workbook) in `data/reviews.json`, with your note and the item's text. Verdicts never change what is generated (the regex audit decides that); golden sets carry them, and `--approved-only` keeps approved items. It takes its own lock, so you can review while a stage runs.

**The review sample and error rate.** Each track has a fixed review sample: the first 150 of all its questions in sample order (seed 0; for the templates track, every template, whatever a set or the Review tab picks), stratified the same way, so a `--sample` of 150 or more at the default seed holds it. It changes only when the questions do. Review them in the Review tab with **Sample only** switched on. The share of reviewed ones you mark wrong or needs-fix is the track's error rate, shown there and in each golden set's header and stats with its 95% interval.

**How well the agents did.** `bench quality` measures each track from its saved rows, by code alone (no LLM): for facts, the share the audit kept and the rejections by rule, the AI reviewer's flags and rewrites, how much of the fact budget was filled and how many sections got facts; for the question plan, the calls with no usable answer, the items code added for sections it left out and the items code refused; for questions, the share kept and passing at the first try, first-try failures by rule, repairs that passed, the ones the AI reviewer's rewrite broke, duplicates and near-duplicates (of a question on the same facts, or on other facts: two such questions can't both have one clear answer), and the sections and facts used; for templates, how sections were categorised, the reader entries code dropped and why, the plan's calls and picks, and the stated intents a question covers; and the error rate people found in the review sample. Shares come with their 95% interval. A track that fails a check is left out, so no number comes from rows made with other inputs. Each measurement is kept in `data/quality/`, and each golden set's header and stats carry its track's. `--compare A B` (a unique part of each name, or a file's path) shows each metric before and after and the change, with the 95% interval of the change for shares, marked better or worse when the interval leaves out zero. About one share in 20 crosses by chance when nothing changed (the comparison says how many that is), and items of one section aren't independent, so check that a change fits what was changed. Prompt, type and template changes are judged on these numbers and on your verdicts, never on retrieval scores.

Every agent call is shown live in the terminal: what it worked on, what it returned, its time and tokens, and each audit verdict with its reason.

**What's in `data/`** (git-ignored):

| File | What it holds |
|---|---|
| `golden/` | every golden set written, as JSON with its CSV and stats downloads (see above) |
| `reviews.json` | your verdicts on facts and questions, by uid |
| `bench.xlsx` | every stage's output and checks as readable sheets, and the agent calls summed per run and role |
| `pages.jsonl`, `ingest.jsonl` | each page's clean text, status and marked headings; per PDF, its page statuses, how it was cut, and how many sections were used and left out |
| `tocs.jsonl` | each printed table of contents that cut its PDF, as the model parsed it, so a re-run on any model cuts the PDF the same way (delete the file to parse them again) |
| `segments.jsonl` | the sections, with their text, page map and headings |
| `facts.jsonl` | per section: verified facts, and rejected ones with their reasons |
| `questions.jsonl` | per group of PDFs: the plan, verified questions with their evidence, and rejected ones |
| `templates.jsonl` | per PDF: the template plan, facts and questions, and rejected ones |
| `quality/` | each `bench quality`: the metrics of every track that passed its checks, with the code, models and config hashes |
| `runs/<run>/` | each `bench score`: its report, the scored questions with the passages returned, `manifest.json` (golden set, results file, scoring rule) and `stats.json` |
| `topics.json`, `coverage.md` | your template switches and overrides and your groups of PDFs; the template coverage report |
| `compare.md` | the latest `bench compare` |
| `trace.jsonl`, `cache/` | every agent call (prompt, output, tokens, time), and every LLM answer |
| `ui/` | the UI's command logs and uploads |

## 7. Web UI

```bash
uv run --extra ui bench ui       # then open http://127.0.0.1:8501 (--port to change it)
```

Streamlit is an optional extra, and `--extra ui` installs it. A later `uv sync --locked` removes it again, so keep `--extra ui` in the command.

| Tab | What it shows or does |
|---|---|
| Overview | counts, every check, and every scoring in one table (hit@1, hit@5, hit@10, MRR) |
| Pipeline | runs any stage or track, the workbook and coverage, with live logs; writes golden sets (whole or a sample) and downloads each file or all as a zip |
| PDFs | each PDF's pages, unreadable pages, how it was cut, and its sections used and left out; clean and raw page text; uploading new PDFs |
| Review | per track, PDF and section: the text with each fact in its own colour, answers underlined and rejections dotted red; a card per fact and question with why the agents chose it, and buttons to approve it, mark it wrong or needing a fix, with a note. **Sample only** narrows it to the review sample and shows its error rate. Never shows search results |
| Templates | final templates and drafts with their generation numbers; edit, draft from PDFs, revise and finalise; switches and a section's templates |
| Results | a scoring as tiles and charts: where the answer was found per type or intent, hit@k from 1 to 10, hit@5 per type with its 95% interval, a chatbot's answer outcomes and declines; then each question with the passages returned, the quote and answer marked |
| Configure | groups of PDFs, and the question types and word lists |
| Agent calls | the latest calls, each with its prompt and output |
| Compare | two scorings' curves on the questions both scored, with which differences are larger than chance; and scoring a results file against a golden set |

The sidebar picks the workspace and the model, shows whether the 31B endpoint is up and what is running, and has a Stop button that works like Ctrl-C. The UI only reads `data/`: every change runs as the matching `bench` command, under the same lock as the command line.

## 8. Workspaces

A workspace keeps a separate set of PDFs, with its own results, away from the main ones:

```bash
mkdir -p workspaces/trial/pdfs                  # then copy its PDFs there
BENCH_WORKSPACE=trial uv run bench run
```

It uses `workspaces/<name>/pdfs` and `workspaces/<name>/data`; `question_types.toml`, `vocab.toml` and `templates/` are shared. `BENCH_WORKSPACE` must be set in the shell or before the command, not in `.env`. In the UI, create or pick a workspace in the sidebar.

Try new PDFs in a workspace first. Adding a PDF to the main set changes which words the library never mentions, so every group's general questions are planned again.

## 9. Choose the model

The self-hosted **Gemma 4 31B** is the primary model; the local **12B** on Ollama is the fallback for when the remote endpoint is down (it's off in the evening, after about 9 pm IST).

```bash
LLM_PROVIDER=gemma uv run bench questions       # one command on the 31B
```

Or set `LLM_PROVIDER=gemma` in `.env`. Each model brings its own defaults, which `.env` can override:

| Setting | gemma (31B) | ollama (12B) |
|---|---|---|
| `LLM_CONCURRENCY`: LLM calls at once | 8 | 1 |
| `ORCHESTRATOR_TEXT_CHARS`: PDF text the template orchestrator may read beside its map of the PDF | 300,000 | 0 (the map only) |

The model is recorded on every row but isn't part of its fingerprint, so switching models doesn't redo finished rows. To regenerate with another model, add `--force`.

## 10. Templates, groups and question types

Runs use the templates in `templates/final/`. New ones start in `templates/drafts/`, which runs never use, and are finalised after review. [templates/README.md](templates/README.md) explains every field and which agent it steers.

```bash
uv run bench templates list                                  # each final template, its intents (on or off), the drafts, and each section's templates
uv run bench templates draft breeding --doc Dairy-Farming    # an agent drafts templates/drafts/breeding.toml from those PDFs
uv run bench templates save breeding my-breeding.toml        # check a TOML file and save it as the draft (- reads it from input)
uv run bench templates finalise breeding                     # check the draft and move it to final/: runs use it
uv run bench templates revise animal_care                    # copy a final template to drafts/ to change it; final/ stays in use
uv run bench templates assign <section or pdf> animal_care   # override the orchestrator: names, 'none' or 'auto'
uv run bench templates off animal_care symptoms              # switch a template, or one intent, on or off
uv run bench templates coverage                              # data/coverage.md: which intents each section states and covers
uv run bench group dairy Dairy-Farming,Handbook              # PDFs whose facts multi-hop questions may pair ('none' removes it)
uv run bench check templates                                 # the final templates and data/topics.json are valid
```

Switches, overrides and groups are saved in `data/topics.json`. A PDF in no group is paired only with itself. The UI's **Templates** tab does the same: it shows each template's generation numbers, edits a draft with its errors shown as you type, and drafts, revises and finalises templates.

**Editing a final template redoes only the PDFs whose sections use it**, at the next `bench templates run`. The exception is its `description`, its intents' descriptions or its `signals`, which categorising reads for every PDF. **To add or change a question type,** edit `question_types.toml`; no code is needed. **Absent terms** for unanswerable questions come from the word lists in `vocab.toml`. Each change redoes only the rows it affects (see [§13](#13-re-runs-caching-and-fingerprints)).

## 11. Score a search system or chatbot

Any search system or chatbot can be scored against a golden set from the text it returns, without access to its index:

1. **Write a golden set:** `uv run bench golden --track general` (or `--track templates`) → `data/golden/golden-qa_….json`.
2. **Ask the system every question in it** and write a **results file**: one JSON line per question, its passages best first. A chatbot adds its `answer` and the 1-based ranks of the passages it `used`:
   ```json
   {"uid": "7bb5231446be", "passages": [{"text": "…", "source": {"pdf": "…", "pages": [37, 37]}, "score": 0.82}, "plain text works too"], "answer": "15%", "used": [1]}
   ```
   ```python
   import json

   golden = json.load(open("data/golden/golden-qa_general_5pdfs_2026-12-07_4dbc7225181c.json"))  # your file
   with open("results.jsonl", "w") as out:
       for q in golden["questions"]:
           passages = my_search(q["question"], k=20)   # your system: passage texts (or dicts), best first
           out.write(json.dumps({"uid": q["uid"], "passages": passages}) + "\n")
   ```
3. **Score it:**
   ```bash
   uv run bench score results.jsonl --golden data/golden/<file>.json --name my-search
   uv run bench score answers.jsonl --golden data/golden/<file>.json --name my-bot --decline "I don't know"
   ```
   The report prints and is kept, with every scored question, in `data/runs/<run>-<name>/`.

**How it is scored:**
- **A passage holds the answer** when it holds the question's evidence quote (or a run of 10 of its words) and a span of the answer, compared word for word: case, punctuation, thousands separators and table layout don't count.
- **hit@k and MRR** come from the rank of the first passage that holds the answer. Every answerable question is scored; one with no line counts as a miss, and a uid given twice is refused.
- **An answer is right** when it holds every span of the golden answer. Rewording ("every six months" for "once in 6 months") counts as wrong, so this is a lower bound.
- **Each answer gets one of four outcomes:** right, from a passage that holds the answer (one it `used`, or any returned if it doesn't say); right, but not from such a passage; wrong, though such a passage was returned; wrong, and none was returned.
- **Unanswerable questions** should be declined: the answer holds the `--decline` phrase (several: separate with `|`). For a search with no answers, the report compares its top scores instead.

Each question has a `split`: tune a system on `dev`, and report `held-out`.

**Our test bed and chatbot.** We try golden sets on a local Qdrant (`bge-m3` embeddings; dense, BM25 and hybrid search) and a minimal chatbot over it. They write results files for `bench score`, and live in a git-ignored `local/` folder that isn't published.

## 12. Compare scorings

Every `bench score` keeps its scoring in `data/runs/`.

```bash
uv run bench compare list                    # the kept runs
uv run bench compare <run> [<run>]           # two runs (the newest if the second is left out) → data/compare.md
```

Questions are matched by content id, and only those both runs scored are compared. The report gives each hit rate per type with McNemar's p, says how each run was scored, and lists the questions one run found and the other missed.

## 13. Re-runs, caching and fingerprints

- **Cache.** Every LLM answer is cached in `data/cache/`, keyed by model, settings, instructions, schema and prompt, so a re-run asks only what it hasn't asked before. `bench --no-cache <command>` asks again.
- **Pages and tables of contents.** `segment` extracts a PDF's pages only when the PDF is new or has changed, and keeps each table of contents that cut its PDF in `data/tocs.jsonl`, so a re-run on another model cuts every PDF the same way. A parse too thin to cut its PDF isn't kept, so the next run asks again.
- **Fingerprints.** Every saved row carries a fingerprint of what made it: prompts, output schemas, question types, settings and the text or facts it came from. A run skips rows whose fingerprint is current and redoes the rest, plus rows whose kept items no longer pass the audit. Editing a prompt or `question_types.toml` redoes exactly what it affects.
- **Safe stops.** Files are written atomically, so stopping a stage never corrupts one.

## 14. Tests

```bash
uv run pytest                                  # offline: no LLM or Ollama needed
uvx ruff check --select F,E9 bench tests       # lint: undefined names, unused imports, syntax errors
uv run bench check                             # the saved data is complete and in step
```

CI runs the lint and the tests on every push and pull request (`.github/workflows/ci.yml`).

## 15. Contributing

Every change goes on its own branch and reaches the integration branch `golden-qa-generator` through a pull request, so each feature or fix has one place that records what changed, why, and how it was checked. `main` holds the last stable version, for demos. It changes only when `golden-qa-generator` is merged into it at a stable point.

1. **Branch from an up-to-date `golden-qa-generator`.** Prefix the name with what the change is: `feature/`, `fix/`, `docs/` or `chore/`.
   ```bash
   git switch golden-qa-generator && git pull
   git switch -c feature/<short-name>
   ```
2. **Make the change and check it** with the three commands in [§14](#14-tests). Run the pipeline only in a workspace (`BENCH_WORKSPACE=<name>`, [§8](#8-workspaces)). `pdfs/` and `data/` are git-ignored and shared by every branch, so the root ones stay the demo's.
3. **Commit only the files you mean to.** Name them instead of using `git add -A`, and look at `git status` first: `.env` files and PDFs are git-ignored, but a key saved under another name would not be.
   ```bash
   git add <files>
   git commit -m "<what changed, and why>"
   git push -u origin feature/<short-name>
   ```
4. **Open a pull request into `golden-qa-generator`**, on GitHub or with `gh pr create --base golden-qa-generator`. Its template asks what changed, why, how it was checked and how it affects the benchmark. CI runs on it.
5. **Merge when CI is green** with *Squash and merge*, so `golden-qa-generator` gets one commit per pull request. Then delete the branch:
   ```bash
   git switch golden-qa-generator && git pull
   git branch -D feature/<short-name>
   ```

Every change keeps the project's rules:
- Only the regex audit decides what is kept; reviewer agents only flag.
- No question is kept or dropped because of how a search did on it. Prompt, type and template changes are judged on generation numbers (`bench quality`), never on retrieval scores.
- A change to prompts, question types, templates or `vocab.toml` redoes the rows that depend on it. Say which in the pull request, with `bench quality --compare` before and after.
- Keys stay in `.env`.

## 16. Troubleshooting

| Message or symptom | What to do |
|---|---|
| `another bench command is writing data/` | Another run (from the terminal or the UI) holds the lock. Wait for it, or stop it. |
| `N sections failed in a row (is the LLM endpoint up?)` | The LLM endpoint is probably down; the remote 31B is off after about 9 pm IST. Re-run later and it resumes, or switch to `LLM_PROVIDER=ollama` (not halfway through a large library: see [§5](#running-a-large-library)). |
| `N calls gave no readable answer and are retried on the next run` | The model's answer couldn't be read, even asked again as plain text. Each such row keeps what its other calls gave and is redone on the next run. If the same call keeps failing, the UI's Agent calls tab (or `data/trace.jsonl`) shows its prompt and error. |
| On Ollama, agents ignore part of a long prompt | Ollama cuts prompts longer than its context length. Raise it to at least 32K (see [§2](#2-install)). |
| `the UI needs Streamlit` | Start the UI with the extra: `uv run --extra ui bench ui`. |
| A change to a prompt or type seems to redo too much | That's the fingerprint: everything that depends on the change is redone. Use `--doc` to limit a run to some PDFs. |
| `N PDFs sit in subfolders (…)` | Subfolders aren't read. Move every PDF into `pdfs/` itself (or the workspace's `pdfs/`), each with its own name. |
| `segment ids repeat (…): rename one of …` | Two PDFs' names make the same id, such as `Book A.pdf` and `book_a.pdf`. Rename one. |
| A PDF's pages are `legacy_font` or `not_english` | They are in an old Indian font or an Indian script, which is left out for now. `bench check segment` lists the PDFs that are mostly unreadable. |
| A big PDF gives few questions | Each PDF gives questions from at most `MAX_PDF_CHARS` characters (300,000). Raise it in `.env` (or set `0` for no cap), then run `bench segment` again. A larger budget takes more of each PDF; a smaller PDF's copy of a section it now takes is then left out as a duplicate. |
| `<file>.pdf can't be read (…): repair or remove it` | The file is empty, truncated or password-protected. Replace it with a good copy, or take it out of `pdfs/`. The PDFs extracted before it are kept. |
