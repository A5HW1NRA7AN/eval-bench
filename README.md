# eval-bench

**A search-quality benchmark built from our own PDFs.** It measures how often a search system finds the passage that answers a question.

LLM agents read the PDFs, extract facts and write questions about them. A **regex audit, not an AI,** checks that every fact and every answer is the PDF's own text. Each kept question carries the exact passage it was written from, so a search can be scored without anyone judging its results. Today the system under test is a local Qdrant test bed built from the same PDFs; any other system can be scored from the text it returns.

> **New here?** The [quick start](#quick-start) gets a first run going, and [SETUP.md](SETUP.md) covers every setting and command.

## Contents

- [At a glance](#at-a-glance)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Why the questions can be trusted](#why-the-questions-can-be-trusted)
- [Question types](#question-types)
- [Topic templates](#topic-templates)
- [Scoring](#scoring)
- [Latest results](#latest-results)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Contributing](#contributing)

## At a glance

| | |
|---|---|
| **Input** | PDFs: books, booklets, handbooks, statistical reports, scheme documents |
| **Output** | Golden sets, one per track (facts and questions with their evidence and your verdicts, as JSON and CSV in `data/golden/`), a scored report (`report.md`) and a workbook of everything (`bench.xlsx`) |
| **Models** | Gemma 4 31B (self-hosted, the primary model) or Gemma 4 12B on Ollama (the local fallback); `bge-m3` embeddings |
| **Search under test** | A local Qdrant test bed, plus any other system through `bench score` |
| **Interface** | The `bench` command line and a Streamlit web UI (`bench ui`) |
| **Stack** | Python 3.11–3.13 with uv, pydantic-ai, PyMuPDF, Qdrant, Docker |

## Quick start

Needs uv, Docker and Ollama, with Ollama's context length set to at least 32K.

```bash
uv sync --locked                               # Python dependencies
ollama pull bge-m3 && ollama pull gemma4:12b   # embeddings, and the local LLM
docker compose up -d                           # the local Qdrant test bed
cp .env.example .env                           # add the 31B's URL and key here, if you have them
mkdir -p pdfs && cp /path/to/your/*.pdf pdfs/  # the PDFs to build the benchmark from
uv run bench run                               # every stage; then read data/report.md
```

**[SETUP.md](SETUP.md)** explains each step, every setting and option, and what to do when something fails.

## How it works

```
PDFs ──► segment ──┬──► facts ──► questions ──┬──► evaluate ──► report.md
                   ├──► templates run ────────┤                golden sets
                   └──► index (test bed) ─────┘
```

| # | Stage | What happens | Agents | Output in `data/` |
|---|---|---|---|---|
| 1 | `segment` | Reads each PDF's text in reading order (tables row by row), removes headers, page numbers and junk pages, and cuts it into sections along its printed table of contents | TOC reader | `segments.jsonl` |
| 2 | `facts` | Reads each section in parts of about 12,000 characters. One agent picks searchable topics, one points at the sentences that state each, one reviews. Code cuts the quote from those sentences | planner, extractor, reviewer | `facts.jsonl` |
| 3 | `questions` | Code lists which facts suit each question type. An orchestrator plans which question each fact (or pair of facts) gets, writers write them, and a draft the audit rejects goes back to its writer once | orchestrator, a writer per type, reviewer | `questions.jsonl` |
| 3b | `templates run` | The same, aimed at what people ask about a kind of document: symptoms, vaccination, scheme benefits, growth figures | orchestrator, readers, extractors, writers | `templates.jsonl` |
| 4 | `index` | Cuts every section into chunks of up to 1,200 characters, embeds them with `bge-m3` and stores them in Qdrant | none | `chunks.jsonl` |
| 5 | `evaluate` | Searches with every question. A hit is a returned chunk that overlaps the question's evidence quote | none | `report.md`, `results.jsonl` |

**Two tracks, never mixed.** The *general* track (facts, then questions) covers every section evenly; the *templates* track (templates run) asks what people ask about a kind of document. `bench run --track general`, `--track templates` or `both` (the default) runs a track's stages in order, checking each stage's output before the next one starts, then writes the workbook and one golden set per track. `bench golden` writes a golden set on its own, for the general track or for the templates you pick. Every agent call is shown live, saved to `data/trace.jsonl` and cached, so a re-run only asks the model what it hasn't asked before.

<details>
<summary><b>More on each stage</b></summary>

**1. segment.** Page text comes from PyMuPDF's layout engine. Running headers, page numbers, stray glyphs and junk OCR pages are removed, and every page gets a status (text, image only, garbled, broken font, blank). An agent reads the printed table of contents; code checks each entry against the TOC text and finds it in the body to work out the page offset. Each top-level entry becomes a section (one longer than 30,000 characters is cut at its sub-entries), and every page belongs to exactly one section. A PDF without a usable TOC becomes one section. Front matter, boilerplate (preface, abbreviations), back matter (annexures, references, glossary, index), covers and sections under 500 characters are indexed but get no questions.

**2. facts.** A section gets one fact per 3,000 characters (3 to 15), shared evenly across its parts so the facts cover all of it.
- The **planner** sees numbered paragraphs and picks topics, each a *figure* (one value) or an *explanation* (a procedure, list, comparison or rule).
- The **extractor** sees each topic's sentences, numbered. It writes a self-contained claim and points at the sentences that state it.
- The **reviewer** keeps, fixes or flags each fact.

**3. questions.** Planned per PDF, or per group of PDFs for multi-hop questions (`bench group`).
- **Candidates (code):** which facts suit each type; pairs of facts that share a rare word (used by at most 5 facts of the group); and *absent terms*, words from `vocab.toml` the library never uses.
- **Plan (orchestrator):** it fills each section's quota, with at most two questions per fact. It pairs two facts only when they serve one need, and uses an absent term only where the answer depends on the word it replaces. Code checks every item, and an unreadable plan is planned by code instead.
- **Write:** a writer per type writes one question per item. A draft the audit rejects goes back to its writer once, with the reason. A reviewer keeps, rewords or flags each question.

**3b. templates run.** Per PDF: the orchestrator decides which templates each section answers; a reader per part lists every (intent, subject, passage) it states; the orchestrator keeps those worth a fact and names each subject once across the document; extractors point at sentences, and writers write the questions.

**4–5. index and evaluate.** Sections are cut into chunks with no overlap or gaps. Gold chunks are those that overlap the evidence quote, so scoring needs no judging. `evaluate` first checks that every question's evidence still matches the indexed text.

</details>

## Why the questions can be trusted

The agents write; code decides what is kept.

- **Quotes are cut, never typed.** An agent points at a range of sentences and code copies the quote from the PDF text, so a quote can't be misquoted or invented.
- **Answers come from the quotes.** A question's answer must appear in its facts' quotes word for word, allowing only for differences in whitespace, quote marks and dashes.
- **Each type has its own rules.** For example, a keyword query is 2–8 words, a precise answer holds a number, and a paraphrase borrows at most half of its quote's content words.
- **AI review is advice only.** A reviewer agent can reword or flag a question; its flags are recorded and reported, but only the audit decides.
- **People review too.** `bench review` records your verdict on a fact or question: approved, wrong or needs fix, with a note. Golden sets carry the verdicts and can keep approved items only. A verdict never changes what is generated.
- **Never tuned to the search.** No question is kept or dropped because of how a search did on it. Prompts change only on generation numbers: audit pass rates, coverage and repairs.
- **Traceable and repeatable.** Rejected items are kept with their reason. Every kept fact and question has a content id that stays the same across runs, and each saved row carries a fingerprint of what made it, so a change redoes exactly the rows it affects.

<details>
<summary><b>The full audit rules</b></summary>

**Facts**
- The quote is cut by code from the sentence range the agent names. The range must exist and be at most 1,200 characters.
- A table row is a sentence of its own and is kept with its table's header rows; bare numbers without headers are rejected.
- The claim can't start with a pronoun or hold a value its quote lacks, and any date, year or acronym it names must appear in the section.
- A fact that overlaps a kept one by more than half is dropped.

**Questions**
- Each refers to verified facts. Its answer is one span, or several joined by `; `, and each span appears in their quotes.
- No question copies its quote, and one whose quote states a reporting year (e.g. 2024-25) must name a year.
- Every question is plain English (no Indian script or romanized Hindi) and carries no internal id.
- Each type adds its own rules (see [Question types](#question-types)).

**Template facts and questions** add three rules: a cue word of the intent near the quote, the intent's answer shape for figures (money, percent, age, rate…), and the subject named near the quote. Template questions must name their subject and differ from every general question.

</details>

## Question types

The types live in `question_types.toml` (count, source, prompt and audit rules), so adding one needs no code. Questions are in English.

| Type | What it asks | Audit rule (beyond the shared ones) |
|---|---|---|
| `direct` | a fact, asked plainly | |
| `paraphrased` | a fact, in other words | at most half its content words come from the quote |
| `keyword` | a fact, as a search-box query | 2–8 words |
| `precise` | a figure with its qualifiers | the answer holds a number, in digits or words |
| `comparison` | several parts of one passage | several answer parts from one paragraph-sized fact |
| `multi_fact` | two facts of one section that serve one need | an answer span from each fact |
| `multi_hop` | two facts from different sections, or from PDFs grouped together | facts from two sections, a span from each |
| `unanswerable` | a fact, about something the library never mentions (e.g. *yak* where the PDF says *cattle*) | no word of the absent term appears in the library |

A question from a golden set. Its answer is copied from the quote, the quote is the PDF's own text, `start` and `end` place it in the section, and `fact_uids` point at the set's facts:

```json
{
  "uid": "7bb5231446be",
  "question_id": "5-animal-nutrition-nddb-booklet-03-2:q02",
  "type": "paraphrased",
  "split": "dev",
  "question": "What is the maximum amount of cottonseed meal I can put in a cow's overall diet without it being risky?",
  "answer": "15%",
  "answerable": true,
  "fact_uids": ["c2ffab562fc2"],
  "evidence": [{
    "pdf": "5. Animal-Nutrition-NDDB booklet.pdf",
    "segment_id": "5-animal-nutrition-nddb-booklet-03-2",
    "pages": [37, 37],
    "quote": "Cottonseed\nmeal can be safely included up to 15% in total ration of cattle.",
    "start": 14628,
    "end": 14703
  }],
  "ai_review": "keep",
  "verdict": "unreviewed"
}
```

## Topic templates

General questions cover every section evenly. **Templates** aim at what people actually ask about a kind of document. Each one in `templates/` lists *intents*, each with plain cue words, an answer shape for figures and example questions.

| Template | Intents |
|---|---|
| `animal_care` | symptoms, cause and spread, prevention, vaccination schedule, treatment and first aid |
| `govt_scheme` | objective, eligibility, benefit, funding pattern, implementing agency |
| `statistical_report` | value lookup, growth or change, share, per-unit productivity, ranking |
| `feeding` (a draft, off) | ration by stage, mineral supplements, fodder conservation, green and dry fodder, water |

The orchestrator decides which templates each section answers, and you can override it or switch templates and intents off. Template questions are scored apart, per intent, so the general headline stays comparable. To add a kind of document, add a TOML file with the same fields.

## Scoring

| Measure | Meaning |
|---|---|
| **hit@k** (k = 1, 3, 5, 10) | the share of questions whose answer passage is among the top k results |
| **MRR** | the mean of 1 / rank of the first answer passage (0 when it isn't in the top 100) |
| **95% interval** | a Wilson interval; groups of fewer than 30 questions are marked |

The report breaks these down by question type and by PDF, and adds:
- **Strict and lenient.** Strict, the headline, counts only the passage a question was written from. Lenient also counts a chunk elsewhere that holds the same quote, or an answer span of 5 or more words, verbatim.
- **Dev and held-out.** One section in 5 is held out with every question that touches it. Tune a search system on dev and report held-out.
- **Baselines.** The same questions over the same chunks with BM25 keyword search, and with a hybrid of BM25 and embeddings (reciprocal rank fusion).
- **Unanswerable questions.** How sure the search looks when there is no answer, against answerable questions.
- **Misses.** Every question with no answer passage in the top 10, and what came back instead.

Two more commands:
- **`bench compare`** compares two runs on the questions both scored, per type with McNemar's test, and lists what one found and the other missed.
- **`bench score`** scores another search system from the passage text it returned for each question of a golden set. See [SETUP.md](SETUP.md#11-score-another-search-system).

## Latest results

Run of 23 November 2026: five PDFs on dairy farming, animal nutrition, dairy husbandry practice, aflatoxin and livestock statistics; questions written by Gemma 4 31B. A new run writes its own `data/report.md`.

| Questions | Search | n | hit@1 | hit@10 | MRR |
|---|---|---|---|---|---|
| General | embeddings (`bge-m3`, the test bed) | 284 | 0.76 | 0.95 | 0.83 |
| General | BM25 keyword search | 284 | 0.80 | 0.95 | 0.87 |
| General | hybrid (BM25 + embeddings) | 284 | 0.77 | 0.99 | 0.86 |
| Template | embeddings | 338 | 0.60 | 0.91 | 0.71 |

That run scored 639 questions: 301 general (284 answerable, 17 unanswerable) and 338 template questions; 529 were dev and 110 held-out. Keyword search beating embeddings is a warning, explained below.

## Limitations

- **Questions are close to their passages.** BM25 beating embeddings shows the questions still borrow the PDFs' wording, so these scores flatter any search. Real users' questions will be harder.
- **One gold passage per question.** Lenient scoring catches a fact restated word for word, not the same fact in other words, so a search can be marked wrong for a valid answer found elsewhere.
- **The audit checks wording, not sense.** Some multi-hop pairs join two unrelated needs, and some unanswerable questions swap in an implausible term.
- **English only**, for now.

## Repository layout

```
bench/                  the pipeline, one flat package
  cli.py                the bench command
  config.py             settings from .env, file locations, per-model defaults
  llm.py                the LLM behind every agent (Ollama or Gemma 4), caching and tracing
  pdf.py                clean page text from PyMuPDF's layout engine
  segments.py           stage 1: sections along the table of contents
  facts.py              stage 2: the fact agents
  questions.py          question candidates: eligible facts, pairs, absent terms
  orchestrator.py       stage 3 and templates run: plan, write, repair, review
  templates.py          topic templates and their audit
  verify.py             the regex audit
  testbed.py            stage 4: chunks, embeddings, Qdrant and BM25
  evaluate.py           stage 5: scoring, bench compare, bench score
  checks.py             bench check
  export.py             bench export, bench golden, bench review
  ui.py                 bench ui (Streamlit)
tests/                  offline tests: no LLM or Qdrant needed
templates/              topic templates, one TOML file per kind of document
question_types.toml     question types: count, source, prompt and audit rules
vocab.toml              word lists that absent terms come from
docker-compose.yml      the local Qdrant test bed
postman/                a Postman collection for the local Qdrant and Ollama
.env.example            the settings to copy into .env
.github/                CI (lint and the offline tests) and the pull-request template
```

## Contributing

Every feature or fix goes on its own branch and reaches `main` through a pull request. Each change is checked by CI (lint and the offline tests) and records what changed and why. The steps are in [SETUP.md](SETUP.md#15-contributing).
