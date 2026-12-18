# eval-bench

**Golden question-and-answer sets for testing search, built from our own PDFs.** They measure how often a search system or chatbot finds the passage that answers a question, and whether its answer is right.

LLM agents read the PDFs, extract facts and write questions about them. A **regex audit, not an AI,** checks that every fact and every answer is the PDF's own text. Each kept question carries the exact passage it was written from, so any search system or chatbot can be scored from the text it returns, without anyone judging its results.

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
| **Input** | PDFs in English with a text layer: books, booklets, handbooks, statistical reports, scheme documents |
| **Output** | Golden sets, one per track (questions and facts with their evidence and your verdicts, as JSON in `data/golden/`, with CSV and stats downloads), a workbook of everything (`bench.xlsx`), and a scored report for each system you test |
| **Models** | Gemma 4 31B (self-hosted, the primary model) or Gemma 4 12B on Ollama (the local fallback) |
| **Systems under test** | Any search system or chatbot, from a results file of the passages (and answers) it returned: `bench score` |
| **Interface** | The `bench` command line and a Streamlit web UI (`bench ui`) |
| **Stack** | Python 3.11–3.13 with uv, pydantic-ai, PyMuPDF |

## Quick start

Needs uv, and Ollama with its context length set to at least 32K (or the 31B's URL and key).

```bash
uv sync --locked                               # Python dependencies
ollama pull gemma4:12b                         # the local LLM
cp .env.example .env                           # add the 31B's URL and key here, if you have them
mkdir -p pdfs && cp /path/to/your/*.pdf pdfs/  # the PDFs to build the benchmark from
uv run bench run                               # every stage, then a golden set per track in data/golden/
uv run bench score results.jsonl --golden data/golden/<file>.json   # score a system's results against one
```

**[SETUP.md](SETUP.md)** explains each step, every setting and option, and what to do when something fails.

## How it works

```
PDFs ──► segment ──┬──► facts ──► questions ──► golden set (general track) ───┐
                   └──► templates run ────────► golden set (templates track) ─┴──► bench score ◄── a system's results
```

| # | Stage | What happens | Agents | Output in `data/` |
|---|---|---|---|---|
| 1 | `segment` | Reads each PDF's text in reading order (tables row by row), removes headers, page numbers and unreadable pages, and cuts it into sections along its structure: its printed table of contents, else its bookmarks or headings, else runs of pages | TOC reader | `segments.jsonl` |
| 2 | `facts` | Reads each section in parts of about 12,000 characters. One agent picks searchable topics, one points at the sentences that state each, one reviews. Code cuts the quote from those sentences | planner, extractor, reviewer | `facts.jsonl` |
| 3 | `questions` | Code lists which facts suit each question type. An orchestrator plans which question each fact (or pair of facts) gets, writers write them, and a draft the audit rejects goes back to its writer once | orchestrator, a writer per type, reviewer | `questions.jsonl` |
| 3b | `templates run` | The same, aimed at what people ask about a kind of document: symptoms, vaccination, scheme benefits, growth figures | orchestrator, readers, extractors, writers | `templates.jsonl` |
| 4 | `golden` | Writes one track's questions and facts, with their evidence and your verdicts, as a golden set (or a stratified sample of it) | none | `golden/*.json`, CSV and stats |
| 5 | `score` | Scores a system's results file against a golden set: did a returned passage hold the answer, and at what rank; was its answer right | none | `runs/<run>/` |

**Two tracks, never mixed.** The *general* track (facts, then questions) covers every section evenly; the *templates* track (templates run) asks what people ask about a kind of document. `bench run --track general`, `--track templates` or `both` (the default) runs a track's stages in order, checking each stage's output before the next one starts, then writes one golden set per track and the workbook. `bench golden` writes a golden set on its own, for the general track or for the templates you pick. Every agent call is shown live, saved to `data/trace.jsonl` and cached, so a re-run only asks the model what it hasn't asked before.

<details>
<summary><b>More on each stage</b></summary>

**1. segment.** Page text comes from PyMuPDF's layout engine. Running headers, page numbers and stray glyphs are removed, and every page gets a status: text, image only, blank, garbled (a bad OCR layer), broken font, old font (Indian-language text typed in an old font, which reads as Latin junk) or not English. Pages with unreadable text are left out; the captions on image-only pages are kept. Each PDF is cut along the first structure it has:
- its **printed table of contents**: an agent reads it; code checks each entry against the TOC text and finds it in the body to work out the page offset;
- without one, if the PDF holds more than 30,000 characters (a smaller one stays one section): its **bookmarks** (the PDF's outline), if it has three or more top-level entries;
- the **headings** the layout engine marked (not captions or reference lines), with short pieces joined to at least 6,000 characters;
- else **runs of pages** of about 30,000 characters.

Each top-level entry becomes a section (one longer than 30,000 characters is cut at its sub-entries, and one still longer than 60,000 into runs of pages), and every page belongs to exactly one section. Front matter (in a large PDF without a TOC, everything before the page printed 1, when a contents page or a heading such as Foreword shows it is front matter), boilerplate (preface, abbreviations), back matter (annexures, references, glossary, index), covers and sections under 500 characters get no questions. So that no PDF crowds out the others, a section whose text is 80% or more in a larger PDF (an older edition, say) is left out as a duplicate, and each PDF gives questions from at most 300,000 characters of its sections, taken in a fixed order (`MAX_PDF_CHARS`). `data/ingest.jsonl` records, per PDF, its page statuses, how it was cut, and how many sections were used and left out; `data/segments.jsonl` gives each section's reason.

**2. facts.** A section gets one fact per 3,000 characters (3 to 15), shared evenly across its parts so the facts cover all of it.
- The **planner** sees numbered paragraphs and picks topics, each a *figure* (one value) or an *explanation* (a procedure, list, comparison or rule).
- The **extractor** sees each topic's sentences, numbered. It writes a self-contained claim and points at the sentences that state it.
- The **reviewer** keeps, fixes or flags each fact.

**3. questions.** Planned per PDF, or per group of PDFs for multi-hop questions (`bench group`).
- **Candidates (code):** which facts suit each type; pairs of facts that share a rare word (used by at most 5 facts of the group); and *absent terms*, words from `vocab.toml` the library never uses.
- **Plan (orchestrator):** it fills each section's quota, with at most two questions per fact. It pairs two facts only when they serve one need, and uses an absent term only where the answer depends on the word it replaces. Code checks every item, and an unreadable plan is planned by code instead.
- **Write:** a writer per type writes one question per item. A draft the audit rejects goes back to its writer once, with the reason. A reviewer keeps, rewords or flags each question.

**3b. templates run.** Per PDF: the orchestrator decides which templates each section answers; a reader per part lists every (intent, subject, passage) it states; the orchestrator keeps those worth a fact and names each subject once across the document; extractors point at sentences, and writers write the questions.

**4–5. golden and score.** A golden set holds one track, with every fact's verbatim quote and position, and comes with downloads: the questions alone, the questions with their sources, the facts and the stats. A stratified sample can be drawn for scoring, and a fixed review sample of 150 questions per track measures its error rate from your verdicts. A system is scored from the text it returned, so its own chunking doesn't matter: a returned passage holds the answer when it holds the evidence quote (or a run of 10 of its words) and a span of the answer. We try golden sets on our own test bed and chatbot (a local Qdrant with `bge-m3`), which are kept out of this repository.

</details>

## Why the questions can be trusted

The agents write; code decides what is kept.

- **Quotes are cut, never typed.** An agent points at a range of sentences and code copies the quote from the PDF text, so a quote can't be misquoted or invented.
- **Answers come from the quotes.** A question's answer must appear in its facts' quotes word for word, allowing only for differences in whitespace, quote marks and dashes.
- **Each type has its own rules.** For example, a keyword query is 2–8 words, a precise answer holds a number, and a paraphrase borrows at most half of its quote's content words.
- **AI review is advice only.** A reviewer agent can reword or flag a question; its flags are recorded and reported, but only the audit decides.
- **People review too.** The UI's Review tab shows each section's text with every fact the agents took highlighted, and why they took it; it records your verdict on each fact and question (approved, wrong or needs fix, with a note), as `bench review` does. Golden sets carry the verdicts and can keep approved items only. A verdict never changes what is generated.
- **Never tuned to the search.** No question is kept or dropped because of how a search did on it. Prompts change only on generation numbers, which `bench quality` measures by code from the saved rows: audit pass rates, repairs, duplicates, coverage, and the error rate people find.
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

General questions cover every section evenly. **Templates** aim at what people actually ask about a kind of document. Each one lists *intents*, each with plain cue words, an answer shape for figures, example questions and optional `guidance` that steers the agents.

| Template | Intents |
|---|---|
| `animal_care` | symptoms, cause and spread, prevention, vaccination schedule, treatment and first aid |
| `govt_scheme` | objective, eligibility, benefit, funding pattern, implementing agency |
| `statistical_report` | value lookup, growth or change, share, per-unit productivity, ranking |
| `feeding` (a draft, under review) | ration by stage, mineral supplements, fodder conservation, green and dry fodder, water |

**Drafted, reviewed, finalised.** Runs use only the templates in `templates/final/`. A new template starts in `templates/drafts/`, written by you or drafted by an agent from PDFs (`bench templates draft`). It is reviewed and edited there (in the UI's Templates tab or any editor), then checked and moved to `final/` (`bench templates finalise`). Editing a final template redoes only the PDFs that use it. The orchestrator decides which templates each section answers; you can override it, or switch templates and intents off. [templates/README.md](templates/README.md) explains every field and which agent it steers.

## Scoring

`bench score` reads a **results file**: for each golden question, the passages a system returned (best first) and, for a chatbot, its answer and which passages it used ([format](SETUP.md#11-score-a-search-system-or-chatbot)). A passage **holds the answer** when it holds the evidence quote (or a run of 10 of its words) and a span of the answer, word for word.

| Measure | Meaning |
|---|---|
| **hit@k** (k = 1, 3, 5, 10) | the share of questions where a passage holding the answer is among the first k returned |
| **MRR** | the mean of 1 / the rank of the first such passage (0 when none is returned) |
| **95% interval** | a Wilson interval: the range the true rate likely lies in; groups of fewer than 30 questions are marked |
| **Answer right** (chatbots) | the answer holds every part of the golden answer, word for word (regex). Rewording counts as wrong, so this is a lower bound |
| **Outcome** (chatbots) | right from a passage that holds the answer; right but not from one; wrong though such a passage was returned; wrong and none was returned |
| **Declined** (chatbots) | an unanswerable question answered with the system's "I don't know" phrase |

The report opens with the result in one sentence and a worked example from the run ("the passage came back 2nd, so it counts for hit@3 but not hit@1"), breaks the numbers down by question type, PDF, split and template intent, ends with a glossary, and lists every question with no passage holding the answer in the top 10, with what came back instead. The UI's Results tab shows the same as charts. **Dev and held-out:** one section in 5 is held out with every question that touches it; tune a system on dev and report held-out. **`bench compare`** compares two scorings on the questions both scored, per type with McNemar's test, and lists what one found and the other missed.

## Latest results

7 December 2026, on our own test bed (a local Qdrant with `bge-m3` embeddings, kept out of this repository). The five PDFs cover dairy farming, animal nutrition, dairy husbandry practice, aflatoxin and livestock statistics; the questions were written by Gemma 4 31B. `bench score` writes a report like this for every system you score.

| Golden set | Search | n | hit@1 | hit@10 | MRR |
|---|---|---|---|---|---|
| General | embeddings | 284 | 0.75 | 0.95 | 0.82 |
| General | BM25 keyword search | 284 | 0.80 | 0.95 | 0.86 |
| General | hybrid (both, by rank fusion) | 284 | 0.76 | 0.99 | 0.85 |
| Templates (all three) | embeddings | 339 | 0.61 | 0.92 | 0.71 |
| Templates (all three) | BM25 keyword search | 339 | 0.58 | 0.87 | 0.68 |
| Templates (all three) | hybrid | 339 | 0.61 | 0.94 | 0.73 |

**A minimal chatbot** over the hybrid search (8 passages, Gemma 4 31B) answered the general set:
- **66% of its answers** hold every part of the golden answer word for word: 97% of the precise questions, but only about a quarter of the two-fact ones.
- **This is a floor.** In a hand check of the answers marked wrong, most were right in other words.
- **It declined 16 of the 17** unanswerable questions.

**Keyword search beats embeddings on the general set**, a sign that those questions borrow the PDFs' wording. On the template set, embeddings win.

**The scoring rule changed on 7 December**, from chunk position to text containment, so that any system can be scored. On the same searches, both rules agree on hit@10 for every general question.

## Limitations

- **Questions are close to their passages.** BM25 beating embeddings shows the questions still borrow the PDFs' wording, so these scores flatter any search. Real users' questions will be harder.
- **Matching is word for word.** A passage that states the same fact in other words, and an answer that rewords the golden one, count as misses: the scores are lower bounds.
- **The audit checks wording, not sense.** Some multi-hop pairs join two unrelated needs, and some unanswerable questions swap in an implausible term.
- **English PDFs with a text layer only**, for now. Pages in an Indian script or an old Indian font, and scans (there is no OCR), are detected and left out.
- **Large PDFs are covered in part.** Each PDF gives questions from at most 300,000 characters of its sections, so a 3,000-page book contributes a sample of its chapters.

## Repository layout

```
bench/                  the pipeline, one flat package
  cli.py                the bench command
  config.py             settings from .env, file locations, per-model defaults
  llm.py                the LLM behind every agent (Ollama or Gemma 4), caching and tracing
  pdf.py                clean page text, page statuses and headings from PyMuPDF's layout engine
  segments.py           stage 1: sections along each PDF's structure; duplicates and the per-PDF budget
  facts.py              stage 2: the fact agents
  questions.py          question candidates: eligible facts, pairs, absent terms
  orchestrator.py       stage 3 and templates run: plan, write, repair, review
  templates.py          topic templates and their audit
  verify.py             the regex audit
  evaluate.py           bench score and bench compare: any system's results against a golden set
  checks.py             bench check
  quality.py            bench quality: how well the agents did, measured by code from the rows
  export.py             bench export, bench golden (golden sets), bench review (verdicts)
  ui.py                 bench ui (Streamlit)
tests/                  offline tests: no LLM needed
templates/              topic templates: final/ (runs use these), drafts/ (under review), and a README on every field
question_types.toml     question types: count, source, prompt and audit rules
vocab.toml              word lists that absent terms come from
.env.example            the settings to copy into .env
.github/                CI (lint and the offline tests) and the pull-request template
```

## Contributing

Every feature or fix goes on its own branch and reaches the integration branch `golden-qa-generator` through a pull request; `main` holds the last stable version. Each change is checked by CI (lint and the offline tests) and records what changed and why. The steps are in [SETUP.md](SETUP.md#15-contributing).
