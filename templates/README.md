# Templates

A template tells the agents what to find in one kind of document, and what people ask about it: an animal-care handbook, a government scheme, a statistical report. It lists **intents**, such as symptoms, vaccination schedule or eligibility. For each section of a PDF that a template applies to, the agents find what the section says for each intent, extract those facts, and write questions about them. Those become the **templates track** of the golden sets.

## Folders

| Folder | What's in it |
|---|---|
| `final/` | Reviewed templates. **Runs use only these.** |
| `drafts/` | Templates being written or reviewed, by the agent or by you. Runs never use them. |

A template's name is its file name, such as `animal_care` for `final/animal_care.toml`. Saved rows and switches refer to that name, so keep it once a template is in use.

## The cycle

```bash
uv run bench templates draft breeding --doc Dairy-Farming   # an agent drafts drafts/breeding.toml from the PDFs
# review and edit it: the UI's Templates tab, or any editor
uv run bench templates save breeding my-breeding.toml      # check a file and save it as the draft (the UI does this for you)
uv run bench templates finalise breeding                    # check it and move it to final/: runs use it from now on
uv run bench templates run                                  # make its facts and questions
uv run bench templates revise breeding                      # later: copy it back to drafts/ to change it; final/ stays in use
```

`bench templates list` shows every final template with its intents, switched on or off, and the drafts. `bench check templates` checks the final templates and `data/topics.json`.

**Editing a final template redoes only the PDFs whose sections use it.** The exception is its `description`, its intents' descriptions or its `signals`: categorising reads those for every PDF, so a change to them redoes every PDF.

## Fields

```toml
description = "An animal-care handbook chapter or advisory: a disease, condition or practice, and what a farmer should do."
subject = "the disease, condition or practice, e.g. Foot and Mouth Disease (FMD)"
signals = ["symptom", "disease", "vaccin", "infect", "treat"]
guidance = "Skip the history of a disease; prefer what a farmer can see and do."

[intents.vaccination_schedule]
kind = "figure"
description = "The vaccine, the age at the first dose, the booster and how often to repeat it."
cues = ["vaccin", "booster", "immuni"]
shape = ["age", "interval"]
examples = ["At what age should calves be vaccinated against {subject}?"]
guidance = "Give the age and the interval as the document states them."
```

| Field | What it does | Who reads it |
|---|---|---|
| `description` | The kind of document, in one sentence general enough for any document of its kind | The orchestrator (categorising sections, planning), the readers, the writers |
| `subject` | What a question is about, with an example | The readers, who name the subject of each finding |
| `signals`, `min_density` | Words frequent in this kind of document, and how dense they must be (per 1,000 words) | The orchestrator's map of the PDF, and the fallback rule when it leaves a section out |
| `guidance` | What to look for and what to skip in this kind of document | The readers, the plan, the extractor and the writers. Added to their prompts only when set |
| `styles` | Which question types to write, and how many per fact (default: `direct` and `paraphrased`, one each) | Which writers run |
| `enabled` | Whether it is on by default; `bench templates on/off` overrides it per data folder | |
| intent `description` | What the question asks | The orchestrator, the readers, the extractor |
| intent `kind` | `figure` (one value: a dose, an age, a price, a share) or `explanation` (a procedure, list, comparison or rule) | The extractor |
| intent `shape` | For a figure: the answer's shape (`money`, `percent`, `ratio`, `age`, `interval`, `quantity`, `rate`, `organisation`) | The audit (code): the quote must hold one |
| intent `cues` | Plain words written where the intent is stated, matched at the start of a word (`vaccin` matches vaccine and vaccination) | The audit (code): a fact needs a cue in or just before its quote |
| intent `examples` | Questions a farmer would ask, with `{subject}` | The writers |
| intent `guidance` | What to look for or skip for this intent | The readers, the plan, the extractor |

## Writing a good template

- **Cover the kind of document, not one PDF.** A narrow template misses most of what documents say: on 2026-12-07 only 30% of the general facts were covered by an intent. Add an intent for each kind of thing people ask; split one when its answers differ in kind.
- **Cues are the audit's gate.** Choose words that appear right where the intent is stated, including headings ("Symptoms:"). Too few and good facts are rejected; too common and the intent attracts unrelated facts.
- **Use `guidance` to steer, not to restate.** Say what to prefer and what to skip ("skip history and acknowledgements"; "give doses with their units"). Leave it empty when the descriptions already say enough.
- **Judge a change by what it generates:** facts kept, audit rejections, sections and intents covered. Those are in the Templates tab and the golden set's header. Never judge it by how a search does on the questions.
