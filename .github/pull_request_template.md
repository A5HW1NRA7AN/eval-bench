<!-- Base branch: golden-qa-generator. main only takes merges from golden-qa-generator. -->

## What changed

## Why

## How it was checked

- [ ] `uv run pytest`
- [ ] `uvx ruff check --select F,E9 bench tests`
- [ ] `uv run bench check`
- [ ] Pipeline runs used a workspace (`BENCH_WORKSPACE`), not the root `data/`

## Effect on the benchmark

<!-- If prompts, question types, templates or vocab.toml changed: which rows are redone, and `bench quality --compare` before and after (generation numbers and the reviewed error rate), never retrieval scores. Otherwise write "none". -->
