# Knowledge base

Everything in this directory is ingested into Gaia's vector store by
`gaia-ingest ingest`. Two file types are picked up recursively: `*.md` and
`*.txt`. This `README.md` and any dot-file or dot-directory are skipped.

## Expected format

Markdown with an optional YAML front-matter block. The front-matter keys below
are carried into every chunk's metadata and can be used as search filters:

```markdown
---
title: Ocean and Fire — Opening Circle
date: 2025-07-19
event: Gaia Sophia Gathering
speakers: [Mira, Jonas]
tags: [water, ocean, fire, elements]
---

# Ocean and Fire

## Arriving

Mira: The tide came in while we were still setting up.
Jonas: And the fire was already burning.
```

| Key        | Type          | Purpose                                     |
|------------|---------------|---------------------------------------------|
| `title`    | string        | Spoken source name; falls back to the first heading, then the file stem |
| `date`     | `YYYY-MM-DD`  | When the session happened                   |
| `event`    | string        | Which gathering the document belongs to     |
| `speakers` | list of names | Who talks in the transcript                 |
| `tags`     | list of words | Themes — align them with scene names where you can (`fire`, `ocean`, `forest`, `cosmos`, `heart`) |

## How documents are chunked

* The body is split on markdown headings first; the heading path is stored as
  `section` metadata.
* Each section is then windowed to roughly 400 words with a 60-word overlap.
* Speaker-labelled lines (`Name: text`) are never split mid-line, so transcript
  turns stay readable when Gaia reads them out.

Keep sections short and give them meaningful headings — they become the units
Gaia retrieves and speaks.

## Workflow

```bash
uv run gaia-ingest ingest     # index new and changed files
uv run gaia-ingest ingest --reset  # rebuild the index from scratch
uv run gaia-ingest status     # what is currently indexed
```

Post-call transcripts written by the ElevenLabs webhook land in
`knowledge/conversations/` and follow the same format.
