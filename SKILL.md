---
name: corpus-index
description: Index long multi-topic chat transcripts into navigable multi-topic blocks. Use when the user supplies chat exports or session files and needs thematic access that points at coherent multi-message spans.
---

# Corpus Index (Chat)

Produce a navigable index of chat transcripts in which topic clusters point at coherent multi-message blocks. Multiple topics per block are supported.

## When to use

- Source is chat history (Grok, Gemini, Claude, ChatGPT, or similar exports).
- Conversations mix many topics and lack reliable structure.
- The user wants topic hits that expand to useful spans.

Structured documents are out of scope; use other skills for those.

## What the skill does

1. Loads session or activity files.
2. Runs message-level BERTopic for fine topic resolution.
3. Detects topic blocks inside each session using embedding similarity.
4. Maps topics onto blocks (a block may contain multiple topics).
5. Emits a Markdown overview and a machine-readable member list.

## Ingest

The skill expects a directory of JSON files, one conversation or activity per file, with this minimal shape:

```json
{
  "conversation": {
    "id": "uuid-or-stable-id",
    "title": "optional title"
  },
  "responses": [
    {"response": {"message": "text of message"}}
  ]
}
```

- **Grok project export**: already in this shape under `danubian-sessions/`.
- **Gemini activity export**: typically a single JSON or JSONL of activities. The prompt should convert it into the shape above (one file per conversation or a compatible JSONL) before calling the skill. Preserve a stable id and message order.
- Other platforms: convert to the same shape in the prompt.

Place the prepared files in a directory and pass that directory to the script.

## Placement

After a successful run the skill produces:

- `multitopic-index.md` — topic overview with sample blocks
- `multitopic-members.jsonl` — full member list (topic, conversation id, title, start/end offsets, count)

**Default placement** (Danubian Alliance project):

- Upload both files to Working Memory folder ID `1THQBbqhypn2DncHdeNIhwj5G_G065nCC`.
- Use descriptive names if multiple corpora are indexed (e.g. `gemini-multitopic-index.md`).
- Update `PROJECT.md` or the relevant index only when the user asks.

For other projects, place the files where the prompt is told to put them.

## Parameters (starting values)

| Parameter | Default |
|-----------|---------|
| Embedding model | all-MiniLM-L6-v2 |
| Window size | 3 |
| Similarity threshold | 0.65 |
| Min block length | 2 |
| Min message length | 80 |
| BERTopic min_topic_size | 5 |
| Min messages of a topic inside a block | 2 |
| Max topics reported per block | 4 |

## Script

`index_multitopic.py` is the single-pass runner. Point `SESSIONS_DIR` at the prepared directory and run it.

## Validation

- Topic count is in a usable range (not single-digit, not thousands).
- Known threads appear as coherent blocks with offsets.
- Conversation ids and start/end offsets are present on every line.
- Mixed sessions show multiple topics per block.
