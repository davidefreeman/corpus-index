# corpus-index

Index long multi-topic chat transcripts into navigable multi-topic blocks (Grok, Gemini, and similar exports).

## Usage

1. Prepare a directory of JSON files in the expected shape (see SKILL.md).
2. Edit `SESSIONS_DIR` in `index_multitopic.py` if needed.
3. Run: `python index_multitopic.py`

Outputs `multitopic-index.md` and `multitopic-members.jsonl`.

See `SKILL.md` for full skill instructions, parameters, and placement guidance.
