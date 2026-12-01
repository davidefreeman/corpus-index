#!/usr/bin/env python3
"""
Single-pass: message-level BERTopic + block detection + multi-topic blocks.
No intermediate files required.
"""

import json
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic

SESSIONS_DIR = Path("/workspace/artifacts/danubian-sessions")
OUT = Path("/workspace/artifacts")
INDEX = OUT / "multitopic-index.md"
MEMBERS = OUT / "multitopic-members.jsonl"

WINDOW = 3
THRESHOLD = 0.65
MIN_BLOCK = 2
MIN_MSG = 80
MAX_CHARS = 600
MIN_TOPIC = 5
MIN_TOPIC_IN_BLOCK = 2
MAX_TOPICS_PER_BLOCK = 4

def load_messages():
    docs, meta = [], []
    sessions = []
    for path in sorted(SESSIONS_DIR.glob("*.json")):
        if path.name.endswith(".jsonl"):
            continue
        with open(path) as f:
            data = json.load(f)
        title = data["conversation"].get("title") or "(untitled)"
        cid = data["conversation"]["id"]
        sess_msgs = []
        for i, r in enumerate(data["responses"]):
            msg = (r["response"].get("message") or "").strip()
            if len(msg) >= MIN_MSG:
                text = msg[:MAX_CHARS]
                docs.append(text)
                meta.append({"cid": cid, "title": title, "offset": i})
                sess_msgs.append({"offset": i, "text": text, "idx": len(docs)-1})
        if sess_msgs:
            sessions.append({"cid": cid, "title": title, "msgs": sess_msgs})
    return docs, meta, sessions

def detect_blocks(sessions, model):
    blocks = []
    for sess in sessions:
        msgs = sess["msgs"]
        if len(msgs) < MIN_BLOCK:
            continue
        embs = model.encode([m["text"] for m in msgs], show_progress_bar=False, normalize_embeddings=True)
        shifts = [0]
        for i in range(WINDOW, len(msgs)):
            a = embs[i-WINDOW:i].mean(axis=0)
            b = embs[i-WINDOW+1:i+1].mean(axis=0)
            if float(np.dot(a, b)) < THRESHOLD:
                shifts.append(i)
        shifts.append(len(msgs))
        for s, e in zip(shifts, shifts[1:]):
            if e - s >= MIN_BLOCK:
                blocks.append({
                    "cid": sess["cid"],
                    "title": sess["title"],
                    "start": msgs[s]["offset"],
                    "end": msgs[e-1]["offset"],
                    "msg_indices": [m["idx"] for m in msgs[s:e]],
                })
    return blocks

def main():
    print("Loading...")
    docs, meta, sessions = load_messages()
    print(f"{len(docs)} messages, {len(sessions)} sessions")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Message-level BERTopic...")
    topic_model = BERTopic(embedding_model=model, min_topic_size=MIN_TOPIC, verbose=True)
    topics, _ = topic_model.fit_transform(docs)

    print("Detecting blocks...")
    blocks = detect_blocks(sessions, model)
    print(f"{len(blocks)} blocks")

    # multi-topic per block
    block_topics = []
    for b in blocks:
        counts = Counter(topics[i] for i in b["msg_indices"] if topics[i] != -1)
        kept = [(tid, n) for tid, n in counts.most_common() if n >= MIN_TOPIC_IN_BLOCK][:MAX_TOPICS_PER_BLOCK]
        block_topics.append(kept)

    # members: topic -> list of blocks that contain it
    by_topic = defaultdict(list)
    with open(MEMBERS, "w") as mf:
        for bi, b in enumerate(blocks):
            for tid, n in block_topics[bi]:
                rec = {
                    "topic": int(tid),
                    "cid": b["cid"],
                    "title": b["title"],
                    "start": b["start"],
                    "end": b["end"],
                    "count": n,
                    "snippet": docs[b["msg_indices"][0]][:140].replace("\n", " "),
                }
                by_topic[tid].append(rec)
                mf.write(json.dumps(rec) + "\n")

    topic_info = topic_model.get_topic_info()
    with open(INDEX, "w") as out:
        out.write("# Multi-topic Block Index\n\n")
        out.write(f"Messages: {len(docs)} | Blocks: {len(blocks)} | Topics: {len(topic_info)-1}\n\n")
        out.write(f"Parameters: window={WINDOW}, threshold={THRESHOLD}, min_in_block={MIN_TOPIC_IN_BLOCK}\n\n")
        for _, row in topic_info.iterrows():
            tid = int(row["Topic"])
            if tid == -1:
                continue
            words = ", ".join(w for w, _ in topic_model.get_topic(tid)[:10])
            members = by_topic[tid]
            out.write(f"## Topic {tid} ({len(members)} blocks)\n\n")
            out.write(f"**Keywords:** {words}\n\n")
            for m in members[:8]:
                out.write(
                    f"- `{m['cid']}` **{m['title']}** @{m['start']}–{m['end']} ({m['count']} msgs): {m['snippet']}…\n"
                )
            if len(members) > 8:
                out.write(f"- … +{len(members)-8} more in jsonl\n")
            out.write("\n")

    print(f"Wrote {INDEX}")
    print(f"Wrote {MEMBERS}")

if __name__ == "__main__":
    main()
