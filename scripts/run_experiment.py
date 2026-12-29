#!/usr/bin/env python3
import copy
import json
import random
import time
import argparse
from pathlib import Path

import pyarrow.parquet as pq

from generate_agent import (
    database_query,
    call_model,
    run_agent,
)

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=10)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

GROUPS = ("G0", "G1", "G2", "G3", "G4")

template = json.loads(
    Path("results/smoke_hybrid.json").read_text()
)["request"]

grounded = Path("prompts/grounded.txt").read_text()
closed_book = Path("prompts/closed_book.txt").read_text()

rows = pq.read_table(
    "data/processed/evaluation.parquet"
).to_pylist()

eligible = sorted(
    (
        row for row in rows
        if row["eligible"]
        and row["question_id"] != "5a8b57f25542995d1e6f1371"
    ),
    key=lambda row: row["question_id"],
)

sample = random.Random(args.seed).sample(eligible, args.n)

out = Path(f"results/pilot_n{args.n}_seed{args.seed}")
out.mkdir(parents=True, exist_ok=True)

config = {
    "seed": args.seed,
    "question_ids": [q["question_id"] for q in sample],
    "groups": list(GROUPS),
    "request_template": {
        k: v for k, v in template.items()
        if k not in ("input", "instructions")
    },
    "grounded_prompt": grounded,
    "closed_book_prompt": closed_book,
    "agent_max_tool_calls": 3,
}

manifest = out / "config.json"

if manifest.exists():
    if json.loads(manifest.read_text()) != config:
        raise RuntimeError("Experiment configuration changed")
else:
    manifest.write_text(json.dumps(config, indent=2))

result_file = out / "results.jsonl"

completed = set()

if result_file.exists():
    with result_file.open() as f:
        for line in f:
            record = json.loads(line)
            completed.add(
                (record["question_id"], record["group"])
            )


def retrieve(q, group):
    if group == "G0":
        return []

    functions = {
        "G1": "bm25_search(:'question', 10)",
        "G2": "dense_search(:'qid', 10)",
        "G3": "hybrid_search(:'question', :'qid', 10, 100, 60)",
        "G4": "hybrid_search(:'question', :'qid', 10, 100, 60)",
    }

    return database_query(
        f"""
        SELECT COALESCE(
            json_agg(
                json_build_object(
                    'doc_id', d.doc_id,
                    'title', d.title,
                    'sentences', d.sentences
                )
                ORDER BY r.score DESC, r.doc_id
            ),
            '[]'::json
        )
        FROM {functions[group]} r
        JOIN documents d USING (doc_id);
        """,
        question=q["question"],
        qid=q["question_id"],
    )


def extract_answer(response):
    if response["status"] != "completed":
        raise RuntimeError(response["status"])

    return json.loads("".join(
        content["text"]
        for item in response["output"]
        if item["type"] == "message"
        for content in item["content"]
        if content["type"] == "output_text"
    ))


for i, q in enumerate(sample, 1):
    for group in GROUPS:
        key = (q["question_id"], group)

        if key in completed:
            continue

        start = time.perf_counter()
        docs = retrieve(q, group)

        mapping = {}
        context = []

        for j, doc in enumerate(docs, 1):
            ref = f"D{j}"
            mapping[ref] = doc["doc_id"]

            context.append({
                "document": ref,
                "title": doc["title"],
                "sentences": [
                    {"sentence_id": s, "text": text}
                    for s, text in enumerate(doc["sentences"])
                ],
            })

        payload = copy.deepcopy(template)

        payload["instructions"] = (
            closed_book if group == "G0" else grounded
        )

        payload["input"] = json.dumps({
            "question": q["question"],
            "documents": context,
        }, ensure_ascii=False)

        initial_doc_ids = list(mapping.values())

        if group == "G4":
            result = run_agent(
                payload,
                mapping,
                force_tool=False,
            )
        else:
            response = call_model(payload)

            result = {
                "answer": extract_answer(response),
                "document_mapping": mapping,
                "tool_calls": 0,
                "trace": [{
                    "request": payload,
                    "response": response,
                }],
            }

        record = {
            **result,
            "question_id": q["question_id"],
            "group": group,
            "initial_doc_ids": initial_doc_ids,
            "elapsed_seconds": time.perf_counter() - start,
        }

        with result_file.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        completed.add(key)

        print(
            f"[{i}/{args.n}] {group}: "
            f"{result['answer']['answer']!r} "
            f"({record['elapsed_seconds']:.2f}s)",
            flush=True,
        )

print("Experiment completed:", out)