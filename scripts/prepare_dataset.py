#!/usr/bin/env python3
# import pyarrow.parquet as pq

# pf = pq.ParquetFile("./data/raw/hotpotqa/distractor/validation-00000-of-00001.parquet")

# print(pf.schema_arrow)
# print(pf.metadata.num_rows)

import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

source = Path(sys.argv[1])
output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

rows = pq.read_table(source).to_pylist()

corpus = {}
evaluation = []

for row in rows:
    title_to_ids = {}

    # Build the shared document corpus.
    for title, sentences in zip(
        row["context"]["title"],
        row["context"]["sentences"],
        strict=True,
    ):
        payload = json.dumps(
            [title, sentences],
            ensure_ascii=False,
        ).encode("utf-8")

        doc_id = hashlib.sha256(payload).hexdigest()

        corpus.setdefault(doc_id, {
            "doc_id": doc_id,
            "title": title,
            "sentences": sentences,
            "text": " ".join(s.strip() for s in sentences),
        })

        title_to_ids.setdefault(title, set()).add(doc_id)

    # Map reference evidence to corpus documents.
    supporting_facts = []

    for title, sent_id in zip(
        row["supporting_facts"]["title"],
        row["supporting_facts"]["sent_id"],
        strict=True,
    ):
        candidates = title_to_ids.get(title, set())
        doc_id = next(iter(candidates)) if len(candidates) == 1 else None

        if doc_id is not None:
            if not 0 <= sent_id < len(corpus[doc_id]["sentences"]):
                doc_id = None

        supporting_facts.append({
            "doc_id": doc_id,
            "title": title,
            "sentence_id": sent_id,
        })

    eligible = bool(supporting_facts) and all(
        fact["doc_id"] is not None
        for fact in supporting_facts
    )

    evaluation.append({
        "question_id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "type": row["type"],
        "level": row["level"],
        "supporting_facts": supporting_facts,
        "eligible": eligible,
    })

pq.write_table(
    pa.Table.from_pylist(list(corpus.values())),
    output / "corpus.parquet",
    compression="zstd",
)

pq.write_table(
    pa.Table.from_pylist(evaluation),
    output / "evaluation.parquet",
    compression="zstd",
)

print(f"Source records:     {len(rows):,}")
print(f"Unique documents:   {len(corpus):,}")
print(f"Eligible questions: {sum(r['eligible'] for r in evaluation):,}")
print(f"Invalid questions:  {sum(not r['eligible'] for r in evaluation):,}")
