#!/usr/bin/env python3
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATA = Path("data/processed")
DIM = 1024

corpus = {
    row["doc_id"]: row
    for row in pq.read_table(DATA / "corpus.parquet").to_pylist()
}


def embeddings(filename, id_column):
    parquet = pq.ParquetFile(DATA / filename)

    for batch in parquet.iter_batches(
        batch_size=1024,
        columns=[id_column, "embedding"],
    ):
        ids = batch.column(0).to_pylist()
        vectors = (
            batch.column(1)
            .flatten()
            .to_numpy()
            .reshape(len(ids), 4096)
        )

        vectors = vectors[:, :DIM].copy()
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)

        assert np.all(norms > 0)
        vectors /= norms

        for identifier, vector in zip(ids, vectors):
            yield identifier, json.dumps(
                vector.tolist(), separators=(",", ":")
            )


with subprocess.Popen(
    [
        "docker", "compose", "exec", "-T", "postgres",
        "psql", "-U", "rag", "-d", "rag",
        "-v", "ON_ERROR_STOP=1",
    ],
    stdin=subprocess.PIPE,
    text=True,
    encoding="utf-8",
) as process:
    stream = process.stdin

    stream.write(f"""
BEGIN;

CREATE TABLE documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    sentences JSONB NOT NULL,
    embedding vector({DIM}) NOT NULL,
    search_vector TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', title || ' ' || body)
    ) STORED
);

CREATE TABLE query_embeddings (
    question_id TEXT PRIMARY KEY,
    embedding vector({DIM}) NOT NULL
);

\\copy documents(doc_id,title,body,sentences,embedding) FROM STDIN WITH (FORMAT csv)
""")

    writer = csv.writer(stream, lineterminator="\n")

    for doc_id, vector in embeddings(
        "embeddings.parquet", "doc_id"
    ):
        doc = corpus[doc_id]

        writer.writerow([
            doc_id,
            doc["title"],
            doc["text"],
            json.dumps(doc["sentences"], ensure_ascii=False),
            vector,
        ])

    stream.write("\\.\n")

    stream.write(
        "\\copy query_embeddings(question_id,embedding) "
        "FROM STDIN WITH (FORMAT csv)\n"
    )

    for question_id, vector in embeddings(
        "query_embeddings.parquet", "question_id"
    ):
        writer.writerow([question_id, vector])

    stream.write("\\.\n")

    stream.write("""
CREATE INDEX documents_search_idx
ON documents USING GIN (search_vector);

COMMIT;

ANALYZE documents;
ANALYZE query_embeddings;

SELECT count(*) FROM documents;
SELECT count(*) FROM query_embeddings;
""")

    stream.close()

    if process.wait() != 0:
        raise RuntimeError("Database import failed")

print("Database import complete.")