#!/usr/bin/env python3
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DATA = Path("data/processed")
DIM = 4096

corpus = pq.read_table(DATA / "corpus.parquet")
evaluation = pq.read_table(DATA / "evaluation.parquet")

assert corpus.num_rows == 66635
assert evaluation.num_rows == 7405

doc_ids = corpus["doc_id"].to_pylist()
question_ids = evaluation["question_id"].to_pylist()
eligible = evaluation["eligible"].to_pylist()

assert None not in doc_ids
assert None not in question_ids
assert None not in eligible
assert len(set(doc_ids)) == len(doc_ids)
assert len(set(question_ids)) == len(question_ids)

valid_ids = {
    qid for qid, flag in zip(question_ids, eligible)
    if flag
}

assert len(valid_ids) == 7404

print("PASS: Dataset records and unique identifiers")


def validate_embeddings(filename, id_column, expected_ids):
    path = DATA / filename
    parquet = pq.ParquetFile(path)

    assert parquet.metadata.num_rows == len(expected_ids)

    dtype = parquet.schema_arrow.field("embedding").type
    assert pa.types.is_fixed_size_list(dtype)
    assert dtype.list_size == DIM
    assert dtype.value_type == pa.float32()

    ids = pq.read_table(
        path, columns=[id_column]
    )[id_column].to_pylist()

    assert len(ids) == len(set(ids))
    assert set(ids) == expected_ids

    max_error = 0.0

    for batch in parquet.iter_batches(
        batch_size=1024,
        columns=["embedding"],
    ):
        arr = batch.column(0)

        assert arr.null_count == 0
        assert arr.flatten().null_count == 0

        vectors = arr.flatten().to_numpy().reshape(-1, DIM)

        assert np.isfinite(vectors).all()

        norms = np.linalg.norm(vectors, axis=1)
        error = float(np.max(np.abs(norms - 1.0)))

        max_error = max(max_error, error)

        assert error < 1e-4

    print(f"PASS: {filename}")
    print(f"  Records: {len(ids):,}")
    print(f"  Dimensions: {DIM}")
    print(f"  Maximum L2 norm error: {max_error:.8f}")


validate_embeddings(
    "embeddings.parquet",
    "doc_id",
    set(doc_ids),
)

validate_embeddings(
    "query_embeddings.parquet",
    "question_id",
    valid_ids,
)

print("ALL VALIDATION CHECKS PASSED")