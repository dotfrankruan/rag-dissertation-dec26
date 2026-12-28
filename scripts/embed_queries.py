#!/usr/bin/env python3
import torch
import torch.nn.functional as F
import pyarrow as pa
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

MODEL = "Qwen/Qwen3-Embedding-8B"
REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
DIM = 4096

model = SentenceTransformer(
    MODEL,
    revision=REVISION,
    device="cuda",
    local_files_only=True,
    model_kwargs={"torch_dtype": torch.bfloat16},
    processor_kwargs={"padding_side": "left"},
)

data = pq.read_table(
    "evaluation.parquet",
    columns=["question_id", "question"],
    filters=[("eligible", "=", True)],
)

schema = pa.schema([
    ("question_id", pa.string()),
    ("embedding", pa.list_(pa.float32(), DIM)),
], metadata={
    "model": MODEL,
    "revision": REVISION,
    "inference_dtype": "bfloat16",
    "embedding_dim": str(DIM),
    "normalization": "l2",
    "prompt_name": "query",
})

processed = 0

with pq.ParquetWriter(
    "query_embeddings.parquet",
    schema,
    compression="zstd",
) as writer:
    for batch in data.to_batches(max_chunksize=1024):
        rows = batch.to_pylist()

        vectors = model.encode(
            [row["question"] for row in rows],
            prompt_name="query",
            batch_size=64,
            convert_to_tensor=True,
            normalize_embeddings=False,
        )

        vectors = F.normalize(
            vectors.float(), dim=1
        ).cpu().numpy()

        embeddings = pa.FixedSizeListArray.from_arrays(
            pa.array(vectors.reshape(-1), type=pa.float32()),
            DIM,
        )

        writer.write_table(pa.Table.from_arrays([
            pa.array([row["question_id"] for row in rows]),
            embeddings,
        ], schema=schema))

        processed += len(rows)
        print(f"Processed queries: {processed:,}", flush=True)

print("Done.")
