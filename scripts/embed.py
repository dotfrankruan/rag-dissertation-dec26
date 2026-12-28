#!/usr/bin/env python3
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import pyarrow as pa
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer
from huggingface_hub import model_info

parser = argparse.ArgumentParser()
parser.add_argument("input")
parser.add_argument("output")
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--limit", type=int)
parser.add_argument("--revision")
args = parser.parse_args()

MODEL = "Qwen/Qwen3-Embedding-8B"
DIM = 4096

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required")

revision = args.revision or model_info(MODEL).sha

print("GPU:", torch.cuda.get_device_name(0))
print("Model:", MODEL)
print("Revision:", revision)

model = SentenceTransformer(
    MODEL,
    revision=revision,
    device="cuda",
    model_kwargs={"torch_dtype": torch.bfloat16},
    tokenizer_kwargs={"padding_side": "left"},
)

schema = pa.schema([
    ("doc_id", pa.string()),
    ("embedding", pa.list_(pa.float32(), DIM)),
], metadata={
    "model": MODEL,
    "revision": revision,
    "inference_dtype": "bfloat16",
    "embedding_dim": str(DIM),
    "normalization": "l2",
    "input_format": "title + newline + text",
})

source = pq.ParquetFile(args.input)
Path(args.output).parent.mkdir(parents=True, exist_ok=True)

processed = 0

with pq.ParquetWriter(
    args.output,
    schema,
    compression="zstd",
) as writer:
    for batch in source.iter_batches(
        batch_size=1024,
        columns=["doc_id", "title", "text"],
    ):
        if args.limit is not None:
            remaining = args.limit - processed
            if remaining <= 0:
                break
            batch = batch.slice(0, remaining)

        rows = batch.to_pylist()

        texts = [
            row["title"] + "\n" + row["text"]
            for row in rows
        ]

        vectors = model.encode(
            texts,
            batch_size=args.batch_size,
            convert_to_tensor=True,
            normalize_embeddings=False,
        )

        vectors = F.normalize(
            vectors.float(), dim=1
        ).cpu().numpy()

        assert vectors.shape == (len(rows), DIM)

        embeddings = pa.FixedSizeListArray.from_arrays(
            pa.array(vectors.reshape(-1), type=pa.float32()),
            DIM,
        )

        table = pa.Table.from_arrays([
            pa.array([row["doc_id"] for row in rows]),
            embeddings,
        ], schema=schema)

        writer.write_table(table)

        processed += len(rows)
        print(f"Processed: {processed:,}", flush=True)

print("Done:", args.output)
