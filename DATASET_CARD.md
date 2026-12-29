---
pretty_name: HotpotQA with Qwen3-Embedding-8B
license: cc-by-sa-4.0
language:
  - en
task_categories:
  - question-answering
  - text-retrieval
tags:
  - rag
  - embeddings
  - multi-hop
  - retrieval
configs:
  - config_name: corpus
    default: true
    data_files:
      - split: validation
        path: data/corpus.parquet
  - config_name: evaluation
    data_files:
      - split: validation
        path: data/evaluation.parquet
  - config_name: document_embeddings
    data_files:
      - split: validation
        path: data/embeddings.parquet
  - config_name: query_embeddings
    data_files:
      - split: validation
        path: data/query_embeddings.parquet
---

# HotpotQA with Qwen3-Embedding-8B

## Dataset Description

This dataset provides a deduplicated document corpus,
evaluation questions, and precomputed dense embeddings
for research on retrieval-augmented generation (RAG).

It is derived from the validation split of the distractor
configuration of [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa).

## Dataset Structure

| File | Records | Description |
|---|---:|---|
| corpus.parquet | 66,635 | Deduplicated document passages |
| evaluation.parquet | 7,405 | Questions and reference annotations |
| embeddings.parquet | 66,635 | Document embeddings |
| query_embeddings.parquet | 7,404 | Query embeddings |

One evaluation record is marked as ineligible because
a supporting sentence index is outside the corresponding
document passage.

Document embeddings are associated with `doc_id`,
while query embeddings are associated with `question_id`.

## Embedding Configuration

| Parameter | Configuration |
|---|---|
| Model | Qwen/Qwen3-Embedding-8B |
| Model revision | 1d8ad4ca9b3dd8059ad90a75d4983776a23d44af |
| Dimensions | 4096 |
| Inference precision | BF16 |
| Storage precision | FP32 |
| Normalization | L2 |
| Document input | Title and document text |
| Query input | Question with retrieval instruction |
| Hardware | NVIDIA A800 80GB PCIe |
| Generation date | 2026-12-28 |
| File format | Apache Parquet |

## Intended Use

This dataset is intended for evaluating and comparing
lexical, dense, hybrid, and agentic retrieval strategies.

Reference answers and supporting facts are reserved for
evaluation and should not be exposed to retrieval or
generation systems as answers.

## Limitations

The document corpus consists of passages extracted from
HotpotQA rather than the complete Wikipedia collection.

The resulting retrieval environment differs from the
original HotpotQA evaluation protocols.

Potential contamination of pretrained language models
with publicly available benchmark data cannot be excluded.

## Integrity

SHA-256 checksums for the embedding files are provided
in `data/checksums.txt`.

## License and Attribution

This dataset is distributed under CC BY-SA 4.0.

The original dataset and embedding model should be
acknowledged when using these artifacts:

- [HotpotQA (Yang et al., 2018)](https://arxiv.org/abs/1809.09600)
- [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B)
