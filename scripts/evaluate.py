#!/usr/bin/env python3
import json
import re
import string
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
args = parser.parse_args()

evaluation = {
    r["question_id"]: r
    for r in pq.read_table(
        "data/processed/evaluation.parquet"
    ).to_pylist()
    if r["eligible"]
}

sentence_counts = {
    r["doc_id"]: len(r["sentences"])
    for r in pq.read_table(
        "data/processed/corpus.parquet",
        columns=["doc_id", "sentences"],
    ).to_pylist()
}


def normalize(text):
    text = text.lower()
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def answer_scores(pred, gold):
    pred, gold = normalize(pred), normalize(gold)

    em = float(pred == gold)

    special = {"yes", "no", "noanswer"}

    if (pred in special or gold in special) and not em:
        return em, 0.0

    p, g = pred.split(), gold.split()

    overlap = sum((Counter(p) & Counter(g)).values())

    f1 = 2 * overlap / (len(p) + len(g)) if overlap else 0.0

    return em, f1


def set_scores(pred, gold):
    overlap = len(pred & gold)

    precision = overlap / len(pred) if pred else 0.0
    recall = overlap / len(gold) if gold else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return precision, recall, f1


results = []

with (args.directory / "results.jsonl").open() as f:
    records = [json.loads(line) for line in f]

for record in records:
    q = evaluation[record["question_id"]]
    group = record["group"]
    response = record["answer"]

    abstained = response["status"] == "abstained"

    pred = "" if abstained else response["answer"]

    em, f1 = answer_scores(pred, q["answer"])

    gold_facts = {
        (fact["doc_id"], fact["sentence_id"])
        for fact in q["supporting_facts"]
    }

    gold_docs = {doc_id for doc_id, _ in gold_facts}

    initial_docs = set(record["initial_doc_ids"])

    mapping = record["document_mapping"]
    exposed_docs = set(mapping.values())

    predicted_facts = set()
    valid_citations = 0
    total_citations = len(response["citations"])

    for citation in response["citations"]:
        ref = citation["document"]
        sid = citation["sentence_id"]
        doc_id = mapping.get(ref)

        valid = (
            doc_id in sentence_counts
            and type(sid) is int
            and 0 <= sid < sentence_counts[doc_id]
        )

        if valid:
            valid_citations += 1
            predicted_facts.add((doc_id, sid))
        else:
            predicted_facts.add((f"INVALID:{ref}", sid))

    sp_p, sp_r, sp_f1 = set_scores(
        predicted_facts, gold_facts
    )

    results.append({
        "question_id": q["question_id"],
        "group": group,
        "reference": q["answer"],
        "prediction": response["answer"],
        "abstained": abstained,
        "em": em,
        "answer_f1": f1,
        "doc_recall_10": (
            len(initial_docs & gold_docs) / len(gold_docs)
            if group != "G0" and gold_docs else None
        ),
        "exposed_doc_recall": (
            len(exposed_docs & gold_docs) / len(gold_docs)
            if group != "G0" and gold_docs else None
        ),
        "support_precision": sp_p if group != "G0" else None,
        "support_recall": sp_r if group != "G0" else None,
        "support_f1": sp_f1 if group != "G0" else None,
        "valid_citations": valid_citations,
        "total_citations": total_citations,
        "tool_calls": record["tool_calls"],
        "latency": record["elapsed_seconds"],
    })


def avg(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return mean(values) if values else None


def pct(value):
    return f"{value * 100:.1f}%" if value is not None else "N/A"


for group in ("G0", "G1", "G2", "G3", "G4"):
    rows = [r for r in results if r["group"] == group]

    if not rows:
        continue

    total = sum(r["total_citations"] for r in rows)
    valid = sum(r["valid_citations"] for r in rows)

    print(f"\n=== {group} (n={len(rows)}) ===")
    print("Exact Match:       ", pct(avg(rows, "em")))
    print("Answer F1:         ", pct(avg(rows, "answer_f1")))
    print("Document Recall@10:", pct(avg(rows, "doc_recall_10")))
    print("Exposed Recall:    ", pct(avg(rows, "exposed_doc_recall")))
    print("Supporting Fact F1:", pct(avg(rows, "support_f1")))
    print("Citation Validity: ", pct(valid / total if total else None))
    print("Abstention Rate:   ", pct(avg(rows, "abstained")))
    print("Mean Latency:      ", f"{avg(rows, 'latency'):.3f}s")
    print("Mean Tool Calls:   ", f"{avg(rows, 'tool_calls'):.2f}")

(args.directory / "scores.json").write_text(
    json.dumps(results, indent=2, ensure_ascii=False)
)