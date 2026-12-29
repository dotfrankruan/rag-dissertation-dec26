import json
import os
import subprocess
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

MODEL = "gpt-6-luna"

rows = pq.read_table(
    "data/processed/evaluation.parquet"
).to_pylist()

question = next(row for row in rows if row["eligible"])

sql = """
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
FROM hybrid_search(:'question', :'qid', 10) r
JOIN documents d USING (doc_id);
"""

result = subprocess.run(
    [
        "docker", "compose", "exec", "-T", "postgres",
        "psql", "-X", "-qAt", "-U", "rag", "-d", "rag",
        "-v", "ON_ERROR_STOP=1",
        "-v", f"question={question['question']}",
        "-v", f"qid={question['question_id']}",
    ],
    input=sql,
    capture_output=True,
    text=True,
    check=True,
)

documents = json.loads(result.stdout)

context = []
mapping = {}

for i, doc in enumerate(documents, start=1):
    ref = f"D{i}"
    mapping[ref] = doc["doc_id"]

    context.append({
        "document": ref,
        "title": doc["title"],
        "sentences": [
            {"sentence_id": j, "text": sentence}
            for j, sentence in enumerate(doc["sentences"])
        ],
    })

schema = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": ["answered", "abstained"],
        },
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "document": {"type": "string"},
                    "sentence_id": {"type": "integer"},
                },
                "required": ["document", "sentence_id"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["status", "answer", "citations"],
    "additionalProperties": False,
}

payload = {
    "model": MODEL,
    "reasoning": {"effort": "none"},
    "instructions": Path("prompts/grounded.txt").read_text(),
    "input": json.dumps({
        "question": question["question"],
        "documents": context,
    }),
    "text": {
        "format": {
            "type": "json_schema",
            "name": "rag_answer",
            "strict": True,
            "schema": schema,
        }
    },
    "max_output_tokens": 512,
    "store": False,
}

request = urllib.request.Request(
    "https://api.openai.com/v1/responses",
    data=json.dumps(payload).encode(),
    headers={
        "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
        "Content-Type": "application/json",
    },
)

with urllib.request.urlopen(request, timeout=120) as response:
    raw = json.load(response)

Path("results").mkdir(exist_ok=True)

Path("results/smoke_hybrid.json").write_text(
    json.dumps({
        "question_id": question["question_id"],
        "request": payload,
        "response": raw,
        "document_mapping": mapping,
    }, indent=2, ensure_ascii=False)
)

if raw.get("status") != "completed":
    raise RuntimeError(f"Incomplete API response: {raw.get('status')}")

output_text = "".join(
    content["text"]
    for item in raw.get("output", [])
    for content in item.get("content", [])
    if content.get("type") == "output_text"
)

answer = json.loads(output_text)

print("Question:", question["question"])
print("Answer:", json.dumps(answer, indent=2))
print("Reference:", question["answer"])
print("Usage:", raw.get("usage"))
print("Model:", raw.get("model"))