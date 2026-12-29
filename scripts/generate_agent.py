#!/usr/bin/env python3
import copy
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

MAX_TOOL_CALLS = 3

TOOLS = [
    {
        "type": "function",
        "name": "search",
        "description": (
            "Search the document corpus using keywords. "
            "Returns the three highest-ranked BM25 documents "
            "with sentence identifiers."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "get_document",
        "description": (
            "Retrieve the original passage and its numbered "
            "sentences using a previously observed document identifier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "document": {"type": "string"},
            },
            "required": ["document"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


def database_query(sql, **variables):
    command = [
        "docker", "compose", "exec", "-T", "postgres",
        "psql", "-X", "-qAt", "-U", "rag", "-d", "rag",
        "-v", "ON_ERROR_STOP=1",
    ]

    for key, value in variables.items():
        command.extend(["-v", f"{key}={value}"])

    result = subprocess.run(
        command,
        input=sql,
        capture_output=True,
        text=True,
        check=True,
    )

    return json.loads(result.stdout)


def search(query):
    return database_query("""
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
        FROM bm25_search(:'query', 3) r
        JOIN documents d USING (doc_id);
    """, query=query)


def get_document(doc_id):
    return database_query("""
        SELECT json_build_object(
            'doc_id', doc_id,
            'title', title,
            'sentences', sentences
        )
        FROM documents
        WHERE doc_id = :'doc_id';
    """, doc_id=doc_id)


def call_model(payload):
    request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": (
                f"Bearer {os.environ['OPENAI_API_KEY']}"
            ),
            "Content-Type": "application/json",
        },
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def run_agent(initial_payload, initial_mapping, force_tool=False):
    payload = copy.deepcopy(initial_payload)
    mapping = dict(initial_mapping)
    reverse_mapping = {v: k for k, v in mapping.items()}

    messages = [
        {
            "role": "user",
            "content": payload["input"],
        }
    ]

    payload["instructions"] = (
        Path("prompts/grounded.txt").read_text()
        + "\nYou may search for additional evidence or retrieve "
          "original passages using the available tools. "
          "Use tools when the existing evidence is insufficient "
          "or requires verification. "
          "Do not exceed three tool calls. "
          "Answer only after obtaining sufficient evidence."
    )

    payload["tools"] = TOOLS
    payload["parallel_tool_calls"] = False

    trace = []
    tool_calls = 0

    def register_document(doc):
        doc_id = doc["doc_id"]

        if doc_id not in reverse_mapping:
            ref = f"D{len(mapping) + 1}"
            mapping[ref] = doc_id
            reverse_mapping[doc_id] = ref

        return {
            "document": reverse_mapping[doc_id],
            "title": doc["title"],
            "sentences": [
                {"sentence_id": i, "text": sentence}
                for i, sentence in enumerate(doc["sentences"])
            ],
        }

    while True:
        payload["input"] = messages

        if tool_calls >= MAX_TOOL_CALLS:
            payload["tool_choice"] = "none"
        elif force_tool and not trace:
            payload["tool_choice"] = "required"
        else:
            payload["tool_choice"] = "auto"

        response = call_model(payload)

        trace.append({
            "request": copy.deepcopy(payload),
            "response": response,
        })

        if response.get("status") != "completed":
            raise RuntimeError(response.get("status"))

        calls = [
            item for item in response["output"]
            if item["type"] == "function_call"
        ]

        if not calls:
            output_text = "".join(
                content["text"]
                for item in response["output"]
                for content in item.get("content", [])
                if content.get("type") == "output_text"
            )

            return {
                "answer": json.loads(output_text),
                "tool_calls": tool_calls,
                "document_mapping": mapping,
                "trace": trace,
            }

        messages.extend(response["output"])

        for call in calls:
            if tool_calls >= MAX_TOOL_CALLS:
                raise RuntimeError("Tool call budget exceeded")

            tool_calls += 1
            arguments = json.loads(call["arguments"])

            print(f"Tool {tool_calls}: {call['name']}")
            print("Arguments:", arguments)

            if call["name"] == "search":
                query = arguments["query"]

                if len(query) > 500:
                    output = {"error": "Query too long"}
                else:
                    output = [
                        register_document(doc)
                        for doc in search(query)
                    ]

            elif call["name"] == "get_document":
                ref = arguments["document"]

                if ref not in mapping:
                    output = {"error": "Unknown document"}
                else:
                    output = register_document(
                        get_document(mapping[ref])
                    )

            else:
                output = {"error": "Unknown tool"}

            messages.append({
                "type": "function_call_output",
                "call_id": call["call_id"],
                "output": json.dumps(
                    output, ensure_ascii=False
                ),
            })


if __name__ == "__main__":
    initial = json.loads(
        Path("results/smoke_hybrid.json").read_text()
    )

    result = run_agent(
        initial["request"],
        initial["document_mapping"],
        force_tool="--force-tool" in sys.argv,
    )

    result["question_id"] = initial["question_id"]

    Path("results/smoke_agent.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )

    print(json.dumps(result["answer"], indent=2))
    print("Total tool calls:", result["tool_calls"])

    for item in result["trace"]:
        print("Usage:", item["response"].get("usage"))