#!/usr/bin/env python3
"""Run paired RAG experiments with durable checkpointing and HTTP retries.

Place this file in the project's scripts/ directory alongside generate_agent.py.
The existing SQL retrieval functions and agent implementation are reused.
"""

import argparse
import copy
import fcntl
import hashlib
import http.client
import json
import os
import random
import ssl
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import pyarrow.parquet as pq
import generate_agent as agent

ROOT = Path(__file__).resolve().parent.parent
GROUPS = ("G0", "G1", "G2", "G3", "G4")
SMOKE_ID = "5a8b57f25542995d1e6f1371"
PILOT_MANIFEST = Path("results/pilot_n10_seed42/config.json")
EVALUATION = Path("data/processed/evaluation.parquet")
SMOKE_RESULT = Path("results/smoke_hybrid.json")
ENDPOINT = "https://api.openai.com/v1/responses"

RETRIEVAL_SQL = {
    "G1": "bm25_search(:'question', 10)",
    "G2": "dense_search(:'qid', 10)",
    "G3": "hybrid_search(:'question', :'qid', 10, 100, 60)",
    "G4": "hybrid_search(:'question', :'qid', 10, 100, 60)",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_completed(path, valid_keys):
    """Resume completed cases; recover an interrupted final JSONL append."""
    completed = set()
    if not path.exists():
        return completed

    with path.open("rb+") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                # Only an unterminated final line is safely recoverable.
                if line.endswith(b"\n"):
                    raise RuntimeError(f"Corrupted JSONL record at byte {offset}")
                f.seek(offset)
                f.truncate()
                f.flush()
                os.fsync(f.fileno())
                print("Recovered interrupted final JSONL write.", flush=True)
                break

            key = (record["question_id"], record["group"])
            if key not in valid_keys or key in completed:
                raise RuntimeError(f"Unexpected or duplicate result: {key}")
            completed.add(key)

            # A complete JSON object without its final newline is recoverable.
            if not line.endswith(b"\n"):
                f.write(b"\n")
                f.flush()
                os.fsync(f.fileno())
                break

    return completed


def retry_after_seconds(value):
    if not value:
        return 0.0
    try:
        return max(0.0, float(value))
    except (ValueError, OverflowError):
        try:
            dt = parsedate_to_datetime(value)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return 0.0


class RetryingClient:
    """Callable replacement for generate_agent.call_model.

    Responses remain unchanged; local network events are recorded separately.
    """
    def __init__(self, max_attempts=8, timeout=120):
        self.max_attempts = max_attempts
        self.timeout = timeout
        self.reset()

    def reset(self):
        self.events = []
        self.logical_requests = 0
        self.http_attempts = 0

    def stats(self):
        return {
            "api_requests": self.logical_requests,
            "http_attempts": self.http_attempts,
            "network_retry_count": len(self.events),
            "network_retry_events": copy.deepcopy(self.events),
            "retry_wait_seconds": sum(
                event.get("wait_seconds", 0.0) for event in self.events
            ),
            "failed_attempt_seconds": sum(
                event["failed_attempt_seconds"] for event in self.events
            ),
        }

    def __call__(self, payload):
        self.logical_requests += 1
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        for attempt in range(1, self.max_attempts + 1):
            self.http_attempts += 1
            started = time.perf_counter()
            retry_after = 0.0
            status = None

            try:
                request = urllib.request.Request(
                    ENDPOINT,
                    data=body,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=self.timeout) as r:
                    return json.load(r)

            except urllib.error.HTTPError as e:
                status = e.code
                retry_after = retry_after_seconds(e.headers.get("Retry-After"))
                try:
                    parsed = json.loads(e.read())
                    error = parsed.get("error", {}) if isinstance(parsed, dict) else {}
                    if not isinstance(error, dict):
                        error = {}
                except (ValueError, OSError, http.client.HTTPException):
                    error = {}
                finally:
                    e.close()

                codes = (error.get("code"), error.get("type"))
                if any(c in (
                    "insufficient_quota", "billing_hard_limit_reached"
                ) for c in codes):
                    raise RuntimeError("API quota or billing limit exhausted") from e

                if status not in (408, 409, 429) and not 500 <= status < 600:
                    raise RuntimeError(
                        f"Non-retryable HTTP {status}: {error.get('code') or error.get('type') or e.reason}"
                    ) from e

                reason = f"HTTP {status}"

            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                http.client.HTTPException,
                ssl.SSLError,
                json.JSONDecodeError,
                UnicodeDecodeError,
            ) as e:
                reason = f"{type(e).__name__}: {e}"

            failed_attempt_seconds = time.perf_counter() - started
            if attempt == self.max_attempts:
                raise RuntimeError(
                    f"Request failed after {self.max_attempts} attempts: {reason}"
                )

            delay = max(
                min(60.0, 2.0 ** attempt) + random.SystemRandom().random(),
                retry_after,
            )
            event = {
                "at": utc_now(),
                "api_request": self.logical_requests,
                "failed_attempt": attempt,
                "http_status": status,
                "reason": reason,
                "failed_attempt_seconds": failed_attempt_seconds,
                "scheduled_wait_seconds": delay,
            }
            self.events.append(event)

            print(
                f"[RETRY {attempt}/{self.max_attempts - 1}] "
                f"{reason}; waiting {delay:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            sleep_start = time.perf_counter()
            time.sleep(delay)
            event["wait_seconds"] = time.perf_counter() - sleep_start


def retrieve(question, group):
    if group == "G0":
        return []

    return agent.database_query(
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
        FROM {RETRIEVAL_SQL[group]} r
        JOIN documents d USING (doc_id);
        """,
        question=question["question"],
        qid=question["question_id"],
    )


def extract_answer(response):
    if response.get("status") != "completed":
        raise RuntimeError(f"API response status: {response.get('status')}")
    parts = [
        part["text"]
        for item in response.get("output", [])
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    ]
    if not parts:
        raise RuntimeError("No structured answer in API response")
    answer = json.loads("".join(parts))
    validate_answer(answer)
    return answer


def validate_answer(answer):
    if not isinstance(answer, dict) or (
        answer.get("status") not in ("answered", "abstained")
        or not isinstance(answer.get("answer"), str)
        or not isinstance(answer.get("citations"), list)
    ):
        raise RuntimeError("Malformed structured answer")
    for citation in answer["citations"]:
        if not isinstance(citation, dict) or (
            not isinstance(citation.get("document"), str)
            or type(citation.get("sentence_id")) is not int
        ):
            raise RuntimeError("Malformed citation")


def run_case(question, group, template, grounded, closed_book, client):
    client.reset()
    started = time.perf_counter()

    docs = retrieve(question, group)
    mapping = {}
    context = []

    for j, doc in enumerate(docs, 1):
        ref = f"D{j}"
        mapping[ref] = doc["doc_id"]
        context.append({
            "document": ref,
            "title": doc["title"],
            "sentences": [
                {"sentence_id": sid, "text": text}
                for sid, text in enumerate(doc["sentences"])
            ],
        })

    initial_doc_ids = list(mapping.values())

    payload = copy.deepcopy(template)
    payload["instructions"] = closed_book if group == "G0" else grounded
    # Deliberately exclude reference answers and gold supporting facts.
    payload["input"] = json.dumps({
        "question": question["question"],
        "documents": context,
    }, ensure_ascii=False)

    if group == "G4":
        # Preserve the original agent and its tool budget; tools are not forced.
        result = agent.run_agent(payload, mapping, force_tool=False)
        validate_answer(result["answer"])
    else:
        response = client(payload)
        result = {
            "answer": extract_answer(response),
            "document_mapping": mapping,
            "tool_calls": 0,
            "trace": [{"request": payload, "response": response}],
        }

    elapsed = time.perf_counter() - started
    network = client.stats()
    return {
        **result,
        "question_id": question["question_id"],
        "group": group,
        "initial_doc_ids": initial_doc_ids,
        "elapsed_seconds": elapsed,
        "elapsed_excluding_retry_seconds": max(
            0.0, elapsed
            - network["retry_wait_seconds"]
            - network["failed_attempt_seconds"]
        ),
        **network,
        "completed_at": utc_now(),
    }


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument(
        "--exclude-config", type=Path, action="append", default=[],
        help="Exclude questions from another experiment manifest (repeatable).",
    )
    args = parser.parse_args()

    if args.n < 1 or args.max_attempts < 1 or args.timeout <= 0:
        parser.error("n, max-attempts and timeout must be positive")
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY in your environment before starting.")

    template = json.loads(SMOKE_RESULT.read_text(encoding="utf-8"))["request"]
    grounded = Path("prompts/grounded.txt").read_text(encoding="utf-8")
    closed_book = Path("prompts/closed_book.txt").read_text(encoding="utf-8")

    excluded_ids = {SMOKE_ID}
    configs = list(args.exclude_config)
    if args.formal:
        configs.append(PILOT_MANIFEST)
    for path in configs:
        # Fail on missing manifests rather than risk mixing pilot/test cases.
        excluded_ids.update(json.loads(path.read_text())["question_ids"])

    eligible = sorted(
        (
            row for row in pq.read_table(EVALUATION).to_pylist()
            if row["eligible"] and row["question_id"] not in excluded_ids
        ),
        key=lambda row: row["question_id"],
    )
    if len({q["question_id"] for q in eligible}) != len(eligible):
        raise RuntimeError("Duplicate eligible question identifiers")
    if args.n > len(eligible):
        parser.error(f"Only {len(eligible)} eligible questions remain")

    sample = random.Random(args.seed).sample(eligible, args.n)
    question_ids = [q["question_id"] for q in sample]

    prefix = "formal" if args.formal else "pilot"
    out = Path(f"results/{prefix}_n{args.n}_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)

    # Fingerprint the code, prompts and dataset; disallow accidental mixed runs.
    config = {
        "schema_version": 2,
        "formal": args.formal,
        "seed": args.seed,
        "question_ids": question_ids,
        "excluded_question_ids": sorted(excluded_ids),
        "groups": list(GROUPS),
        "request_template": {
            k: v for k, v in template.items()
            if k not in ("input", "instructions")
        },
        "grounded_prompt": grounded,
        "closed_book_prompt": closed_book,
        "retrieval_sql": RETRIEVAL_SQL,
        "agent_max_tool_calls": getattr(agent, "MAX_TOOL_CALLS", 3),
        "agent_force_tool": False,
        "max_http_attempts": args.max_attempts,
        "http_timeout_seconds": args.timeout,
        "evaluation_sha256": sha256(EVALUATION),
        "runner_sha256": sha256(__file__),
        "agent_sha256": sha256(agent.__file__),
    }

    manifest = out / "config.json"
    result_file = out / "results.jsonl"
    valid_keys = {
        (qid, group) for qid in question_ids for group in GROUPS
    }

    # Only one writer may execute a given run at a time (macOS/Linux).
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Experiment already running: {out}") from None

        if manifest.exists():
            if json.loads(manifest.read_text()) != config:
                raise RuntimeError(
                    f"Configuration differs from {manifest}. "
                    "Use the original script/options to resume, or a new run directory/seed. "
                    "Do not overwrite an existing experiment."
                )
        else:
            if result_file.exists():
                raise RuntimeError("Results exist without an experiment manifest")
            write_json_atomic(manifest, config)

        completed = load_completed(result_file, valid_keys)
        total = len(valid_keys)
        print(f"Experiment: {out}", flush=True)
        print(f"Completed: {len(completed)}/{total}", flush=True)

        client = RetryingClient(args.max_attempts, args.timeout)

        # The existing run_agent resolves call_model in its own module.
        # Route its API turns through the same retry client as G0-G3.
        agent.call_model = client

        for i, question in enumerate(sample, 1):
            for group in GROUPS:
                key = (question["question_id"], group)
                if key in completed:
                    continue
                try:
                    record = run_case(
                        question, group, template, grounded, closed_book, client
                    )
                    append_jsonl(result_file, record)
                except Exception as e:
                    append_jsonl(out / "failures.jsonl", {
                        "at": utc_now(),
                        "question_id": key[0],
                        "group": group,
                        "error": f"{type(e).__name__}: {e}",
                        **client.stats(),
                    })
                    print(
                        f"Stopped at [{i}/{args.n}] {group}; "
                        "rerun the same command to resume.",
                        file=sys.stderr, flush=True,
                    )
                    raise

                completed.add(key)
                retries = record["network_retry_count"]
                print(
                    f"[{i}/{args.n}] {group}: "
                    f"{record['answer']['answer']!r} "
                    f"({record['elapsed_seconds']:.2f}s, "
                    f"retries={retries}, "
                    f"{len(completed)}/{total})",
                    flush=True,
                )

        print(f"Experiment completed: {out}", flush=True)


if __name__ == "__main__":
    main()
