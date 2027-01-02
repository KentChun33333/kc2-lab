"""Shared experiment identity. IDs such as hotpotqa_00 are local to a pack."""
import hashlib
import json


def digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def task_fingerprint(task):
    fields = ("suite", "system_prompt", "context", "question", "answers", "metric_type", "max_new_tokens")
    return digest({key: task.get(key) for key in fields})


def manifest(tasks):
    result = {}
    for task in tasks:
        tid = task["task_id"]
        if tid in result:
            raise ValueError(f"Duplicate task ID: {tid}")
        result[tid] = task_fingerprint(task)
    if not result:
        raise ValueError("Empty evaluation pack")
    return result
