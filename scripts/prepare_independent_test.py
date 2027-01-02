#!/usr/bin/env python3
"""Curate a strictly independent 200-task Final Test Set (50 per suite, 0 CU).

Enforces strict document-level AND question-level deduplication against ALL prior sets:
  - `artifacts/datasets/m1_train_1000.jsonl.gz`       (training set)
  - `artifacts/datasets/public_longctx_eval_48.jsonl.gz`  (Development Set)
  - `artifacts/datasets/public_longctx_eval_120.jsonl.gz` (Historical Benchmark)

Checks document fingerprints and non-template questions. BABILong reuses question templates.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import urllib.request
from pathlib import Path
from typing import Any


def _fetch_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "kc2-lab/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def _norm_q(q: str) -> str:
    s = q.lower()
    for prefix in ("question:", "answer:", "answer (location only):", "next line:"):
        s = s.replace(prefix, "")
    return " ".join(s.split()).strip()


def _doc_keys(ctx: str) -> set[str]:
    """Extract multiple fingerprints (full normalized + middle slice + tail slice) to block shared documents."""
    s = " ".join(ctx.lower().split()).strip()
    keys = {s}
    if len(s) >= 240:
        mid = len(s) // 2
        keys.add(s[mid - 100 : mid + 100])
        keys.add(s[-200:])
    return keys


def collect_exclusions(paths: list[Path]) -> tuple[set[str], set[str]]:
    excl_docs: set[str] = set()
    excl_qs: set[str] = set()
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(p)
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if "context" in r:
                    excl_docs.update(_doc_keys(str(r["context"])))
                if "question" in r:
                    nq = _norm_q(str(r["question"]))
                    if len(nq) >= 12:
                        excl_qs.add(nq)
                if "messages" in r:
                    joined = " ".join(str(m.get("content", "")) for m in r["messages"])
                    excl_docs.update(_doc_keys(joined))
    return excl_docs, excl_qs


def is_excluded(ctx: str, q: str, excl_docs: set[str], excl_qs: set[str]) -> bool:
    if _doc_keys(ctx) & excl_docs:
        return True
    nq = _norm_q(q)
    if len(nq) >= 12 and nq in excl_qs:
        return True
    return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build strictly independent 200-task Final Test Set (0 overlap with train/48/120).")
    p.add_argument("--per-suite", type=int, default=50)
    p.add_argument("--min-chars", type=int, default=4000)
    p.add_argument("--max-chars", type=int, default=30000)
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--output", default="artifacts/datasets/public_longctx_final_test_200.jsonl.gz")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    from datasets import load_dataset

    args = parse_args(argv)
    rng = random.Random(args.seed)
    excl_paths = [
        Path("artifacts/datasets/m1_train_1000.jsonl.gz"),
        Path("artifacts/datasets/public_longctx_eval_48.jsonl.gz"),
        Path("artifacts/datasets/public_longctx_eval_120.jsonl.gz"),
    ]
    excl_docs, excl_qs = collect_exclusions(excl_paths)
    print(f"[final-200] Loaded exclusion fingerprints: docs={len(excl_docs):,}, questions={len(excl_qs):,}", flush=True)

    records: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"per_suite_target": args.per_suite, "suites": {}}

    def _pick(candidates: list[dict[str, Any]], suite_name: str, limit: int, dedup_question_only: bool = True) -> list[dict[str, Any]]:
        rng.shuffle(candidates)
        kept: list[dict[str, Any]] = []
        seen_d: set[str] = set()
        seen_q: set[str] = set()
        for item in candidates:
            if len(kept) >= limit:
                break
            ctx, q = item["context"], item["question"]
            if not args.min_chars <= len(ctx) <= args.max_chars:
                continue
            if _doc_keys(ctx) & excl_docs:
                continue
            nq = _norm_q(q)
            if dedup_question_only and len(nq) >= 12 and nq in excl_qs:
                continue
            dks = _doc_keys(ctx)
            if (dks & seen_d) or (dedup_question_only and len(nq) >= 12 and nq in seen_q):
                continue
            seen_d.update(dks)
            if dedup_question_only and len(nq) >= 12:
                seen_q.add(nq)
            kept.append(item)
        if len(kept) != limit:
            raise ValueError(f"{suite_name}: only {len(kept)}/{limit} unique examples fit "
                             f"[{args.min_chars}, {args.max_chars}] chars. No output written.")
        stats["suites"][suite_name] = {
            "kept": len(kept),
            "avg_chars": round(sum(len(r["context"]) for r in kept) / max(1, len(kept)), 1),
        }
        return kept

    # 1. HotpotQA
    print("[final-200] Loading LongBench/hotpotqa ...", flush=True)
    hp_cands = []
    for r in load_dataset("Xnhyacinth/LongBench", "hotpotqa", split="test"):
        ctx = str(r["context"]).strip()
        if len(ctx) < args.min_chars:
            continue
        ans = r["answers"] if isinstance(r["answers"], list) else [r["answers"]]
        q_raw = str(r.get("question", "")).strip()
        q_text = q_raw if q_raw.lower().startswith("question:") else f"Question: {q_raw}"
        hp_cands.append({
            "suite": "longbench_hotpotqa",
            "metric_type": "qa_f1",
            "system_prompt": "Answer the question based on the given passages. Only give the direct short answer and do not output any other words.",
            "context": ctx,
            "question": f"{q_text}\nAnswer:",
            "answers": [str(a).strip() for a in ans if str(a).strip()],
            "max_new_tokens": 32,
        })
    for idx, item in enumerate(_pick(hp_cands, "longbench_hotpotqa", args.per_suite)):
        item["task_id"] = f"final_hotpotqa_{idx:02d}"
        records.append(item)

    # 2. MultiFieldQA-en
    print("[final-200] Loading LongBench/multifieldqa_en ...", flush=True)
    mf_cands = []
    for r in load_dataset("Xnhyacinth/LongBench", "multifieldqa_en", split="test"):
        ctx = str(r["context"]).strip()
        if len(ctx) < args.min_chars:
            continue
        ans = r["answers"] if isinstance(r["answers"], list) else [r["answers"]]
        q_raw = str(r.get("question", "")).strip()
        q_text = q_raw if q_raw.lower().startswith("question:") else f"Question: {q_raw}"
        mf_cands.append({
            "suite": "longbench_multifieldqa",
            "metric_type": "qa_f1",
            "system_prompt": "Read the following document and answer the question as concisely as possible using ONLY the exact answer from the text.",
            "context": ctx,
            "question": f"{q_text}\nAnswer:",
            "answers": [str(a).strip() for a in ans if str(a).strip()],
            "max_new_tokens": 36,
        })
    for idx, item in enumerate(_pick(mf_cands, "longbench_multifieldqa", args.per_suite)):
        item["task_id"] = f"final_multifieldqa_{idx:02d}"
        records.append(item)

    # 3. BABILong-4K QA2
    print("[final-200] Loading RMT-team/babilong (qa2/4k.json) ...", flush=True)
    bb_cands = []
    for r in _fetch_json("https://huggingface.co/datasets/RMT-team/babilong/resolve/main/data/qa2/4k.json"):
        ctx = str(r["input"]).strip()
        if len(ctx) < args.min_chars:
            continue
        bb_cands.append({
            "suite": "babilong_qa2_4k",
            "metric_type": "em",
            "system_prompt": "You are tracking objects and people across a long story. Reply with ONLY the single location name (one or two words), no explanation.",
            "context": ctx,
            "question": f"Question: {str(r['question']).strip()}\nAnswer (location only):",
            "answers": [str(r["target"]).strip()],
            "max_new_tokens": 12,
        })
    for idx, item in enumerate(_pick(bb_cands, "babilong_qa2_4k", args.per_suite, dedup_question_only=False)):
        item["task_id"] = f"final_babilong_qa2_{idx:02d}"
        records.append(item)

    # 4. RepoBench-P
    print("[final-200] Loading LongBench/repobench-p ...", flush=True)
    rb_cands = []
    for r in load_dataset("Xnhyacinth/LongBench", "repobench-p", split="test"):
        ctx_raw = str(r["context"]).strip()
        if len(ctx_raw) < args.min_chars:
            continue
        ans = r["answers"] if isinstance(r["answers"], list) else [r["answers"]]
        code_body = str(r.get("question", "")).rstrip()
        lines = code_body.splitlines()
        if len(lines) > 12:
            full_ctx = f"{ctx_raw}\n\n// Current file prefix:\n" + "\n".join(lines[:-12])
            qry_tail = "\n".join(lines[-12:])
        else:
            full_ctx = ctx_raw
            qry_tail = code_body
        rb_cands.append({
            "suite": "longbench_repobench",
            "metric_type": "code_sim",
            "system_prompt": "You are a code completion engine. Given cross-file repository context, complete ONLY the single next line of code without markdown fences or comments.",
            "context": full_ctx,
            "question": f"Continue from the snippet below and output ONLY the single next line of code:\n{qry_tail}\nNext line:",
            "answers": [str(a).strip() for a in ans if str(a).strip()],
            "max_new_tokens": 36,
        })
    for idx, item in enumerate(_pick(rb_cands, "longbench_repobench", args.per_suite)):
        item["task_id"] = f"final_repobench_{idx:02d}"
        records.append(item)

    # Hard zero-overlap verification against ALL three prior packs
    for r in records:
        assert not (_doc_keys(r["context"]) & excl_docs), f"Document overlap detected in {r['task_id']}"
        if r["suite"] != "babilong_qa2_4k":
            nq = _norm_q(r["question"])
            assert not (len(nq) >= 12 and nq in excl_qs), f"Question overlap detected in {r['task_id']}"

    stats["max_chars"] = args.max_chars
    stats["min_chars"] = args.min_chars
    stats["total_tasks"] = len(records)
    stats["verified_zero_overlap_with"] = [str(p) for p in excl_paths]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        for r in records:
            gz.write(json.dumps(r, ensure_ascii=False) + "\n")
    out_path.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== INDEPENDENT FINAL TEST SET CURATED (0 OVERLAP) ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"Saved -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
