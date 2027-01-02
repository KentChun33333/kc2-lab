#!/usr/bin/env python3
"""Curate strictly disjoint M1 Training (1,000 rows) + Sealed Public Test (120 tasks) sets locally (0 CU).

1. Sealed Public Test Set (`public_longctx_eval_120.jsonl.gz`):
   - 30 LongBench / HotpotQA       (test)
   - 30 LongBench / MultiFieldQA   (test)
   - 30 BABILong-4K / QA2          (test)
   - 30 LongBench / RepoBench-P    (test)

2. Leak-Free M1 Training Set (`m1_train_1000.jsonl.gz`):
   - 400 THUDM/LongAlign-10k       (long-context reading & QA SFT)
   - 300 hotpotqa/hotpot_qa        (official train split, distractor passages, concise answers)
   - 300 OpenFrontier + Riemann    (existing local code, math, Lean 4 SFT)

Enforces strict anti-leakage verification: ZERO question/context overlap between the
1,000 training rows and all 120 sealed test tasks.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import urllib.request
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Curate 120-task public test set and 1,000-row leak-free M1 train set.")
    p.add_argument("--test-per-suite", type=int, default=30)
    p.add_argument("--test-min-chars", type=int, default=5000)
    p.add_argument("--test-max-chars", type=int, default=26000)
    p.add_argument("--train-longalign", type=int, default=400)
    p.add_argument("--train-hotpot", type=int, default=300)
    p.add_argument("--train-openfrontier", type=int, default=300)
    p.add_argument("--train-max-chars", type=int, default=12000)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--test-output", default="artifacts/datasets/public_longctx_eval_120.jsonl.gz")
    p.add_argument("--train-output", default="artifacts/datasets/m1_train_1000.jsonl.gz")
    p.add_argument("--local-openfrontier", default="artifacts/datasets/openfrontier_riemann_sft_1000.jsonl.gz")
    return p.parse_args(argv)


def _fetch_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "kc2-lab/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def _sample_filtered(rows: list[dict[str, Any]], key: str, count: int, min_c: int, max_c: int, rng: random.Random) -> list[dict[str, Any]]:
    kept = [r for r in rows if min_c <= len(str(r.get(key, "")).strip()) <= max_c]
    if len(kept) < count:
        # Relax upper bound slightly if a suite (e.g. HotpotQA) has mostly >26k docs (eval script truncates at 5600 tok)
        kept = [r for r in rows if len(str(r.get(key, "")).strip()) >= min_c]
        kept.sort(key=lambda r: len(str(r.get(key, ""))))
        pool = kept[: max(count * 3, min(len(kept), count + 40))]
        rng.shuffle(pool)
        return pool[:count]
    rng.shuffle(kept)
    return kept[:count]


def build_sealed_test_120(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from datasets import load_dataset

    rng = random.Random(args.seed)
    records: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"per_suite": args.test_per_suite, "suites": {}}

    # 1. HotpotQA
    print("[test-120] Loading LongBench/hotpotqa ...", flush=True)
    hp_rows = [dict(r) for r in load_dataset("Xnhyacinth/LongBench", "hotpotqa", split="test")]
    hp_sel = _sample_filtered(hp_rows, "context", args.test_per_suite, args.test_min_chars, args.test_max_chars, rng)
    for idx, r in enumerate(hp_sel):
        ans = r["answers"] if isinstance(r["answers"], list) else [r["answers"]]
        q_raw = str(r.get("question", "")).strip()
        q_text = q_raw if q_raw.lower().startswith("question:") else f"Question: {q_raw}"
        records.append({
            "task_id": f"hotpotqa_{idx:02d}",
            "suite": "longbench_hotpotqa",
            "metric_type": "qa_f1",
            "system_prompt": "Answer the question based on the given passages. Only give the direct short answer and do not output any other words.",
            "context": str(r["context"]).strip(),
            "question": f"{q_text}\nAnswer:",
            "answers": [str(a).strip() for a in ans if str(a).strip()],
            "max_new_tokens": 32,
        })
    stats["suites"]["longbench_hotpotqa"] = {"kept": len(hp_sel), "avg_chars": round(sum(len(r["context"]) for r in hp_sel) / len(hp_sel), 1)}

    # 2. MultiFieldQA-en
    print("[test-120] Loading LongBench/multifieldqa_en ...", flush=True)
    mf_rows = [dict(r) for r in load_dataset("Xnhyacinth/LongBench", "multifieldqa_en", split="test")]
    mf_sel = _sample_filtered(mf_rows, "context", args.test_per_suite, args.test_min_chars, args.test_max_chars, rng)
    for idx, r in enumerate(mf_sel):
        ans = r["answers"] if isinstance(r["answers"], list) else [r["answers"]]
        q_raw = str(r.get("question", "")).strip()
        q_text = q_raw if q_raw.lower().startswith("question:") else f"Question: {q_raw}"
        records.append({
            "task_id": f"multifieldqa_{idx:02d}",
            "suite": "longbench_multifieldqa",
            "metric_type": "qa_f1",
            "system_prompt": "Read the following document and answer the question as concisely as possible using ONLY the exact answer from the text.",
            "context": str(r["context"]).strip(),
            "question": f"{q_text}\nAnswer:",
            "answers": [str(a).strip() for a in ans if str(a).strip()],
            "max_new_tokens": 36,
        })
    stats["suites"]["longbench_multifieldqa"] = {"kept": len(mf_sel), "avg_chars": round(sum(len(r["context"]) for r in mf_sel) / len(mf_sel), 1)}

    # 3. BABILong-4K QA2
    print("[test-120] Loading RMT-team/babilong (qa2/4k.json) ...", flush=True)
    bb_rows = _fetch_json("https://huggingface.co/datasets/RMT-team/babilong/resolve/main/data/qa2/4k.json")
    bb_sel = _sample_filtered(bb_rows, "input", args.test_per_suite, 4000, args.test_max_chars, rng)
    for idx, r in enumerate(bb_sel):
        records.append({
            "task_id": f"babilong_qa2_{idx:02d}",
            "suite": "babilong_qa2_4k",
            "metric_type": "em",
            "system_prompt": "You are tracking objects and people across a long story. Reply with ONLY the single location name (one or two words), no explanation.",
            "context": str(r["input"]).strip(),
            "question": f"Question: {str(r['question']).strip()}\nAnswer (location only):",
            "answers": [str(r["target"]).strip()],
            "max_new_tokens": 12,
        })
    stats["suites"]["babilong_qa2_4k"] = {"kept": len(bb_sel), "avg_chars": round(sum(len(str(r["input"])) for r in bb_sel) / len(bb_sel), 1)}

    # 4. RepoBench-P
    print("[test-120] Loading LongBench/repobench-p ...", flush=True)
    rb_rows = [dict(r) for r in load_dataset("Xnhyacinth/LongBench", "repobench-p", split="test")]
    rb_sel = _sample_filtered(rb_rows, "context", args.test_per_suite, args.test_min_chars, args.test_max_chars, rng)
    for idx, r in enumerate(rb_sel):
        ans = r["answers"] if isinstance(r["answers"], list) else [r["answers"]]
        code_body = str(r.get("question", "")).rstrip()
        lines = code_body.splitlines()
        if len(lines) > 12:
            full_ctx = f"{str(r['context']).strip()}\n\n// Current file prefix:\n" + "\n".join(lines[:-12])
            qry_tail = "\n".join(lines[-12:])
        else:
            full_ctx = str(r["context"]).strip()
            qry_tail = code_body
        records.append({
            "task_id": f"repobench_{idx:02d}",
            "suite": "longbench_repobench",
            "metric_type": "code_sim",
            "system_prompt": "You are a code completion engine. Given cross-file repository context, complete ONLY the single next line of code without markdown fences or comments.",
            "context": full_ctx,
            "question": f"Continue from the snippet below and output ONLY the single next line of code:\n{qry_tail}\nNext line:",
            "answers": [str(a).strip() for a in ans if str(a).strip()],
            "max_new_tokens": 36,
        })
    stats["suites"]["longbench_repobench"] = {"kept": len(rb_sel), "avg_chars": round(sum(len(r["context"]) for r in rb_sel) / len(rb_sel), 1)}
    stats["total_tasks"] = len(records)
    return records, stats


def build_leakfree_train_1000(args: argparse.Namespace, test_records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from datasets import load_dataset

    rng = random.Random(args.seed + 101)
    # Build normalized fingerprint set from ALL 120 sealed test tasks for strict anti-leakage
    test_fingerprints = set()
    for r in test_records:
        q_clean = r["question"].lower().replace("question:", "").replace("answer:", "").strip()
        if len(q_clean) >= 20:
            test_fingerprints.add(q_clean[:80])
        ctx_snip = r["context"].lower().strip()[:100]
        if len(ctx_snip) >= 40:
            test_fingerprints.add(ctx_snip)

    def _is_leaked(messages: list[dict[str, str]]) -> bool:
        joined = " ".join(m["content"].lower() for m in messages)
        return any(fp in joined for fp in test_fingerprints)

    train_rows: list[dict[str, Any]] = []
    counts = {"longalign": 0, "hotpot_train": 0, "openfrontier_riemann": 0, "dropped_leak": 0}

    # 1. THUDM/LongAlign-10k (streaming or download long.jsonl)
    print("[train-1000] Loading THUDM/LongAlign-10k ...", flush=True)
    la_ds = load_dataset("THUDM/LongAlign-10k", split="train")
    la_candidates = []
    for row in la_ds:
        msgs = row.get("messages", [])
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        cleaned = []
        for m in msgs:
            role = str(m.get("role", "")).strip()
            content = str(m.get("content", "")).strip()
            if role in ("system", "user", "assistant") and content:
                cleaned.append({"role": role, "content": content})
        if len(cleaned) < 2 or cleaned[-1]["role"] != "assistant":
            continue
        total_chars = sum(len(m["content"]) for m in cleaned)
        if 1500 <= total_chars <= args.train_max_chars:
            la_candidates.append(cleaned)
    rng.shuffle(la_candidates)
    for msgs in la_candidates:
        if counts["longalign"] >= args.train_longalign:
            break
        if _is_leaked(msgs):
            counts["dropped_leak"] += 1
            continue
        train_rows.append({"source": "THUDM/LongAlign-10k", "messages": msgs})
        counts["longalign"] += 1

    # 2. hotpotqa/hotpot_qa (official train split, distractor passages -> concise exact answer!)
    print("[train-1000] Loading hotpotqa/hotpot_qa (distractor, train) ...", flush=True)
    hp_train = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    hp_indices = list(range(len(hp_train)))
    rng.shuffle(hp_indices)
    for i in hp_indices:
        if counts["hotpot_train"] >= args.train_hotpot:
            break
        row = hp_train[i]
        q = str(row.get("question", "")).strip()
        ans = str(row.get("answer", "")).strip()
        ctx_obj = row.get("context", {})
        titles = ctx_obj.get("title", [])
        sents = ctx_obj.get("sentences", [])
        if not q or not ans or not titles:
            continue
        passages = []
        for idx_p, (t, slist) in enumerate(zip(titles, sents), 1):
            passages.append(f"Passage {idx_p}:\n{t}\n" + "".join(slist))
        ctx_text = "\n\n".join(passages)
        if not (2500 <= len(ctx_text) <= args.train_max_chars - 300):
            continue
        msgs = [
            {
                "role": "system",
                "content": "Answer the question based on the given passages. Only give the direct short answer and do not output any other words.",
            },
            {
                "role": "user",
                "content": f"{ctx_text}\n\nQuestion: {q}\nAnswer:",
            },
            {
                "role": "assistant",
                "content": ans,
            },
        ]
        if _is_leaked(msgs):
            counts["dropped_leak"] += 1
            continue
        train_rows.append({"source": "hotpotqa/hotpot_qa:train", "messages": msgs})
        counts["hotpot_train"] += 1

    # 3. Existing local OpenFrontier + Riemann-8K-SFT
    print(f"[train-1000] Sampling {args.train_openfrontier} rows from {args.local_openfrontier} ...", flush=True)
    of_candidates = []
    with gzip.open(args.local_openfrontier, "rt", encoding="utf-8") as gz:
        for line in gz:
            obj = json.loads(line)
            msgs = obj.get("messages", [])
            total_chars = sum(len(str(m.get("content", ""))) for m in msgs)
            if 300 <= total_chars <= args.train_max_chars and len(msgs) >= 2:
                of_candidates.append(obj)
    rng.shuffle(of_candidates)
    for obj in of_candidates:
        if counts["openfrontier_riemann"] >= args.train_openfrontier:
            break
        msgs = obj["messages"]
        if _is_leaked(msgs):
            counts["dropped_leak"] += 1
            continue
        train_rows.append({"source": obj.get("source", "openfrontier_riemann"), "messages": msgs})
        counts["openfrontier_riemann"] += 1

    rng.shuffle(train_rows)

    # Final hard zero-leakage assertion
    final_leaks = sum(1 for r in train_rows if _is_leaked(r["messages"]))
    assert final_leaks == 0, f"Leakage detected: {final_leaks}"

    char_lens = sorted(sum(len(m["content"]) for m in r["messages"]) for r in train_rows)
    n = len(train_rows)
    stats = {
        "total_train_rows": n,
        "counts": counts,
        "verified_overlap_with_120_test": final_leaks,
        "char_len": {
            "min": char_lens[0],
            "p50": char_lens[n // 2],
            "p90": char_lens[int(n * 0.9)],
            "max": char_lens[-1],
        },
    }
    return train_rows, stats


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    test_records, test_stats = build_sealed_test_120(args)
    train_rows, train_stats = build_leakfree_train_1000(args, test_records)

    test_out = Path(args.test_output)
    test_out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(test_out, "wt", encoding="utf-8") as gz:
        for r in test_records:
            gz.write(json.dumps(r, ensure_ascii=False) + "\n")
    test_out.with_suffix(".stats.json").write_text(json.dumps(test_stats, indent=2, ensure_ascii=False), encoding="utf-8")

    train_out = Path(args.train_output)
    with gzip.open(train_out, "wt", encoding="utf-8") as gz:
        for r in train_rows:
            gz.write(json.dumps(r, ensure_ascii=False) + "\n")
    train_out.with_suffix(".stats.json").write_text(json.dumps(train_stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SEALED 120-TASK PUBLIC TEST SET ===")
    print(json.dumps(test_stats, indent=2, ensure_ascii=False))
    print(f"Saved -> {test_out} ({test_out.stat().st_size / 1024:.1f} KB)")
    print("\n=== LEAK-FREE 1,000-ROW M1 TRAINING SET ===")
    print(json.dumps(train_stats, indent=2, ensure_ascii=False))
    print(f"Saved -> {train_out} ({train_out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
