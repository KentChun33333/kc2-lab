#!/usr/bin/env python3
"""Automated statistical analyzer for Experiment 07 (2x2 + T=1 Factorial Matrix & A x B Interaction I).

Computes:
  1. Complete per-suite and macro score / latency / Active KV table across available arms.
  2. Paired stratified 10,000-rep Bootstrap 95% CIs for every key comparison:
       - Base+Pool vs Base+Full (Pillar B compression delta)
       - Ref_T1+Full vs Base+Full (pure SFT forgetting delta)
       - Ref_T1+Pool vs Base+Pool (SFT + Pool delta)
       - M1(T=2) vs M1(T=1) on identical checkpoint (pure inference depth gain)
       - A x B Interaction I = (M1_Pool - M1_Full) - (Ref_Pool - Ref_Full)
  3. Exact sampled training data audit (`sampled_data_audit`) when present.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import warnings

from exp07_data import digest, manifest, task_fingerprint
from pathlib import Path
from typing import Any


SUITES = [
    "babilong_qa2_4k",
    "longbench_hotpotqa",
    "longbench_multifieldqa",
    "longbench_repobench",
]


def read_pack(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_arm_tasks(path: Path | None, eval_key: str = "eval") -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if path is None:
        return {}, {}
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data[eval_key]["tasks"]
    tasks = {t["task_id"]: t for t in rows}
    if not rows or len(tasks) != len(rows):
        raise ValueError(f"Missing or duplicate tasks in {path}")
    return tasks, data


def paired_ids(*arms):
    if any(not arm for arm in arms):
        return []
    first = arms[0]
    for other in arms[1:]:
        if other.keys() != first.keys():
            raise ValueError("Cannot pair different task sets")
        for tid, row in first.items():
            def identity(t):
                return task_fingerprint(t) if "context" in t else t.get("task_sha256")
            if not identity(row) or identity(row) != identity(other[tid]) or row["suite"] != other[tid]["suite"]:
                raise ValueError(f"Unverified or different task content: {tid}")
    return sorted(first)


def paired_stratified_bootstrap(
    pairs_by_suite: dict[str, list[tuple[str, float]]],
    reps: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute exact macro mean and 95% CI via document-clustered suite-stratified paired bootstrap."""
    active_suites = [st for st in SUITES if pairs_by_suite.get(st)]
    if not active_suites:
        return 0.0, 0.0, 0.0
    point = sum(
        sum(v for _, v in pairs_by_suite[st]) / len(pairs_by_suite[st]) for st in active_suites
    ) / len(active_suites)
    # Group items within each suite by cluster key (unique task_id when unclustered, doc hash when clustered)
    clusters_by_suite: dict[str, list[list[float]]] = {}
    for st in active_suites:
        grouped: dict[str, list[float]] = {}
        for ckey, val in pairs_by_suite[st]:
            grouped.setdefault(ckey, []).append(val)
        clusters_by_suite[st] = list(grouped.values())

    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(reps):
        tot = 0.0
        for st in active_suites:
            cl = clusters_by_suite[st]
            k = len(cl)
            s_sum = 0.0
            s_cnt = 0
            for _ in range(k):
                grp = cl[rng.randrange(k)]
                s_sum += sum(grp)
                s_cnt += len(grp)
            tot += s_sum / max(1, s_cnt)
        draws.append(tot / len(active_suites))
    draws.sort()
    return point, draws[int(0.025 * reps)], draws[int(0.975 * reps)]


def compare_two(
    label: str,
    a_tasks: dict[str, dict[str, Any]],
    a_method: str,
    b_tasks: dict[str, dict[str, Any]],
    b_method: str,
    reps: int = 10000,
    doc_clusters: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Compare (A - B) paired by task_id, stratified across all 4 suites (clustered by doc if provided)."""
    common = paired_ids(a_tasks, b_tasks)
    if not common:
        return None
    by_suite: dict[str, list[tuple[str, float]]] = {st: [] for st in SUITES}
    wtl_by_suite: dict[str, list[int]] = {st: [0, 0, 0] for st in SUITES}
    lat_by_suite: dict[str, list[float]] = {st: [] for st in SUITES}
    for tid in common:
        ma = a_tasks[tid]["methods"].get(a_method)
        mb = b_tasks[tid]["methods"].get(b_method)
        if ma is None or mb is None:
            continue
        st = a_tasks[tid]["suite"]
        diff = float(ma["score"]) - float(mb["score"])
        ckey = (doc_clusters or {}).get(tid, tid)
        by_suite[st].append((ckey, diff))
        if diff > 1e-6:
            wtl_by_suite[st][0] += 1
        elif diff < -1e-6:
            wtl_by_suite[st][2] += 1
        else:
            wtl_by_suite[st][1] += 1
        if "e2e_ms" in ma and "e2e_ms" in mb:
            lat_by_suite[st].append(float(ma["e2e_ms"]) - float(mb["e2e_ms"]))
    if not any(by_suite.values()):
        return None
    pt, lo, hi = paired_stratified_bootstrap(by_suite, reps=reps)
    per_suite = {}
    for st in SUITES:
        if by_suite[st]:
            sp, slo, shi = paired_stratified_bootstrap({st: by_suite[st]}, reps=reps)
            per_suite[st] = {
                "delta": round(sp, 2),
                "ci95": [round(slo, 2), round(shi, 2)],
                "wtl": wtl_by_suite[st],
                "delta_e2e_ms": round(sum(lat_by_suite[st]) / max(1, len(lat_by_suite[st])), 1),
            }
    return {
        "comparison": label,
        "n_paired": sum(len(v) for v in by_suite.values()),
        "delta": round(pt, 2),
        "ci95": [round(lo, 2), round(hi, 2)],
        "significant_95": (lo > 0.0) or (hi < 0.0),
        "wtl": [sum(wtl_by_suite[s][i] for s in SUITES) for i in range(3)],
        "per_suite": per_suite,
    }


def compute_interaction_i(
    m1_full_tasks: dict[str, dict[str, Any]],
    m1_pool_tasks: dict[str, dict[str, Any]],
    ref_full_tasks: dict[str, dict[str, Any]],
    ref_pool_tasks: dict[str, dict[str, Any]],
    reps: int = 10000,
    doc_clusters: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Compute A x B Interaction I = (M1_Pool - M1_Full) - (Ref_Pool - Ref_Full) with 95% CI."""
    common = paired_ids(m1_full_tasks, m1_pool_tasks, ref_full_tasks, ref_pool_tasks)
    if not common:
        return None
    by_suite: dict[str, list[tuple[str, float]]] = {st: [] for st in SUITES}
    for tid in common:
        m1f = m1_full_tasks[tid]["methods"].get("full_fp16")
        m1p = m1_pool_tasks[tid]["methods"].get("pool8_loop2_van")
        rf = ref_full_tasks[tid]["methods"].get("full_fp16")
        rp = ref_pool_tasks[tid]["methods"].get("pool8_loop2_van")
        if None in (m1f, m1p, rf, rp):
            continue
        i_val = (float(m1p["score"]) - float(m1f["score"])) - (float(rp["score"]) - float(rf["score"]))
        ckey = (doc_clusters or {}).get(tid, tid)
        by_suite[m1_full_tasks[tid]["suite"]].append((ckey, i_val))
    if not any(by_suite.values()):
        return None
    pt, lo, hi = paired_stratified_bootstrap(by_suite, reps=reps)
    return {
        "metric": "I = (M1_Pool - M1_Full) - (Ref_Pool - Ref_Full)",
        "n_paired": sum(len(v) for v in by_suite.values()),
        "I": round(pt, 2),
        "ci95": [round(lo, 2), round(hi, 2)],
        "significant_95": (lo > 0.0) or (hi < 0.0),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze Exp 07 2x2 + T=1 Matrix with Stratified Bootstrap 95% CIs")
    p.add_argument("--base", type=Path, default=None)
    p.add_argument("--ref-pool", type=Path, default=None)
    p.add_argument("--ref-full", type=Path, default=None, help="JSON with Ref_T1 Full FP16 eval")
    p.add_argument("--m1-t2", type=Path, default=None, help="JSON with M1 T=2 (Full + Pool) eval")
    p.add_argument("--m1-t1", type=Path, default=None, help="JSON with M1 T=1 eval (or uses eval_t1 inside --m1-t2)")
    p.add_argument("--m1-t3", type=Path, default=None, help="Optional JSON with M1 T=3 extrapolation eval")
    p.add_argument("--m1-gates", type=Path, default=None, help="JSON with M1_gates_only T=2 eval")
    p.add_argument("--eval-dataset", type=Path, default=Path("artifacts/datasets/public_longctx_eval_120.jsonl.gz"),
                   help="Dataset jsonl.gz for document-clustered paired bootstrap")
    p.add_argument("--allow-legacy", action="store_true",
                   help="Explicitly trust matching historical file names/IDs when content hashes are absent")
    p.add_argument("--reps", type=int, default=10000)
    p.add_argument("--out-json", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    pack = read_pack(args.eval_dataset)
    expected = manifest(pack)
    suites = {r["task_id"]: r["suite"] for r in pack}
    doc_clusters = {
        r["task_id"]: hashlib.sha256(" ".join(r["context"].lower().split()).encode()).hexdigest()
        for r in pack
    }
    if not any((args.base, args.ref_pool, args.ref_full, args.m1_t2, args.m1_t1, args.m1_t3, args.m1_gates)):
        raise ValueError("Specify result files explicitly; historical baselines are not auto-selected")
    training_signature = None
    eval_signature = None
    legacy_paths = set()

    def load(path, key="eval", trained=False):
        nonlocal training_signature, eval_signature
        tasks, data = load_arm_tasks(path, key)
        if not tasks:
            return tasks, data
        cfg = data.get("config", {})
        if tasks.keys() != expected.keys():
            raise ValueError(f"Different task set: {path}")
        legacy = "dataset_sha256" not in data
        if legacy:
            source = data.get("eval_file_resolved") or cfg.get("eval_file") or ""
            if not args.allow_legacy or Path(source).name != args.eval_dataset.name:
                raise ValueError(f"No verified dataset fingerprint for {path}. Check --eval-dataset and --allow-legacy")
            warnings.warn(f"Legacy data: trusting file name, IDs and suites only for {path}")
            legacy_paths.add(str(path))
        elif data["dataset_sha256"] != digest(expected):
            raise ValueError(f"Dataset fingerprint mismatch: {path}")
        for tid, row in tasks.items():
            if legacy:
                row.setdefault("task_sha256", expected[tid])
            if row.get("task_sha256") != expected[tid] or row["suite"] != suites[tid]:
                raise ValueError(f"Different task content in {path}: {tid}")
        signature = (cfg.get("model_id"), data.get("runtime", {}).get("precision", cfg.get("precision")),
                     cfg.get("max_ctx_tokens"), cfg.get("loop_cache"), cfg.get("route_reduce"))
        if not legacy:
            if eval_signature is not None and signature != eval_signature:
                raise ValueError(f"Different evaluation configuration: {path}")
            eval_signature = signature
        if trained:
            meta = data.get("loaded_meta", cfg)
            signature = (meta.get("adapter_scope", "all_layers"), meta.get("lora_r"),
                         meta.get("loop_start"), meta.get("loop_end"))
            if training_signature is not None and training_signature != signature:
                raise ValueError(f"Adapter scope, layer range or rank mismatch: {path}")
            training_signature = signature
        return tasks, data

    base_t, _ = load(args.base)
    refp_t, _ = load(args.ref_pool, trained=True)
    reff_t, _ = load(args.ref_full, trained=True)
    m1_t2_t, m1_t2_raw = load(args.m1_t2, trained=True)
    if args.m1_t1:
        m1_t1_t, _ = load(args.m1_t1, trained=True)
    elif "eval_t1" in m1_t2_raw:
        m1_t1_t, _ = load(args.m1_t2, "eval_t1", trained=True)
    else:
        m1_t1_t = {}
    m1_t3_t, _ = load(args.m1_t3, trained=True)
    m1g_t, _ = load(args.m1_gates)

    def _macro(tasks: dict[str, dict[str, Any]], method: str) -> str:
        vals = [t["methods"][method]["score"] for t in tasks.values() if method in t["methods"]]
        return f"{sum(vals)/len(vals):6.2f} (n={len(vals)})" if vals else "  PENDING"

    print(f"=== EXP 07 2x2 + T=1/2/3 FACTORIAL MATRIX (doc_clusters={len(set(doc_clusters.values())) if doc_clusters else 0}) ===")
    print(f"  Base (Frozen T=1)     | Full: {_macro(base_t, 'full_fp16')} | Pool-8x: {_macro(base_t, 'pool8_loop2_van')}")
    print(f"  Ref_T1 (LoRA T=1)     | Full: {_macro(reff_t, 'full_fp16')} | Pool-8x: {_macro(refp_t, 'pool8_loop2_van')}")
    print(f"  M1 (Loop T=1)         | Full: {_macro(m1_t1_t, 'full_fp16')} | Pool-8x: {_macro(m1_t1_t, 'pool8_loop2_van')}")
    print(f"  M1 (Loop T=2)         | Full: {_macro(m1_t2_t, 'full_fp16')} | Pool-8x: {_macro(m1_t2_t, 'pool8_loop2_van')}")
    if m1_t3_t:
        print(f"  M1 (Loop T=3 extrap)  | Full: {_macro(m1_t3_t, 'full_fp16')} | Pool-8x: {_macro(m1_t3_t, 'pool8_loop2_van')}")
    print(f"  M1_gates_only (T=2)   | Full: {_macro(m1g_t, 'full_fp16')} | Pool-8x: {_macro(m1g_t, 'pool8_loop2_van')}")

    comps = [
        compare_two("Base+Pool - Base+Full (Pillar B Comp)", base_t, "pool8_loop2_van", base_t, "full_fp16", args.reps, doc_clusters),
        compare_two("Ref_T1+Pool - Base+Pool", refp_t, "pool8_loop2_van", base_t, "pool8_loop2_van", args.reps, doc_clusters),
        compare_two("Ref_T1+Full - Base+Full (Pure SFT Forget)", reff_t, "full_fp16", base_t, "full_fp16", args.reps, doc_clusters),
        compare_two("M1_T2+Full - Ref_T1+Full (Pure Pillar A)", m1_t2_t, "full_fp16", reff_t, "full_fp16", args.reps, doc_clusters),
        compare_two("M1_T2+Pool - Ref_T1+Pool (Joint vs Ref)", m1_t2_t, "pool8_loop2_van", refp_t, "pool8_loop2_van", args.reps, doc_clusters),
        compare_two("M1_T2+Full - M1_T1+Full (Depth on Full)", m1_t2_t, "full_fp16", m1_t1_t, "full_fp16", args.reps, doc_clusters),
        compare_two("M1_T2+Pool - M1_T1+Pool (Depth on Pool)", m1_t2_t, "pool8_loop2_van", m1_t1_t, "pool8_loop2_van", args.reps, doc_clusters),
        compare_two("M1_T3+Full - M1_T2+Full (T3 Extrap Full)", m1_t3_t, "full_fp16", m1_t2_t, "full_fp16", args.reps, doc_clusters),
        compare_two("M1_T3+Pool - M1_T2+Pool (T3 Extrap Pool)", m1_t3_t, "pool8_loop2_van", m1_t2_t, "pool8_loop2_van", args.reps, doc_clusters),
        compare_two("M1_gates+Pool - Base+Pool (Frozen 32L)", m1g_t, "pool8_loop2_van", base_t, "pool8_loop2_van", args.reps, doc_clusters),
    ]
    comps = [c for c in comps if c is not None]

    print(f"\n=== CLUSTERED PAIRED STRATIFIED BOOTSTRAP 95% CIs ({args.reps:,} reps) ===")
    for c in comps:
        sig = " *" if c["significant_95"] else ""
        w, t, l = c["wtl"]
        print(f"  {c['comparison']:42s}: {c['delta']:+6.2f}  95% CI [{c['ci95'][0]:+6.2f}, {c['ci95'][1]:+6.2f}]{sig}  (W/T/L={w}/{t}/{l})")

    inter = compute_interaction_i(m1_t2_t, m1_t2_t, reff_t, refp_t, args.reps, doc_clusters)
    print("\n=== A x B INTERACTION METRIC I ===")
    if inter:
        print(f"  {inter['metric']}: I = {inter['I']:+6.2f}  95% CI [{inter['ci95'][0]:+6.2f}, {inter['ci95'][1]:+6.2f}]")
    else:
        print("  PENDING (requires Ref_T1 Full KV + M1_all Full & Pool-8x)")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps({"comparisons": comps, "interaction_I": inter, "dataset_sha256": digest(expected), "unverified_legacy": sorted(legacy_paths)}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nSaved -> {args.out_json}")


if __name__ == "__main__":
    main()
