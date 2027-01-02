"""Offline regression checks using a randomly initialized miniature hybrid LM."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

import analyze_exp07_matrix as matrix
import train_eval_occ4b_m1 as m
import two_tier_kv_occ4b_eval as occ


class Hybrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(5)
        torch.set_num_threads(1)
        cfg = Qwen3_5TextConfig(
            hidden_size=32, intermediate_size=64, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, linear_key_head_dim=8,
            linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
            vocab_size=64, num_hidden_layers=32,
        )
        cls.model = m.attach_peft_lora(Qwen3_5ForCausalLM(cfg), 4, 4, adapter_scope="loop_only", precision="bf16")
        cls.w = m.attach_gated_loop_wrapper(cls.model, loop_rank=0)
        cls.model.eval()
        with torch.no_grad():
            cls.w.alpha.fill_(0.25)
            cls.w.beta.fill_(-0.2)
        cls.ids = torch.arange(10).view(1, -1)

    @torch.no_grad()
    def test_cache(self):
        for t in (1, 2, 3):
            self.w.active_num_loops = t
            ref = self.model(input_ids=self.ids, use_cache=False).logits
            for size in (9, 4, 1):
                cache, logits = None, []
                for chunk in self.ids.split(size, dim=1):
                    out = self.model(input_ids=chunk, cache=cache, use_cache=True)
                    cache = out.past_key_values
                    logits.append(out.logits)
                actual = torch.cat(logits, dim=1)
                print(f"T={t} chunk={size} max gap={(actual-ref).abs().max().item():.3g}")
                torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)
                self.assertEqual(len(cache._kc2_passes), t-1)
                for states in cache._kc2_passes:
                    self.assertEqual(states[19].keys.shape[-2], 10)

    @torch.no_grad()
    def test_routing(self):
        lm = self.model.base_model.model
        fi = occ.get_full_attn_indices(lm)
        for t in (1, 2, 3):
            self.w.active_num_loops = t
            cache = occ.chunked_prefill_hybrid(self.model, torch.arange(128).view(1, -1) % 64, 64)
            kv = occ.extract_hybrid_full_kv(cache, fi)
            self.assertEqual(len(kv), 8 + t - 1)
            layout = m.core.compute_layout(128, 32, 32, 32)
            pool, slots = m.core.build_pool_tier1_kv(kv, layout, stride=8)
            seen = []

            def votes(q, k, *args, **kwargs):
                idx = next(i for i, item in enumerate(pool) if item[0] is k)
                seen.append(idx)
                value = torch.full((len(slots),), float(idx+1))
                return value, value * 2

            with patch.object(occ, 'compute_3tok_block_mass', votes):
                v, d, _ = occ.run_hybrid_loop1_route(lm, cache, fi, pool, slots, self.ids, 128)
            self.assertEqual(seen, [1, 2, 3, 4, *range(8, 8+t-1), 5, 6])
            expected = 2 + 3 + 4 + (5 + sum(range(9, 9+t-1))) / t + 6 + 7
            self.assertAlmostEqual(v[0], expected, places=5)
            self.assertAlmostEqual(d[0], 2*expected, places=5)
            spliced = m.core.build_pool_loop2_kv(kv, pool, layout, slots, {0})
            branch = occ.clone_hybrid_cache(cache, fi, spliced)
            self.model(input_ids=self.ids, cache=branch, use_cache=True)
            for (k, _), (src, _) in zip(occ.extract_hybrid_full_kv(branch, fi), spliced):
                self.assertEqual(k.shape[-2], src.shape[-2]+10)
            for k, _ in occ.extract_hybrid_full_kv(cache, fi):
                self.assertEqual(k.shape[-2], 128)
            for a, b in zip(cache._kc2_passes, branch._kc2_passes):
                for attr, val in vars(a[16]).items():
                    if torch.is_tensor(val):
                        self.assertNotEqual(val.data_ptr(), getattr(b[16], attr).data_ptr())


    def test_audit_requires_both_factors(self):
        def audit():
            return m.verify_trainable_tensors(
                self.model, adapter_scope="loop_only", loop_start=16,
                loop_end=20, loop_rank=0, has_wrapper=True,
            )
        self.assertEqual(audit()["lora_pairs"], 16)
        b = next(p for name, p in self.model.named_parameters() if "lora_B" in name)
        try:
            b.requires_grad_(False)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                audit()
        finally:
            b.requires_grad_(True)

    @torch.no_grad()
    def test_full_and_pool(self):
        class Tokenizer:
            eos_token_id = None

            def encode(self, text, **kw):
                return [ord(c) % 64 for c in text]

            def decode(self, tokens, **kw):
                return "ok"

            def convert_tokens_to_ids(self, token):
                return -1

        args = m.parse_args(["--max-ctx-tokens", "384", "--prefill-chunk-size", "128"])
        task = dict(task_id="q", suite="longbench_hotpotqa", context="abc"*150,
                    question="where?", answers=["ok"], metric_type="qa_f1", max_new_tokens=2,
                    system_prompt="Answer briefly")
        self.w.active_num_loops = 2
        result = m.evaluate_occ4b_on_sealed_tasks(self.model, Tokenizer(), [task], True, True, args, "cpu")
        row = result["tasks"][0]
        self.assertTrue(row["truncated"])
        self.assertEqual(row["kv_streams"], 9)
        self.assertEqual(row["task_sha256"], m.task_fingerprint(task))
        self.assertEqual(result["by_truncation"]["truncated"]["count"], 1)
        self.assertLess(row["methods"]["pool8_loop2_van"]["kv_slots_active"], row["kv_slots_full"])

    @torch.no_grad()
    def test_shared_reference(self):
        self.w.active_num_loops = 3
        self.w.cache_mode = "shared"
        try:
            cache = occ.chunked_prefill_hybrid(self.model, self.ids, chunk_size=4)
            self.assertFalse(hasattr(cache, "_kc2_passes"))
            self.assertEqual(cache.layers[19].keys.shape[-2], 10)
        finally:
            self.w.cache_mode = "per_pass"


class Data(unittest.TestCase):
    def test_preset(self):
        with patch.object(Path, "exists", return_value=True):
            for n, stem in [("48", "eval_48"), ("120", "eval_120"), ("200", "final_test_200")]:
                args = m.parse_args(["--eval-preset", n, "--adapter-scope", "loop_only"])
                self.assertEqual(m.resolve_eval_file(args).name, f"public_longctx_{stem}.jsonl.gz")
                self.assertEqual(args.loop_rank, 0)
        with self.assertRaises(ValueError):
            m.resolve_eval_file(m.parse_args(["--eval-preset", "custom"]))

    def test_pack_limit_before_write(self):
        import prepare_independent_test as prep
        from types import SimpleNamespace

        rows = [dict(context="x" * 30001, question="Q", answers=["A"])]
        source = SimpleNamespace(load_dataset=lambda *a, **kw: rows)
        with tempfile.TemporaryDirectory() as td, patch.dict("sys.modules", datasets=source):
            output = Path(td) / "pack.jsonl.gz"
            with patch.object(prep, "collect_exclusions", return_value=(set(), set())):
                with self.assertRaisesRegex(ValueError, "0/1 unique"):
                    prep.main(["--per-suite", "1", "--output", str(output)])
            self.assertFalse(output.exists())

    def test_modes(self):
        scores = [torch.tensor(float(i)) for i in (2, 4, 9)]
        for mode, target in (("first", 2), ("last", 9), ("mean", 5), ("sum", 15)):
            self.assertEqual(occ.reduce_pass_scores(scores, mode).item(), target)

    def test_dataset_identity(self):
        row = dict(task_id="q", suite="longbench_hotpotqa", context="doc", question="Q", answers=["A"])
        with self.assertRaises(ValueError):
            m.manifest([row, row])
        first = {"q": row}
        for other in [dict(row, context="other"), dict(row, answers=["B"]), dict(row, question="Q2")]:
            with self.assertRaises(ValueError):
                matrix.compare_two("bad", first, "a", {"q": other}, "a")
            with self.assertRaises(ValueError):
                matrix.compute_interaction_i(first, first, first, {"q": other})
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tasks.jsonl"
            path.write_text(json.dumps(row))
            result = Path(td) / "result.json"
            task = dict(task_id="q", suite=row["suite"], task_sha256=m.task_fingerprint(row),
                        methods={"full_fp16": {"score": 12.5}, "pool8_loop2_van": {"score": 13.0}})
            payload = dict(dataset_sha256=m.digest(m.manifest([row])), eval={"tasks": [task]})
            args = ["--eval-dataset", str(path), "--base", str(result), "--reps", "100"]
            result.write_text(json.dumps(payload))
            with patch("builtins.print"):
                matrix.main(args)
            task["task_sha256"] = "wrong"
            result.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "Different task content"):
                matrix.main(args)


class DualBlock(unittest.TestCase):
    """Exp 08 regression checks: two disjoint 4-layer micro-loops (L4-7 + L16-19, 2x R4)."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(11)
        torch.set_num_threads(1)
        cls.blocks = [(4, 8), (16, 20)]
        cls.cfg = Qwen3_5TextConfig(
            hidden_size=32, intermediate_size=64, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, linear_key_head_dim=8,
            linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
            vocab_size=64, num_hidden_layers=32,
        )
        cls.base_state = Qwen3_5ForCausalLM(cls.cfg).state_dict()
        base = Qwen3_5ForCausalLM(cls.cfg)
        base.load_state_dict(cls.base_state)
        cls.model = m.attach_peft_lora(
            base, 4, 4, adapter_scope="loop_only", precision="bf16", loop_blocks=cls.blocks
        )
        cls.wrappers = m.attach_gated_loop_wrappers(
            cls.model, blocks=cls.blocks, num_loops=2, loop_rank=0, loop_formula="interp"
        )
        with torch.no_grad():
            cls.wrappers[0].alpha.fill_(0.18)
            cls.wrappers[0].beta.fill_(-0.22)
            cls.wrappers[1].alpha.fill_(0.25)
            cls.wrappers[1].beta.fill_(-0.30)
            for n, p in cls.model.named_parameters():
                if "lora_B" in n:
                    p.normal_(0.0, 0.05)
        cls.model.eval()
        cls.ids = torch.arange(10).view(1, -1)

    @torch.no_grad()
    def test_dual_cache_and_asymmetric_depths(self):
        for depths in ((1, 1), (2, 1), (1, 2), (2, 2), (2, 3)):
            for w, d in zip(self.wrappers, depths):
                w.active_num_loops = d
            ref = self.model(input_ids=self.ids, use_cache=False).logits
            for size in (9, 4, 1):
                cache, logits = None, []
                for chunk in self.ids.split(size, dim=1):
                    out = self.model(input_ids=chunk, cache=cache, use_cache=True)
                    cache = out.past_key_values
                    logits.append(out.logits)
                actual = torch.cat(logits, dim=1)
                print(f"Dual T={depths} chunk={size} max gap={(actual-ref).abs().max().item():.3g}")
                torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)
                expected_streams = 8 + (depths[0] - 1) + (depths[1] - 1)
                fi = occ.get_full_attn_indices(self.model.base_model.model)
                self.assertEqual(len(occ.extract_hybrid_full_kv(cache, fi)), expected_streams)

    @torch.no_grad()
    def test_dual_routing_mean_both_blocks(self):
        lm = self.model.base_model.model
        fi = occ.get_full_attn_indices(lm)
        for w in self.wrappers:
            w.active_num_loops = 2
        cache = occ.chunked_prefill_hybrid(self.model, torch.arange(128).view(1, -1) % 64, 64)
        kv = occ.extract_hybrid_full_kv(cache, fi)
        self.assertEqual(len(kv), 10)  # 8 base + L7.p2 + L19.p2
        layout = m.core.compute_layout(128, 32, 32, 32)
        pool, slots = m.core.build_pool_tier1_kv(kv, layout, stride=8)
        seen = []

        def votes(q, k, *args, **kwargs):
            idx = next(i for i, item in enumerate(pool) if item[0] is k)
            seen.append(idx)
            value = torch.full((len(slots),), float(idx + 1))
            return value, value * 2

        with patch.object(occ, "compute_3tok_block_mass", votes):
            v, d, _ = occ.run_hybrid_loop1_route(lm, cache, fi, pool, slots, self.ids, 128)
        # L7 sees idx 1 & 8; L11 sees 2; L15 sees 3; L19 sees 4 & 9; L23 sees 5; L27 sees 6
        self.assertEqual(seen, [1, 8, 2, 3, 4, 9, 5, 6])
        expected = (2 + 9) / 2 + 3 + 4 + (5 + 10) / 2 + 6 + 7
        self.assertAlmostEqual(v[0], expected, places=5)
        self.assertAlmostEqual(d[0], 2 * expected, places=5)

    def test_dual_audit_and_save_load_roundtrip(self):
        audit = m.verify_trainable_tensors(
            self.model, adapter_scope="loop_only", loop_rank=0, has_wrapper=True, loop_blocks=self.blocks
        )
        self.assertEqual(audit["layers_touched"], [4, 5, 6, 7, 16, 17, 18, 19])
        self.assertEqual(audit["lora_pairs"], 32)
        self.assertEqual(audit["gate_params"], 4)
        self.assertEqual(audit["extra_loop_params"], 0)

        args = m.parse_args([
            "--mode", "train_eval_m1", "--adapter-scope", "loop_only",
            "--loop-blocks", "4:8,16:20", "--lora-r", "4", "--loop-rank", "0",
        ])
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt_dual"
            m.save_m1_checkpoint(ckpt, self.model, self.wrappers, args)
            for depths in ([2, 2], [2, 1], [1, 2], [1, 1]):
                for w, d in zip(self.wrappers, depths):
                    w.active_num_loops = d
                with torch.no_grad():
                    ref = self.model(input_ids=self.ids, use_cache=False).logits
                fresh = Qwen3_5ForCausalLM(self.cfg)
                fresh.load_state_dict(self.base_state)
                reloaded, rw, meta = m.load_m1_checkpoint(ckpt, fresh, eval_block_loops=depths)
                self.assertEqual(meta["loop_blocks"], [[4, 8], [16, 20]])
                self.assertEqual(len(rw), 2)
                reloaded.eval()
                with torch.no_grad():
                    got = reloaded(input_ids=self.ids, use_cache=False).logits
                torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
