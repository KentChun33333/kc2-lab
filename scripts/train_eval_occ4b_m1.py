#!/usr/bin/env python3
"""Experiment 07 (M1): Joint OCC-4B (Qwen3.5 Hybrid 3:1) + Gated Loop-LoRA + Pool-8x Two-Tier KV.

Unbiased 3-way experimental protocol on 120 sealed public tasks (`LongBench x3 + BABILong-4K`):
  1. `base`    : Frozen occ-ai/OCC-4B (Full FP16 + Pool-8x 3-Token Loop-2)
  2. `ref_t1`  : Standard LoRA (T=1, no loop) trained on leak-free LongAlign + HotpotQA + OpenFrontier/Riemann
  3. `m1_loop` : Gated Loop-LoRA (T=2, alpha/beta U-Net skip on middle Hybrid stage layers[16:20])
                 with CacheSafeGatedLoopTailWrapper so T=2 refinement works seamlessly with
                 Pool-8x Two-Tier KV inference without mutating hybrid cache states twice!

Modular `--mode` allows phased execution & safe checkpointing on free Colab T4 (0 CU):
  --unit-test             : Local CPU verification of zero-init identity, gradients, and cache safety
  --mode eval_base        : Evaluate frozen OCC-4B on 120 sealed tasks (Full + Pool-8x Loop-2)
  --mode train_eval_ref   : Train Standard LoRA (Ref_T1) & evaluate on 120 sealed tasks (Pool-8x Loop-2)
  --mode train_eval_m1    : Train Gated Loop-LoRA (M1) & evaluate on 120 sealed tasks (Full + Pool-8x Loop-2)
"""

from __future__ import annotations

import argparse
import copy
import gc
import gzip
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

import two_tier_kv_eval as core
import two_tier_kv_public_eval as pub
import two_tier_kv_occ4b_eval as occ
import device_runtime as rt
from exp07_data import digest, manifest, task_fingerprint


# ---------------------------------------------------------------------------
# 1. Cache-Safe Gated Loop-LoRA Wrapper for Hybrid Linear+Full Attention
# ---------------------------------------------------------------------------

def _snapshot_cache_slice(cache: Any, layer_indices: list[int]) -> dict[int, Any]:
    """Deep-clone ONLY the specified cache layers (e.g. 4 middle layers) before Pass 1."""
    snap: dict[int, Any] = {}
    if cache is None or not hasattr(cache, "layers"):
        return snap
    for li in layer_indices:
        if li < len(cache.layers):
            snap[li] = occ.clone_cache_layer(cache.layers[li])
    return snap


class CacheSafeGatedLoopTailWrapper(nn.Module):
    """Reuse block weights while keeping recurrent histories local to each request.

    In per_pass mode each extra pass owns its linear states and attention KV.
    Shared mode reproduces the historical pre-pass snapshot approximation.
    """

    def __init__(
        self,
        layers: nn.ModuleList,
        start_idx: int,
        end_idx: int,
        hidden_size: int,
        num_loops: int = 2,
        loop_rank: int = 16,
        loop_formula: str = "interp",
    ) -> None:
        super().__init__()
        self._block_ref: list[nn.Module] = [layers[i] for i in range(start_idx, end_idx)]
        self.tail_layer = self._block_ref[-1]
        self.block_key = (start_idx, end_idx)
        self.layer_indices = list(range(start_idx, end_idx))
        self.num_loops = num_loops
        self.active_num_loops = num_loops
        self.loop_rank = loop_rank
        self.cache_mode = "per_pass"
        self.loop_formula = loop_formula
        self.scale = (1.0 / math.sqrt(loop_rank)) if loop_rank > 0 else 1.0

        self.alpha = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.beta = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        if loop_rank > 0:
            self.loop_down = nn.Linear(hidden_size, loop_rank, bias=False, dtype=torch.float32)
            self.loop_up = nn.Linear(loop_rank, hidden_size, bias=False, dtype=torch.float32)
            nn.init.normal_(self.loop_down.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.loop_up.weight)
        else:
            self.loop_down = None
            self.loop_up = None

        self._entry_hidden: torch.Tensor | None = None
        self._entry_linear_mask: Any = None
        self._shared_snapshot: dict[int, Any] = {}
        self._in_loop_pass = False

        # Capture block entry hidden_states, linear_attn mask, and (during inference) pre-pass-1 cache snapshot
        def _entry_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if self._in_loop_pass:
                return
            h = kwargs.get("hidden_states", args[0] if args else None)
            self._entry_hidden = h
            self._entry_linear_mask = kwargs.get("attention_mask", None)
            c = kwargs.get("cache", kwargs.get("past_key_values", None))
            if c is None or self.cache_mode == "shared":
                self._shared_snapshot = (
                    _snapshot_cache_slice(c, self.layer_indices)
                    if c is not None and self.active_num_loops > 1 else {}
                )
                return
            # Initialize per-block before pass 1 changes the cache, supporting 1 or multiple disjoint blocks.
            if not hasattr(c, "_kc2_passes"):
                c._kc2_passes = []
            if not hasattr(c, "_kc2_block_depths"):
                c._kc2_block_depths = {}
            extra_needed = self.active_num_loops - 1
            if self.block_key not in c._kc2_block_depths:
                c._kc2_block_depths[self.block_key] = self.active_num_loops
                while len(c._kc2_passes) < extra_needed:
                    c._kc2_passes.append({})
                for pass_idx in range(extra_needed):
                    c._kc2_passes[pass_idx].update(_snapshot_cache_slice(c, self.layer_indices))
            elif c._kc2_block_depths[self.block_key] != self.active_num_loops:
                raise ValueError("Changing loop depth requires a fresh prefill")

        self._entry_hook_handle = self._block_ref[0].register_forward_pre_hook(_entry_pre_hook, with_kwargs=True)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            modules = self.__dict__.get("_modules", {})
            if "tail_layer" in modules:
                return getattr(modules["tail_layer"], name)
            raise

    def clear_transient_state(self) -> None:
        """Release cached forward-pass references AFTER backward() finishes (safe for gradient checkpointing)."""
        self._entry_hidden = None
        self._entry_linear_mask = None
        self._shared_snapshot = {}

    def _run_layer(self, layer: nn.Module, h: torch.Tensor, kwargs: dict[str, Any]) -> torch.Tensor:
        out = layer(h, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        # Pass 1: run tail layer normally (updates real cache ONCE if present)
        tail_out = self.tail_layer(hidden_states, *args, **kwargs)
        if self._in_loop_pass or self.active_num_loops <= 1 or self._entry_hidden is None:
            return tail_out

        is_tuple = isinstance(tail_out, tuple)
        h_1 = tail_out[0] if is_tuple else tail_out
        h_in = self._entry_hidden
        orig_dtype = h_1.dtype

        # Each extra pass updates only its own cache layers.
        loop_kwargs = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        cache_key = "cache" if "cache" in loop_kwargs else ("past_key_values" if "past_key_values" in loop_kwargs else None)
        real_cache = loop_kwargs.get(cache_key) if cache_key else None

        beta_g = torch.tanh(self.beta).to(orig_dtype)
        alpha_g = torch.tanh(self.alpha).to(orig_dtype)

        use_inner_ckpt = self.training and torch.is_grad_enabled() and real_cache is None

        h_cur = h_1
        self._in_loop_pass = True
        try:
            for pass_idx in range(self.active_num_loops - 1):
                loop_in = h_cur + beta_g * h_in
                h_loop = loop_in
                if cache_key and real_cache is not None:
                    view = copy.copy(real_cache)
                    view.layers = list(real_cache.layers)
                    if self.cache_mode == "per_pass":
                        states = {li: real_cache._kc2_passes[pass_idx][li] for li in self.layer_indices}
                    else:
                        states = {i: occ.clone_cache_layer(v) for i, v in self._shared_snapshot.items()}
                    for li, state in states.items():
                        view.layers[li] = state
                    loop_kwargs[cache_key] = view
                # Run all layers in block[start:end] (note: tail_layer is called directly, avoiding recursion)
                # Hybrid safety: linear_attention layers expect linear_attn mask (2D/None), never 4D full_attn mask!
                for lyr in self._block_ref:
                    if hasattr(lyr, "linear_attn"):
                        lyr_kwargs = dict(loop_kwargs)
                        lyr_kwargs["attention_mask"] = self._entry_linear_mask
                    else:
                        lyr_kwargs = loop_kwargs
                    if use_inner_ckpt:
                        h_loop = torch.utils.checkpoint.checkpoint(
                            lambda _h, _l=lyr, _kw=lyr_kwargs: self._run_layer(_l, _h, _kw),
                            h_loop,
                            use_reentrant=False,
                        )
                    else:
                        h_loop = self._run_layer(lyr, h_loop, lyr_kwargs)
                if self.loop_down is not None and self.loop_up is not None:
                    delta_in = loop_in if self.loop_formula == "interp" else h_loop
                    delta = (self.loop_up(self.loop_down(delta_in.float())) * self.scale).to(orig_dtype)
                    tmp = h_loop + delta
                else:
                    tmp = h_loop
                if self.loop_formula == "interp":
                    # Exact Exp 01-02 interpolation form: h' = h + tanh(alpha) * (F(h + tanh(beta)*h_in) + delta - h)
                    h_cur = h_cur + alpha_g * (tmp - h_cur)
                else:
                    # Legacy additive residual ablation form: h' = h + tanh(alpha) * (F(h + tanh(beta)*h_in) + delta)
                    h_cur = h_cur + alpha_g * tmp
        finally:
            self._in_loop_pass = False
            self._shared_snapshot = {}
            if not self.training:
                self._entry_hidden = None

        if is_tuple:
            return (h_cur,) + tail_out[1:]
        return h_cur

    def gate_telemetry(self) -> dict[str, float]:
        up_norm = float(self.loop_up.weight.detach().float().norm().item()) if self.loop_up is not None else 0.0
        return {
            "tanh_alpha": round(float(torch.tanh(self.alpha).item()), 6),
            "tanh_beta": round(float(torch.tanh(self.beta).item()), 6),
            "loop_up_norm": round(up_norm, 6),
        }


def find_decoder_layers(model: Any) -> nn.ModuleList:
    for path in [
        ("base_model", "model", "model", "layers"),
        ("model", "layers"),
        ("base_model", "model", "layers"),
    ]:
        cur = model
        ok = True
        for a in path:
            cur = getattr(cur, a, None)
            if cur is None:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList) and len(cur) >= 8:
            return cur
    raise RuntimeError("Could not locate decoder layers on model")


def parse_loop_blocks(
    spec: str | None,
    default_start: int = 16,
    default_end: int = 20,
) -> list[tuple[int, int]]:
    """Parse comma-separated half-open layer spans like '4:8,16:20' into sorted disjoint tuples."""
    if not spec:
        if default_start < 0 or default_end <= default_start:
            raise ValueError(f"Invalid default loop span {default_start}:{default_end}")
        return [(default_start, default_end)]
    blocks: list[tuple[int, int]] = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        parts = tok.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid --loop-blocks entry '{tok}' (expected start:end)")
        s, e = int(parts[0]), int(parts[1])
        if s < 0 or e <= s:
            raise ValueError(f"Invalid block span '{tok}'")
        blocks.append((s, e))
    if not blocks:
        raise ValueError("Empty --loop-blocks specification")
    blocks.sort()
    for (s0, e0), (s1, e1) in zip(blocks, blocks[1:]):
        if e0 > s1:
            raise ValueError(f"Overlapping --loop-blocks spans: {s0}:{e0} and {s1}:{e1}")
    return blocks


def parse_block_loops(
    spec: str | None,
    num_blocks: int,
    default_loops: int = 2,
) -> list[int]:
    """Parse per-block loop depths like '2,1' (or single int broadcast to all blocks)."""
    if not spec:
        return [default_loops] * num_blocks
    vals = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if len(vals) == 1 and num_blocks > 1:
        vals = vals * num_blocks
    if len(vals) != num_blocks or any(v not in (1, 2, 3) for v in vals):
        raise ValueError(f"Invalid --eval-block-loops '{spec}' for {num_blocks} blocks (each must be 1, 2, or 3)")
    return vals


def attach_gated_loop_wrapper(
    model: Any,
    start_idx: int = 16,
    end_idx: int = 20,
    num_loops: int = 2,
    loop_rank: int = 16,
    loop_formula: str = "interp",
) -> CacheSafeGatedLoopTailWrapper:
    layers = find_decoder_layers(model)
    hidden_size = int(getattr(model.config, "hidden_size", getattr(getattr(model.config, "text_config", None), "hidden_size", 2560)))
    device = next(layers[end_idx - 1].parameters()).device
    wrapper = CacheSafeGatedLoopTailWrapper(
        layers=layers,
        start_idx=start_idx,
        end_idx=end_idx,
        hidden_size=hidden_size,
        num_loops=num_loops,
        loop_rank=loop_rank,
        loop_formula=loop_formula,
    ).to(device)
    layers[end_idx - 1] = wrapper
    return wrapper


def attach_gated_loop_wrappers(
    model: Any,
    blocks: list[tuple[int, int]],
    num_loops: int | list[int] = 2,
    loop_rank: int = 16,
    loop_formula: str = "interp",
) -> list[CacheSafeGatedLoopTailWrapper]:
    depths = [num_loops] * len(blocks) if isinstance(num_loops, int) else list(num_loops)
    if len(depths) != len(blocks):
        raise ValueError(f"Expected {len(blocks)} loop depths, got {len(depths)}")
    return [
        attach_gated_loop_wrapper(
            model,
            start_idx=s,
            end_idx=e,
            num_loops=d,
            loop_rank=loop_rank,
            loop_formula=loop_formula,
        )
        for (s, e), d in zip(blocks, depths)
    ]


def _as_wrapper_list(
    wrapper: CacheSafeGatedLoopTailWrapper | list[CacheSafeGatedLoopTailWrapper] | None,
) -> list[CacheSafeGatedLoopTailWrapper]:
    if wrapper is None:
        return []
    if isinstance(wrapper, list):
        return wrapper
    return [wrapper]


def _collect_gate_telemetry(
    wrappers: list[CacheSafeGatedLoopTailWrapper],
) -> dict[str, Any]:
    if not wrappers:
        return {}
    if len(wrappers) == 1:
        return wrappers[0].gate_telemetry()
    return {
        f"L{w.block_key[0]}-{w.block_key[1]-1}": w.gate_telemetry()
        for w in wrappers
    }


# ---------------------------------------------------------------------------
# 2. Local CPU Unit Test (Zero-Init Identity + Gradient Flow + Cache Safety!)
# ---------------------------------------------------------------------------

def run_unit_test() -> None:
    torch.manual_seed(0)

    class _DummyCacheLayer:
        def __init__(self) -> None:
            self.keys = torch.randn(1, 2, 10, 8)
            self.recurrent = torch.randn(1, 2, 8)
            self.updates = 0

    class _DummyCache:
        def __init__(self, n: int) -> None:
            self.layers = [_DummyCacheLayer() for _ in range(n)]

    class _DummyDecoder(nn.Module):
        def __init__(self, idx: int, d: int = 16) -> None:
            super().__init__()
            self.idx = idx
            self.fc = nn.Linear(d, d)

        def forward(self, hidden_states: torch.Tensor, cache: Any = None) -> torch.Tensor:
            if cache is not None:
                lc = cache.layers[self.idx]
                lc.keys = torch.cat([lc.keys, torch.ones(1, 2, 1, 8)], dim=-2)
                lc.recurrent = lc.recurrent + 1.0
                lc.updates += 1
            return hidden_states + 0.1 * self.fc(hidden_states)

    layers = nn.ModuleList([_DummyDecoder(i) for i in range(8)])
    x = torch.randn(1, 4, 16)

    # Reference output before wrapping
    h_ref = x
    for lyr in layers:
        h_ref = lyr(h_ref)

    wrapper = CacheSafeGatedLoopTailWrapper(layers, start_idx=2, end_idx=6, hidden_size=16, num_loops=2, loop_rank=4)
    layers[5] = wrapper

    # 1. Zero-init exact identity check
    h_init = x
    for lyr in layers:
        h_init = lyr(h_init)
    assert torch.allclose(h_ref, h_init, atol=1e-6), "Zero-init identity failed!"

    # 2. Cache-safety check with T=2 and non-zero alpha/beta
    with torch.no_grad():
        wrapper.alpha.fill_(0.3)
        wrapper.beta.fill_(0.2)
    cache = _DummyCache(8)
    h_inf = x
    for lyr in layers:
        h_inf = lyr(h_inf, cache=cache)
    # Every single layer (including looped layers 2..5!) must have updated real_cache EXACTLY ONCE (len 10 -> 11)
    for i, lc in enumerate(cache.layers):
        assert lc.keys.shape[-2] == 11, f"Layer {i} cache mutated {lc.keys.shape[-2]-10} times!"
        assert lc.updates == 1, f"Layer {i} update count = {lc.updates}"

    # 3. Gradient flow check on alpha, beta, loop_up (including checkpointed training path!)
    wrapper.train()
    h_train = x.clone().requires_grad_(True)
    for lyr in layers:
        h_train = lyr(h_train)
    loss = h_train.pow(2).mean()
    loss.backward()
    wrapper.clear_transient_state()
    assert wrapper._entry_hidden is None
    assert wrapper.alpha.grad is not None and wrapper.alpha.grad.abs().item() > 0
    assert wrapper.beta.grad is not None and wrapper.beta.grad.abs().item() > 0
    assert wrapper.loop_up.weight.grad is not None and wrapper.loop_up.weight.grad.abs().sum().item() > 0

    # 4. Verify BOTH interp and additive formulas + trainable tensor audit + L19 save/load logits identity
    for f_name in ("interp", "additive"):
        ls_f = nn.ModuleList([_DummyDecoder(i) for i in range(8)])
        wf = CacheSafeGatedLoopTailWrapper(ls_f, 2, 6, 16, 2, 4, loop_formula=f_name)
        ls_f[5] = wf
        with torch.no_grad():
            wf.alpha.fill_(0.25)
            wf.beta.fill_(0.15)
        wf.train()
        ht = x.clone().requires_grad_(True)
        for lyr in ls_f:
            ht = lyr(ht)
        ht.pow(2).mean().backward()
        wf.clear_transient_state()
        assert wf.alpha.grad is not None and wf.alpha.grad.abs().item() > 0, f"{f_name} alpha grad failed"
        assert wf.beta.grad is not None and wf.beta.grad.abs().item() > 0, f"{f_name} beta grad failed"

    # 5. Real PEFT + CacheSafeGatedLoopTailWrapper save/load round-trip (clean keys + legacy .tail_layer. rescue + logits identity!)
    import tempfile
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file as sf_load, save_file as sf_save

    class _DummyLMInner(nn.Module):
        def __init__(self, n: int = 8, d: int = 16) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DummyDecoder(i, d) for i in range(n)])

    class _DummyLM(nn.Module):
        def __init__(self, n: int = 8, d: int = 16) -> None:
            super().__init__()
            self.config = argparse.Namespace(hidden_size=d, model_type="dummy")
            self.model = _DummyLMInner(n, d)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            h = hidden_states
            for lyr in self.model.layers:
                h = lyr(h)
            return h

    def _make_base() -> _DummyLM:
        torch.manual_seed(123)
        return _DummyLM(8, 16)

    base_a = _make_base()
    lcfg = LoraConfig(r=4, lora_alpha=4, bias="none", target_modules=["fc"], layers_to_transform=[2, 3, 4, 5], layers_pattern="layers")
    peft_a = get_peft_model(base_a, lcfg)
    wrap_a = attach_gated_loop_wrapper(peft_a, start_idx=2, end_idx=6, num_loops=2, loop_rank=0, loop_formula="interp")
    with torch.no_grad():
        wrap_a.alpha.fill_(0.22)
        wrap_a.beta.fill_(-0.18)
        for n_p, p in peft_a.named_parameters():
            if "lora_B" in n_p:
                p.normal_(0.0, 0.1)

    audit = verify_trainable_tensors(
        peft_a, adapter_scope="loop_only", loop_start=2, loop_end=6, loop_rank=0, has_wrapper=True
    )
    assert audit["layers_touched"] == [2, 3, 4, 5], f"Unexpected layers_touched: {audit}"
    assert audit["extra_loop_params"] == 0 and audit["gate_params"] == 2
    assert audit["lora_pairs"] == 4

    peft_a.eval()
    with torch.no_grad():
        out_t2_ref = peft_a.base_model.model(x)
        wrap_a.active_num_loops = 1
        out_t1_ref = peft_a.base_model.model(x)
        wrap_a.active_num_loops = 2

    dummy_args = parse_args(["--mode", "train_eval_m1", "--adapter-scope", "loop_only", "--loop-start", "2", "--loop-end", "6", "--lora-r", "4", "--loop-rank", "0", "--loop-formula", "interp"])
    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = Path(td) / "ckpt_clean"
        save_m1_checkpoint(ckpt_dir, peft_a, wrap_a, dummy_args)

        # Assert saved safetensors contains ZERO `.tail_layer.` keys!
        saved_sd = sf_load(str(ckpt_dir / "adapter_model.safetensors"))
        assert not any(".tail_layer." in k for k in saved_sd), f"Leaked .tail_layer. key: {list(saved_sd.keys())}"

        # Reload onto fresh identical base model and verify bit-exact logits for BOTH T=2 and T=1!
        reloaded_m, reloaded_w, _ = load_m1_checkpoint(ckpt_dir, _make_base(), eval_loops=2)
        reloaded_m.eval()
        with torch.no_grad():
            out_t2_new = reloaded_m.base_model.model(x)
            reloaded_w.active_num_loops = 1
            out_t1_new = reloaded_m.base_model.model(x)
        assert torch.allclose(out_t2_ref, out_t2_new, atol=1e-6), "Reloaded T=2 logits mismatch!"
        assert torch.allclose(out_t1_ref, out_t1_new, atol=1e-6), "Reloaded T=1 logits mismatch!"

        # Also test legacy `.tail_layer.` key rescue on load_m1_checkpoint!
        legacy_dir = Path(td) / "ckpt_legacy"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("meta.json", "adapter_config.json", "loop_wrapper.pt"):
            (legacy_dir / fn).write_bytes((ckpt_dir / fn).read_bytes())
        legacy_sd = {k.replace(".layers.5.", ".layers.5.tail_layer."): v for k, v in saved_sd.items()}
        assert any(".tail_layer." in k for k in legacy_sd)
        sf_save(legacy_sd, str(legacy_dir / "adapter_model.safetensors"))

        rescued_m, rescued_w, _ = load_m1_checkpoint(legacy_dir, _make_base(), eval_loops=2)
        rescued_m.eval()
        with torch.no_grad():
            out_t2_rescued = rescued_m.base_model.model(x)
        assert torch.allclose(out_t2_ref, out_t2_rescued, atol=1e-6), "Legacy .tail_layer. rescue logits mismatch!"

    print("OCC4B_M1_CACHE_SAFE_LOOP_UNIT_TEST_PASSED")


# ---------------------------------------------------------------------------
# 3. Clean PyTorch Training Loop (Response-Only Masking + Dedicated Gate LR)
# ---------------------------------------------------------------------------

def load_train_examples(path: Path, tokenizer: Any, max_seq_length: int) -> list[dict[str, torch.Tensor]]:
    """Tokenize chat examples with strict response-only loss masking."""
    examples: list[dict[str, torch.Tensor]] = []
    opener = gzip.open if path.suffix == ".gz" else open
    marker_ids = tokenizer.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    alt_marker_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            msgs = obj.get("messages", [])
            if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
                continue
            prompt_msgs = msgs[:-1]
            ans_text = str(msgs[-1]["content"]).strip()
            if not ans_text:
                continue

            parts = []
            for m in prompt_msgs:
                parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
            prompt_str = "".join(parts) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ans_str = ans_text + "<|im_end|>\n"

            p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            a_ids = tokenizer.encode(ans_str, add_special_tokens=False)
            if not a_ids:
                continue

            # Preserve answer intact; head+tail trim long prompt if needed
            ans_truncated = False
            prompt_truncated = False
            max_p = max_seq_length - len(a_ids)
            if max_p < 64:
                a_ids = a_ids[: max_seq_length - 128]
                ans_truncated = True
                max_p = max_seq_length - len(a_ids)
            if len(p_ids) > max_p:
                half = max_p // 2
                p_ids = p_ids[:half] + p_ids[-(max_p - half) :]
                prompt_truncated = True

            input_ids = p_ids + a_ids
            labels = ([-100] * len(p_ids)) + a_ids
            raw_src = str(obj.get("source", "unknown"))
            if raw_src == "hotpotqa/hotpot_qa:train":
                src_bucket = "hotpot_train"
            elif raw_src == "THUDM/LongAlign-10k":
                src_bucket = "longalign"
            else:
                src_bucket = "openfrontier_riemann"
            examples.append({
                "input_ids": torch.tensor([input_ids], dtype=torch.long),
                "labels": torch.tensor([labels], dtype=torch.long),
                "source": raw_src,
                "source_bucket": src_bucket,
                "prompt_truncated": prompt_truncated,
                "ans_truncated": ans_truncated,
                "ans_tokens": len(a_ids),
                "ans_chars": len(ans_text),
                "total_tokens": len(input_ids),
            })
    return examples


def train_adapter(
    model: Any,
    tokenizer: Any,
    train_examples: list[dict[str, torch.Tensor]],
    wrapper: CacheSafeGatedLoopTailWrapper | list[CacheSafeGatedLoopTailWrapper] | None,
    max_steps: int,
    grad_accum: int,
    lr: float,
    gate_lr: float,
    seed: int,
) -> dict[str, Any]:
    """Train LoRA (and optional GatedLoopTailWrapper list) with response-only CE loss and cosine schedule."""
    wrappers = _as_wrapper_list(wrapper)
    device = next(model.parameters()).device
    rng = random.Random(seed)
    indices = list(range(len(train_examples)))
    rng.shuffle(indices)

    # Enable gradient checkpointing for memory safety on 14.6 GB T4
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    gate_params, main_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".alpha") or name.endswith(".beta"):
            gate_params.append(p)
        else:
            main_params.append(p)

    param_groups = []
    if main_params:
        param_groups.append({"params": main_params, "lr": lr, "weight_decay": 0.01})
    if gate_params:
        param_groups.append({"params": gate_params, "lr": gate_lr, "weight_decay": 0.0})
    assert param_groups, "No trainable parameters found!"

    trainable_count = sum(p.numel() for p in main_params) + sum(p.numel() for p in gate_params)
    print(
        f"[train] trainable_params={trainable_count:,} (main={sum(p.numel() for p in main_params):,}, "
        f"gates={sum(p.numel() for p in gate_params):,}) | steps={max_steps} | grad_accum={grad_accum} | "
        f"lr={lr} gate_lr={gate_lr}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
    warmup_steps = max(3, max_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1.0, float(max_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    model.train()
    core.set_attn_impl(model, "sdpa")
    optimizer.zero_grad(set_to_none=True)

    loss_history: list[float] = []
    gate_history: list[dict[str, Any]] = []
    drawn_records: list[dict[str, Any]] = []
    drawn_indices_seen: set[int] = set()
    t_start = time.perf_counter()
    cursor = 0

    for step in range(1, max_steps + 1):
        step_loss = 0.0
        for _ in range(grad_accum):
            if cursor >= len(indices):
                rng.shuffle(indices)
                cursor = 0
            ex_idx = indices[cursor]
            ex = train_examples[ex_idx]
            cursor += 1
            drawn_indices_seen.add(ex_idx)
            drawn_records.append({
                "source_bucket": ex.get("source_bucket", "unknown"),
                "prompt_truncated": bool(ex.get("prompt_truncated", False)),
                "ans_truncated": bool(ex.get("ans_truncated", False)),
                "ans_tokens": int(ex.get("ans_tokens", 0)),
                "ans_chars": int(ex.get("ans_chars", 0)),
                "total_tokens": int(ex.get("total_tokens", 0)),
            })

            input_ids = ex["input_ids"].to(device)
            labels = ex["labels"].to(device)
            out = model(input_ids=input_ids, labels=labels, use_cache=False)
            loss = out.loss / float(grad_accum)
            loss.backward()
            step_loss += float(loss.item())
            for w in wrappers:
                w.clear_transient_state()
            del out, loss, input_ids, labels

        torch.nn.utils.clip_grad_norm_(main_params + gate_params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        loss_history.append(step_loss)
        if torch.cuda.is_available() and step % 5 == 0:
            torch.cuda.empty_cache()

        if step == 1 or step % 10 == 0 or step == max_steps:
            tel = _collect_gate_telemetry(wrappers)
            if tel:
                gate_history.append({"step": step, **tel})
            elapsed = time.perf_counter() - t_start
            print(
                f"[train] step={step:3d}/{max_steps} | loss={step_loss:.4f} | "
                f"elapsed={elapsed:5.1f}s | gates={tel}",
                flush=True,
            )

    train_runtime_sec = round(time.perf_counter() - t_start, 2)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()

    # Summarize exact drawn training examples (not just the full dataset pool)
    bucket_counts: dict[str, int] = {}
    for rec in drawn_records:
        b = rec["source_bucket"]
        bucket_counts[b] = bucket_counts.get(b, 0) + 1
    ans_toks = sorted(rec["ans_tokens"] for rec in drawn_records)
    ans_chs = sorted(rec["ans_chars"] for rec in drawn_records)
    n_drawn = max(1, len(drawn_records))
    sampled_audit = {
        "total_drawn_examples": len(drawn_records),
        "unique_examples": len(drawn_indices_seen),
        "pool_size": len(train_examples),
        "by_source_bucket": bucket_counts,
        "prompt_truncated_count": sum(1 for r in drawn_records if r["prompt_truncated"]),
        "ans_truncated_count": sum(1 for r in drawn_records if r["ans_truncated"]),
        "total_supervision_tokens": sum(ans_toks),
        "ans_tokens": {
            "p50": ans_toks[len(ans_toks) // 2] if ans_toks else 0,
            "mean": round(sum(ans_toks) / n_drawn, 1),
            "max": ans_toks[-1] if ans_toks else 0,
        },
        "ans_chars": {
            "p50": ans_chs[len(ans_chs) // 2] if ans_chs else 0,
            "mean": round(sum(ans_chs) / n_drawn, 1),
            "max": ans_chs[-1] if ans_chs else 0,
        },
    }

    return {
        "trainable_params": trainable_count,
        "max_steps": max_steps,
        "train_runtime_sec": train_runtime_sec,
        "avg_loss_first10": round(sum(loss_history[:10]) / max(1, len(loss_history[:10])), 4),
        "avg_loss_last10": round(sum(loss_history[-10:]) / max(1, len(loss_history[-10:])), 4),
        "final_gates": _collect_gate_telemetry(wrappers),
        "gate_trajectory": gate_history,
        "sampled_data_audit": sampled_audit,
    }


# ---------------------------------------------------------------------------
# 4. Evaluate Any OCC-4B Model (Base / Ref_T1 / M1_Loop) on 120 Sealed Tasks
# ---------------------------------------------------------------------------

def evaluate_occ4b_on_sealed_tasks(
    model: Any,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    eval_full: bool,
    eval_pool8: bool,
    args: argparse.Namespace,
    tag: str,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    # Locate text model inside PEFT wrapper if present
    base_lm = model
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        base_lm = model.base_model.model
    full_indices = occ.get_full_attn_indices(base_lm)

    # Temporarily bind `.model` helper for run_hybrid_loop1_route (needs base_lm.model.layers)
    class _ModelFacade:
        def __init__(self, m: Any, blm: Any) -> None:
            self._m = m
            self.model = blm.model
            self.config = blm.config
        def __call__(self, *a: Any, **kw: Any) -> Any:
            return self._m(*a, **kw)
        def modules(self) -> Any:
            return self._m.modules()

    facade = _ModelFacade(model, base_lm)

    methods = []
    if eval_full:
        methods.append("full_fp16")
    if eval_pool8:
        methods.append("pool8_loop2_van")

    records: list[dict[str, Any]] = []
    t_eval_start = time.perf_counter()

    for idx, task in enumerate(tasks):
        suite = task["suite"]
        metric_type = task["metric_type"]
        answers = task["answers"]
        max_new = int(task.get("max_new_tokens", 32))

        ctx_prompt = (
            f"<|im_start|>system\n{task['system_prompt']}<|im_end|>\n"
            f"<|im_start|>user\n{task['context']}\n\n"
        )
        qry_prompt = (
            f"{task['question']}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

        ctx_ids = tokenizer.encode(ctx_prompt, add_special_tokens=False)
        original_length = len(ctx_ids)
        if original_length > args.max_ctx_tokens:
            half = args.max_ctx_tokens // 2
            ctx_ids = ctx_ids[:half] + ctx_ids[-(args.max_ctx_tokens - half) :]
        qry_ids = tokenizer.encode(qry_prompt, add_special_tokens=False)

        n_ctx = len(ctx_ids)
        layout = core.compute_layout(n_ctx, args.sink_tokens, args.local_tokens, args.block_size)
        top_k = min(layout.num_blocks, max(8, int(round(layout.num_blocks * args.exact_ratio))))

        ctx_t = torch.tensor([ctx_ids], device=device, dtype=torch.long)
        qry_t = torch.tensor([qry_ids], device=device, dtype=torch.long)

        base_cache = occ.chunked_prefill_hybrid(model, ctx_t, chunk_size=args.prefill_chunk_size)
        full_kv = occ.extract_hybrid_full_kv(base_cache, full_indices)

        rec_methods: dict[str, Any] = {}

        if eval_full:
            pred_f, ntok_f, lat_f = occ.timed_hybrid_decode(
                model, tokenizer, base_cache, full_indices, None, qry_t, n_ctx, max_new
            )
            rec_methods["full_fp16"] = {
                "pred": pred_f,
                "score": round(100.0 * pub.score_task(metric_type, pred_f, answers), 2),
                "gen_tokens": ntok_f,
                "kv_slots_active": n_ctx * len(full_kv),
                "comp_x": 1.0,
                "e2e_ms": round(lat_f, 1),
            }

        if eval_pool8:
            pool_t1, slot_ranges = core.build_pool_tier1_kv(full_kv, layout, stride=args.pool_stride)
            sc_van, _, route_ms = occ.run_hybrid_loop1_route(
                facade, base_cache, full_indices, pool_t1, slot_ranges, qry_t, n_ctx, top_heads=args.top_heads, route_reduce=args.route_reduce
            )
            topk_van = core.select_topk_blocks(sc_van, top_k, halo_expand=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts0 = time.perf_counter()
            spliced = core.build_pool_loop2_kv(full_kv, pool_t1, layout, slot_ranges, set(topk_van))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            splice_ms = (time.perf_counter() - ts0) * 1000.0
            comp_x = core.compute_active_kv_compression_pool(n_ctx, spliced[0][0].shape[-2])
            pred_p, ntok_p, dec_ms = occ.timed_hybrid_decode(
                model, tokenizer, base_cache, full_indices, spliced, qry_t, n_ctx, max_new
            )
            active_slots = sum(k.shape[-2] for k, _ in spliced)
            del pool_t1, spliced
            rec_methods["pool8_loop2_van"] = {
                "pred": pred_p,
                "score": round(100.0 * pub.score_task(metric_type, pred_p, answers), 2),
                "gen_tokens": ntok_p,
                "kv_slots_active": active_slots,
                "comp_x": round(comp_x, 3),
                "route_ms": round(route_ms, 1),
                "splice_ms": round(splice_ms, 1),
                "decode_ms": round(dec_ms, 1),
                "e2e_ms": round(route_ms + splice_ms + dec_ms, 1),
            }

        records.append({
            "task_id": task["task_id"],
            "suite": suite,
            "n_ctx": n_ctx,
            "task_sha256": task_fingerprint(task),
            "original_ctx_tokens": original_length,
            "truncated": original_length > n_ctx,
            "kv_streams": len(full_kv),
            "kv_slots_full": n_ctx * len(full_kv),
            "methods": rec_methods,
        })

        if (idx + 1) % 10 == 0 or idx == 0 or (idx + 1) == len(tasks):
            msg = f"[{tag}] {idx+1:03d}/{len(tasks)} ({suite:22s}) "
            for m in methods:
                msg += f"{m}={rec_methods[m]['score']:5.1f} ({rec_methods[m]['e2e_ms']:5.0f}ms) | "
            print(msg, flush=True)

        del base_cache, full_kv
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    suites = sorted({r["suite"] for r in records})

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"count": len(sub), "methods": {}}
        for m in methods:
            n = max(1, len(sub))
            out["methods"][m] = {
                "score": round(sum(r["methods"][m]["score"] for r in sub) / n, 2),
                "active_kv_x": round(sum(r["methods"][m]["comp_x"] for r in sub) / n, 2),
                "avg_active_kv_slots": round(sum(r["methods"][m]["kv_slots_active"] for r in sub) / n, 2),
                "avg_e2e_ms": round(sum(r["methods"][m]["e2e_ms"] for r in sub) / n, 1),
            }
        return out

    return {
        "tag": tag,
        "eval_runtime_sec": round(time.perf_counter() - t_eval_start, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "overall": _agg(records),
        "by_truncation": {
            label: _agg([r for r in records if r["truncated"] == flag])
            for flag, label in [(True, "truncated"), (False, "intact")]
            if any(r["truncated"] == flag for r in records)
        },
        "by_suite": {st: _agg([r for r in records if r["suite"] == st]) for st in suites},
        "tasks": records,
    }


def load_occ4b_4bit(model_id: str) -> tuple[Any, Any]:
    model, tok, _ = rt.load_causal_lm(
        model_id, precision="4bit", attn_implementation="sdpa", device_map="auto"
    )
    return model, tok


def attach_peft_lora(
    model: Any,
    r: int = 16,
    alpha: int = 16,
    adapter_scope: str = "all_layers",
    loop_start: int = 16,
    loop_end: int = 20,
    precision: str = "4bit",
    loop_blocks: list[tuple[int, int]] | None = None,
) -> Any:
    from peft import LoraConfig, get_peft_model

    model = rt.prepare_lora_base(model, precision=precision, use_gradient_checkpointing=False)
    if adapter_scope == "gates_only":
        # Keep 100% of all 32 base layers frozen; only CacheSafeGatedLoopTailWrapper trains
        for p in model.parameters():
            p.requires_grad = False
        return model

    cfg_kwargs: dict[str, Any] = {
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    }
    if adapter_scope == "loop_only":
        blocks = loop_blocks if loop_blocks is not None else [(loop_start, loop_end)]
        cfg_kwargs["layers_to_transform"] = sorted({li for s, e in blocks for li in range(s, e)})
        cfg_kwargs["layers_pattern"] = "layers"
    cfg = LoraConfig(**cfg_kwargs)
    return get_peft_model(model, cfg)


def verify_trainable_tensors(
    model: Any,
    *,
    adapter_scope: str,
    loop_start: int = 16,
    loop_end: int = 20,
    loop_rank: int = 0,
    has_wrapper: bool = True,
    loop_blocks: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Pre-training invariant check: ensure trainable tensors match the intended scope, blocks & loop_rank exactly."""
    import re

    blocks = loop_blocks if loop_blocks is not None else [(loop_start, loop_end)]
    expected_layers = {li for s, e in blocks for li in range(s, e)}
    n_blocks = len(blocks)

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    gate_names: list[str] = []
    extra_loop_names: list[str] = []
    other_names: list[str] = []
    lora_params = gate_params = extra_loop_params = 0
    layers_touched: set[int] = set()

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".alpha") or name.endswith(".beta"):
            gate_names.append(name)
            gate_params += p.numel()
        elif ".loop_down." in name or ".loop_up." in name:
            extra_loop_names.append(name)
            extra_loop_params += p.numel()
        elif "lora_" in name:
            match = re.fullmatch(r"(.+)\.lora_([AB])(?:\.default)?\.weight", name)
            if not match:
                raise ValueError(f"Unexpected LoRA tensor: {name}")
            pairs.setdefault(match[1], {})[match[2]] = p
            lora_params += p.numel()
            m = re.search(r"\.layers\.(\d+)\.", name)
            if m:
                layers_touched.add(int(m.group(1)))
        else:
            other_names.append(name)

    if other_names:
        raise ValueError(f"Unexpected trainable tensors: {other_names[:5]}")
    if has_wrapper:
        alpha_n = sum(1 for n in gate_names if n.endswith(".alpha"))
        beta_n = sum(1 for n in gate_names if n.endswith(".beta"))
        if gate_params != 2 * n_blocks or alpha_n != n_blocks or beta_n != n_blocks:
            raise ValueError(f"Expected {n_blocks} alpha/beta gate pairs, got {gate_names}")
        if len(extra_loop_names) != (2 * n_blocks if loop_rank else 0):
            raise ValueError(f"Unexpected low-rank branch for loop_rank={loop_rank}: {extra_loop_names}")
    elif gate_params or extra_loop_params:
        raise ValueError("Unexpected recurrent parameters in reference arm")

    if adapter_scope == "gates_only" and lora_params:
        raise ValueError("Unexpected LoRA in gates_only")
    if adapter_scope == "loop_only" and layers_touched != expected_layers:
        raise ValueError(f"loop_only scope mismatch: touched {sorted(layers_touched)}, expected {sorted(expected_layers)}")

    for module, tensors in pairs.items():
        if set(tensors) != {"A", "B"} or tensors["A"].shape[0] != tensors["B"].shape[1]:
            raise ValueError(f"Incomplete or incompatible LoRA pair: {module}")
    lora_pairs = len(pairs)
    if adapter_scope != "gates_only":
        config = model.peft_config["default"]
        expected_modules = {
            name for name, module in model.named_modules()
            if hasattr(module, "lora_A") and "default" in module.lora_A
        }
        if not pairs or set(pairs) != expected_modules:
            raise ValueError(f"Missing or unexpected LoRA projections: {set(pairs) ^ expected_modules}")
        if any(pair["A"].shape[0] != config.r for pair in pairs.values()):
            raise ValueError("LoRA rank differs from PEFT configuration")
        if adapter_scope == "loop_only" and all((e - s) == 4 and (e - 1) % 4 == 3 for s, e in blocks):
            if lora_pairs != 16 * n_blocks:
                raise ValueError(f"Expected {16 * n_blocks} OCC-4B LoRA pairs, got {lora_pairs}")
            if getattr(model.config, "hidden_size", None) == 2560 and lora_params != 165888 * config.r * n_blocks:
                raise ValueError(f"Unexpected OCC-4B LoRA parameter count: {lora_params}")
    audit = {
        "adapter_scope": adapter_scope,
        "loop_blocks": [list(b) for b in blocks],
        "layers_touched": sorted(layers_touched),
        "lora_pairs": lora_pairs,
        "lora_params": lora_params,
        "gate_params": gate_params,
        "extra_loop_params": extra_loop_params,
        "total_trainable_params": lora_params + gate_params + extra_loop_params,
    }
    print(
        f"[audit] scope={adapter_scope} | blocks={blocks} | layers={audit['layers_touched']} | lora_pairs={lora_pairs} "
        f"| lora_params={lora_params:,} | gates={gate_params} | extra_loop={extra_loop_params:,} "
        f"| total={audit['total_trainable_params']:,}",
        flush=True,
    )
    return audit


def save_m1_checkpoint(
    save_dir: Path,
    model: Any,
    wrapper: CacheSafeGatedLoopTailWrapper | list[CacheSafeGatedLoopTailWrapper] | None,
    args: argparse.Namespace,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    wrappers = _as_wrapper_list(wrapper)
    blocks = [list(w.block_key) for w in wrappers] if wrappers else [
        list(b) for b in parse_loop_blocks(getattr(args, "loop_blocks", None), args.loop_start, args.loop_end)
    ]
    meta = {
        "model_id": args.model_id,
        "mode": args.mode,
        "adapter_scope": args.adapter_scope,
        "lora_r": args.lora_r,
        "loop_start": blocks[-1][0],
        "loop_end": blocks[-1][1],
        "loop_blocks": blocks,
        "loop_rank": args.loop_rank,
        "loop_formula": args.loop_formula,
        "has_peft": hasattr(model, "peft_config"),
        "has_wrapper": bool(wrappers),
    }
    (save_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if hasattr(model, "peft_config"):
        # CRITICAL: Temporarily unwrap EVERY wrapped tail layer back to wrapper.tail_layer before
        # model.save_pretrained() so tail LoRA keys (e.g. L7, L19) are saved cleanly without `.tail_layer.`!
        layers = find_decoder_layers(model) if wrappers else None
        swapped: list[tuple[int, CacheSafeGatedLoopTailWrapper]] = []
        if layers is not None:
            for w in wrappers:
                tail_idx = w.block_key[1] - 1
                if 0 <= tail_idx < len(layers) and layers[tail_idx] is w:
                    layers[tail_idx] = w.tail_layer
                    swapped.append((tail_idx, w))
        try:
            model.save_pretrained(str(save_dir))
        finally:
            if layers is not None:
                for tail_idx, w in swapped:
                    layers[tail_idx] = w
        # Verify saved safetensors contains zero `.tail_layer.` keys
        st_file = save_dir / "adapter_model.safetensors"
        if st_file.is_file():
            from safetensors import safe_open
            with safe_open(str(st_file), framework="pt", device="cpu") as sf:
                bad_keys = [k for k in sf.keys() if ".tail_layer." in k]
                assert not bad_keys, f"Saved PEFT checkpoint leaked .tail_layer. keys: {bad_keys[:4]}"
    if wrappers:
        if len(wrappers) == 1:
            w = wrappers[0]
            payload: dict[str, Any] = {
                "alpha": w.alpha.detach().cpu(),
                "beta": w.beta.detach().cpu(),
                "loop_down": w.loop_down.state_dict() if w.loop_down is not None else None,
                "loop_up": w.loop_up.state_dict() if w.loop_up is not None else None,
            }
        else:
            payload = {
                "wrappers": [
                    {
                        "block": list(w.block_key),
                        "alpha": w.alpha.detach().cpu(),
                        "beta": w.beta.detach().cpu(),
                        "loop_down": w.loop_down.state_dict() if w.loop_down is not None else None,
                        "loop_up": w.loop_up.state_dict() if w.loop_up is not None else None,
                    }
                    for w in wrappers
                ]
            }
        torch.save(payload, save_dir / "loop_wrapper.pt")
    print(f"[exp07] Saved checkpoint -> {save_dir} (scope={args.adapter_scope}, blocks={blocks}, clean_tail_keys=True)", flush=True)


def load_m1_checkpoint(
    load_dir: Path,
    base_model: Any,
    eval_loops: int = 2,
    eval_block_loops: list[int] | None = None,
) -> tuple[Any, CacheSafeGatedLoopTailWrapper | list[CacheSafeGatedLoopTailWrapper] | None, dict[str, Any]]:
    import shutil
    import tempfile

    meta = json.loads((load_dir / "meta.json").read_text(encoding="utf-8"))
    model = base_model
    if meta.get("has_peft", False):
        from peft import PeftModel
        from safetensors.torch import load_file as sf_load, save_file as sf_save

        st_file = load_dir / "adapter_model.safetensors"
        expected_tensors = 0
        normalized_count = 0
        tmp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        effective_dir = load_dir

        if st_file.is_file():
            sd = sf_load(str(st_file))
            expected_tensors = len(sd)
            if any(".tail_layer." in k for k in sd):
                # Backward-compatible auto-rescue for legacy checkpoints saved before unwrap fix
                tmp_dir_obj = tempfile.TemporaryDirectory(prefix="kc2_norm_ckpt_")
                effective_dir = Path(tmp_dir_obj.name) / "ckpt"
                shutil.copytree(load_dir, effective_dir)
                fixed_sd = {}
                for k, v in sd.items():
                    nk = k.replace(".tail_layer.", ".")
                    if nk != k:
                        normalized_count += 1
                    fixed_sd[nk] = v
                sf_save(fixed_sd, str(effective_dir / "adapter_model.safetensors"))
        try:
            model = PeftModel.from_pretrained(model, str(effective_dir))
        finally:
            if tmp_dir_obj is not None:
                tmp_dir_obj.cleanup()

        # Verify zero LoRA tensors were silently dropped during reload
        loaded_lora_tensors = sum(1 for n, _ in model.named_parameters() if "lora_" in n)
        if expected_tensors > 0:
            from peft import get_peft_model_state_dict
            loaded = get_peft_model_state_dict(model)
            expected = fixed_sd if normalized_count else sd
            if loaded.keys() != expected.keys() or len(expected) != expected_tensors:
                raise ValueError("PEFT adapter keys differ after reload")
            for name, tensor in expected.items():
                actual = loaded[name].detach().cpu()
                if not torch.equal(actual, tensor.to(actual.dtype)):
                    raise ValueError(f"PEFT weight mismatch: {name}")
        print(
            f"[exp07] Verified PEFT reload: {loaded_lora_tensors}/{expected_tensors} LoRA tensors matched "
            f"(normalized_legacy_tail_layer_keys={normalized_count})",
            flush=True,
        )

    wrappers: list[CacheSafeGatedLoopTailWrapper] = []
    if meta.get("has_wrapper", False):
        raw_blocks = meta.get("loop_blocks") or [[int(meta["loop_start"]), int(meta["loop_end"])]]
        blocks = [(int(b[0]), int(b[1])) for b in raw_blocks]
        depths = list(eval_block_loops) if eval_block_loops is not None else [eval_loops] * len(blocks)
        if len(depths) != len(blocks):
            raise ValueError(f"Expected {len(blocks)} block loop depths, got {len(depths)}")
        state = torch.load(load_dir / "loop_wrapper.pt", map_location="cpu", weights_only=True)
        state_list = state["wrappers"] if "wrappers" in state else [state]
        if len(state_list) != len(blocks):
            raise ValueError(f"Checkpoint wrapper count {len(state_list)} != meta blocks {len(blocks)}")
        wrappers = attach_gated_loop_wrappers(
            model,
            blocks=blocks,
            num_loops=depths,
            loop_rank=int(meta["loop_rank"]),
            loop_formula=str(meta.get("loop_formula", "interp")),
        )
        for w, st_w, d in zip(wrappers, state_list, depths):
            device = w.alpha.device
            with torch.no_grad():
                w.alpha.copy_(st_w["alpha"].to(device))
                w.beta.copy_(st_w["beta"].to(device))
            if w.loop_down is not None and st_w.get("loop_down") is not None:
                w.loop_down.load_state_dict({k: v.to(device) for k, v in st_w["loop_down"].items()})
            if w.loop_up is not None and st_w.get("loop_up") is not None:
                w.loop_up.load_state_dict({k: v.to(device) for k, v in st_w["loop_up"].items()})
            w.active_num_loops = d
    ret_wrapper: CacheSafeGatedLoopTailWrapper | list[CacheSafeGatedLoopTailWrapper] | None
    if not wrappers:
        ret_wrapper = None
    elif len(wrappers) == 1:
        ret_wrapper = wrappers[0]
    else:
        ret_wrapper = wrappers
    return model, ret_wrapper, meta


def resolve_eval_file(args: argparse.Namespace) -> Path:
    if args.eval_file:
        return Path(args.eval_file)
    if args.eval_preset == "custom":
        raise ValueError("custom preset requires --eval-file")
    fname = (
        "public_longctx_final_test_200.jsonl.gz"
        if args.eval_preset == "200"
        else f"public_longctx_eval_{args.eval_preset}.jsonl.gz"
    )
    for cand in [Path("/content") / fname, Path("artifacts/datasets") / fname]:
        if cand.exists():
            return cand
    raise FileNotFoundError(fname)


def resolve_eval_kv_flags(args: argparse.Namespace) -> tuple[bool, bool]:
    if args.no_eval_full and args.eval_kv == "both":
        return False, True
    if args.eval_kv == "full_only":
        return True, False
    if args.eval_kv == "pool8_only":
        return False, True
    return True, True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 07 (M1): OCC-4B + Gated Loop-LoRA + Pool-8x Two-Tier KV")
    p.add_argument("--unit-test", action="store_true")
    p.add_argument("--mode", choices=["eval_base", "train_eval_ref", "train_eval_m1", "eval_saved"], default="eval_base")
    p.add_argument("--adapter-scope", choices=["all_layers", "loop_only", "gates_only"], default=None,
                   help="all_layers: full 32-layer LoRA (~21.2M); loop_only: LoRA only on layers[start:end] (~2.6M); gates_only: freeze all 32 layers & train only loop wrapper (+81.9K)")
    p.add_argument("--eval-preset", choices=["48", "120", "200", "custom"], default="120",
                   help="Select sealed public E2E benchmark pack: 48 (Dev), 120 (Historical), or 200 (Independent Final)")
    p.add_argument("--eval-kv", choices=["both", "full_only", "pool8_only"], default="both",
                   help="full_only=Pillar A Only (Full FP16 KV); pool8_only=Joint Pool-8x; both=2x2 E2E comparison")
    p.add_argument("--loop-cache", choices=["per_pass", "shared"], default="per_pass")
    p.add_argument("--route-reduce", choices=["mean", "first", "last", "sum"], default="mean")
    p.add_argument("--eval-loops", type=int, choices=[1, 2, 3], default=2, help="Number of model depth loops during eval_saved (1, 2, or 3)")
    p.add_argument("--eval-block-loops", default=None, help="Optional per-block loop depths for eval_saved, e.g. '2,1' or '1,2' or '2,2'")
    p.add_argument("--model-id", default="occ-ai/OCC-4B")
    p.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp16", "4bit"],
        default="auto",
        help="Model precision: auto (4bit on CUDA, native bf16 on AMD ROCm) | bf16 | fp16 | 4bit",
    )
    p.add_argument("--attn-impl", choices=["sdpa", "eager"], default="sdpa")
    p.add_argument("--train-file", default="/content/m1_train_1000.jsonl.gz")
    p.add_argument("--eval-file", default=None)
    p.add_argument("--max-seq-length", type=int, default=1536)
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gate-lr", type=float, default=0.02)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--loop-start", type=int, default=16)
    p.add_argument("--loop-end", type=int, default=20)
    p.add_argument("--loop-blocks", default=None, help="Optional comma-separated disjoint loop spans, e.g. '4:8,16:20' (overrides --loop-start/--loop-end)")
    p.add_argument("--loop-rank", type=int, default=None)
    p.add_argument("--loop-formula", choices=["interp", "additive"], default="interp",
                   help="interp: exact Exp 01-02 h + alpha*(tmp - h); additive: legacy h + alpha*tmp ablation")
    p.add_argument("--eval-also-t1", action="store_true",
                   help="In train_eval_m1, also evaluate T=1 on the exact same trained checkpoint to isolate inference depth gain")
    p.add_argument("--max-ctx-tokens", type=int, default=5600)
    p.add_argument("--prefill-chunk-size", type=int, default=512)
    p.add_argument("--sink-tokens", type=int, default=32)
    p.add_argument("--local-tokens", type=int, default=32)
    p.add_argument("--block-size", type=int, default=32)
    p.add_argument("--pool-stride", type=int, default=8)
    p.add_argument("--exact-ratio", type=float, default=0.08)
    p.add_argument("--top-heads", type=int, default=4)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--no-eval-full", action="store_true", help="Backward-compatible alias for --eval-kv pool8_only")
    p.add_argument("--save-adapter-dir", default="", help="Optional directory to save trained adapter + loop_wrapper.pt")
    p.add_argument("--load-adapter-dir", default="", help="Directory to load saved adapter + loop_wrapper.pt for --mode eval_saved")
    p.add_argument("--output-json", required=False, default="/content/outputs/exp07_out.json")
    args = p.parse_args(argv)
    if args.adapter_scope is None:
        args.adapter_scope = "loop_only" if args.mode == "train_eval_m1" else "all_layers"
    if args.loop_rank is None:
        args.loop_rank = 0 if args.adapter_scope == "loop_only" else 16
    if args.lora_r < 1 or args.loop_rank < 0 or args.max_ctx_tokens < 1:
        p.error("Invalid rank or context length")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.unit_test:
        run_unit_test()
        return

    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    torch.manual_seed(args.seed)

    eval_path = resolve_eval_file(args)
    eval_full, eval_pool8 = resolve_eval_kv_flags(args)
    tasks = pub.load_tasks(eval_path)
    pack = manifest(tasks)
    if args.eval_preset != "custom" and len(pack) != int(args.eval_preset):
        raise ValueError(f"Preset {args.eval_preset} contains {len(pack)} tasks in {eval_path}")
    if args.eval_preset == "200":
        over_limit = sum(len(task["context"]) > 30000 for task in tasks)
        if over_limit:
            print(f"[audit] {over_limit} contexts exceed 30,000 characters. Check by_truncation.", flush=True)
    print(
        f"[exp07:{args.mode}] preset={args.eval_preset} ({len(tasks)} tasks from {eval_path}) | "
        f"scope={args.adapter_scope} | eval_full={eval_full} eval_pool8={eval_pool8}",
        flush=True,
    )

    model, tokenizer, runtime_meta = rt.load_causal_lm(
        args.model_id,
        precision=args.precision,
        cuda_default="4bit",
        rocm_default="bf16",
        attn_implementation=args.attn_impl,
    )
    eff_precision = str(runtime_meta["precision"])
    result: dict[str, Any] = {
        "mode": args.mode,
        "eval_preset": args.eval_preset,
        "eval_file_resolved": str(eval_path),
        "dataset_sha256": digest(pack),
        "eval_kv": {"full_fp16": eval_full, "pool8_loop2_van": eval_pool8},
        "runtime": runtime_meta,
        "config": vars(args),
    }

    if args.mode == "eval_base":
        model.eval()
        result["eval"] = evaluate_occ4b_on_sealed_tasks(
            model, tokenizer, tasks, eval_full=eval_full, eval_pool8=eval_pool8, args=args, tag=f"base_{args.eval_preset}"
        )
    elif args.mode == "train_eval_ref":
        blocks = parse_loop_blocks(args.loop_blocks, args.loop_start, args.loop_end)
        ref_scope = "loop_only" if args.adapter_scope == "loop_only" else "all_layers"
        model = attach_peft_lora(
            model, r=args.lora_r, alpha=args.lora_r,
            adapter_scope=ref_scope, loop_start=args.loop_start, loop_end=args.loop_end,
            precision=eff_precision, loop_blocks=blocks,
        )
        trainable_audit = verify_trainable_tensors(
            model, adapter_scope=ref_scope, loop_start=args.loop_start,
            loop_end=args.loop_end, loop_rank=0, has_wrapper=False, loop_blocks=blocks,
        )
        train_ex = load_train_examples(Path(args.train_file), tokenizer, args.max_seq_length)
        print(f"[exp07:ref] Tokenized {len(train_ex)} training examples (max_seq={args.max_seq_length}, scope={ref_scope}, blocks={blocks})", flush=True)
        result["train"] = train_adapter(
            model, tokenizer, train_ex, wrapper=None,
            max_steps=args.max_steps, grad_accum=args.grad_accum,
            lr=args.lr, gate_lr=args.gate_lr, seed=args.seed,
        )
        result["train"]["trainable_audit"] = trainable_audit
        if args.save_adapter_dir:
            save_m1_checkpoint(Path(args.save_adapter_dir), model, None, args)
        result["eval"] = evaluate_occ4b_on_sealed_tasks(
            model, tokenizer, tasks, eval_full=eval_full, eval_pool8=eval_pool8, args=args, tag=f"ref_t1_{args.eval_preset}"
        )
    elif args.mode == "train_eval_m1":
        blocks = parse_loop_blocks(args.loop_blocks, args.loop_start, args.loop_end)
        model = attach_peft_lora(
            model, r=args.lora_r, alpha=args.lora_r,
            adapter_scope=args.adapter_scope, loop_start=args.loop_start, loop_end=args.loop_end,
            precision=eff_precision, loop_blocks=blocks,
        )
        wrappers = attach_gated_loop_wrappers(
            model, blocks=blocks,
            num_loops=2, loop_rank=args.loop_rank, loop_formula=args.loop_formula,
        )
        for w in wrappers:
            w.cache_mode = args.loop_cache
        trainable_audit = verify_trainable_tensors(
            model, adapter_scope=args.adapter_scope, loop_start=args.loop_start,
            loop_end=args.loop_end, loop_rank=args.loop_rank, has_wrapper=True, loop_blocks=blocks,
        )
        train_ex = load_train_examples(Path(args.train_file), tokenizer, args.max_seq_length)
        print(f"[exp07:m1] Tokenized {len(train_ex)} training examples (max_seq={args.max_seq_length}, scope={args.adapter_scope}, blocks={blocks}, lora_r={args.lora_r}, loop_rank={args.loop_rank}, formula={args.loop_formula})", flush=True)
        result["train"] = train_adapter(
            model, tokenizer, train_ex, wrapper=wrappers,
            max_steps=args.max_steps, grad_accum=args.grad_accum,
            lr=args.lr, gate_lr=args.gate_lr, seed=args.seed,
        )
        result["train"]["trainable_audit"] = trainable_audit
        if args.save_adapter_dir:
            save_m1_checkpoint(Path(args.save_adapter_dir), model, wrappers, args)
        # Flush training telemetry immediately before eval
        out_path_pre = Path(args.output_json)
        out_path_pre.parent.mkdir(parents=True, exist_ok=True)
        out_path_pre.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        result["eval"] = evaluate_occ4b_on_sealed_tasks(
            model, tokenizer, tasks, eval_full=eval_full, eval_pool8=eval_pool8, args=args,
            tag=f"m1_{args.adapter_scope}_T2_{args.eval_preset}",
        )
        if args.eval_also_t1:
            # Flush T=2 eval before running T=1 ablation on the exact same checkpoint
            out_path_pre.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            for w in wrappers:
                w.active_num_loops = 1
            result["eval_t1"] = evaluate_occ4b_on_sealed_tasks(
                model, tokenizer, tasks, eval_full=eval_full, eval_pool8=eval_pool8, args=args,
                tag=f"m1_{args.adapter_scope}_T1_{args.eval_preset}",
            )
            for w in wrappers:
                w.active_num_loops = 2
    elif args.mode == "eval_saved":
        if not args.load_adapter_dir:
            raise ValueError("--load-adapter-dir is required for --mode eval_saved")
        meta_pre = json.loads((Path(args.load_adapter_dir) / "meta.json").read_text(encoding="utf-8"))
        n_blocks_saved = len(meta_pre.get("loop_blocks") or [[meta_pre.get("loop_start", 16), meta_pre.get("loop_end", 20)]])
        block_depths = parse_block_loops(args.eval_block_loops, n_blocks_saved, default_loops=args.eval_loops) if meta_pre.get("has_wrapper", False) else None
        model, loaded_w, meta = load_m1_checkpoint(
            Path(args.load_adapter_dir), model, eval_loops=args.eval_loops, eval_block_loops=block_depths
        )
        model.eval()
        loaded_wrappers = _as_wrapper_list(loaded_w)
        for w in loaded_wrappers:
            w.cache_mode = args.loop_cache
        result["loaded_meta"] = meta
        result["loaded_block_loops"] = block_depths
        result["loaded_gates"] = _collect_gate_telemetry(loaded_wrappers)
        depth_tag = "-".join(str(d) for d in block_depths) if block_depths and len(block_depths) > 1 else str(args.eval_loops)
        result["eval"] = evaluate_occ4b_on_sealed_tasks(
            model, tokenizer, tasks, eval_full=eval_full, eval_pool8=eval_pool8, args=args,
            tag=f"saved_T{depth_tag}_{args.eval_preset}",
        )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[exp07:{args.mode}] SUMMARY:", json.dumps(result["eval"]["overall"], indent=2), flush=True)
    for st, sd in result["eval"]["by_suite"].items():
        print(f"  {st:22s}: {sd['methods']}", flush=True)
    print(f"[exp07:{args.mode}] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
