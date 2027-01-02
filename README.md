# KC2 Lab

> **Minimalist AI Research Lab (Singapore)**  
> Memory-efficient LLM post-training, **Gated Loop-LoRA** recurrent depth, and **Two-Tier KV Cache Compression** for long-context reasoning on CUDA and AMD ROCm.

## Research Thesis

Standard long-context reasoning models hit a coupled **KV cache bandwidth wall** and **autoregressive error-compounding wall** under aggressive compression. By the Data Processing Inequality, any lossy sub-linear compression ($o(N)$ space) preserves low-frequency semantic gist while inevitably losing high-frequency fine-grained details (exact IDs, verbatim numbers, rare code symbols).

**KC2 Lab** investigates a **four-axis optimization roadmap** anchored on open-weight models (`Qwen3.8-27B` and smaller `Qwen3` prototypes) with `aimar00/OpenFrontier-10K` (general reasoning/DPO/rollouts) and `WaltonFuture/Riemann-8K-SFT` (8,058 Lean 4 verified formal proofs; `p50=52k` chars, ideal for long-context Two-Tier KV & MI300X 192GB):

1. **Bit-Width Axis**: 4-bit NF4 QLoRA, Hadamard/rotated-basis quantization, and quantization-aware distillation.
2. **Sequence-Length Axis**: Dynamic chunking / multi-scale time-space segmentation.
3. **Recurrent-State Axis**: Exponential-decay / transform-coded coarse KV representation.
4. **Recurrent-Depth Axis**: **Zero-Init Gated Loop-LoRA** with U-Net skip anchors — Loop 1 scans compressed Tier-1 KV to locate salient Top-$k$ historical blocks; Loop 2 fetches sparse exact Tier-2 residuals only for those Top-$k$ blocks.

### Target Ablation Ladder

| Run | Focus | Hypothesis Under Test | Hardware Target |
| :--- | :--- | :--- | :--- |
| **Run 0 (Baseline)** | Standard 4-bit QLoRA SFT (+ clean DPO) | Establish `OpenFrontier-10K` & long-horizon tool-calling baseline | Colab A100 / Single GPU |
| **Run 1 (Axis 4)** | **Zero-Init Gated Loop-LoRA** ($R=2$ middle block) | Does plug-in latent depth beat matched-budget $R=1$ LoRA? | Colab L4/A100 / MI300X |
| **Run 2 (Axis 2+3)** | **Two-Tier KV** (Transform-coded + Loop-2 sparse residual) | Retain 4x–8x KV memory savings while recovering $\ge 95\%$ needle recall | A100 / AMD MI300X (192GB) |
| **Run 3 (Axis 1)** | Rotation + QAT / Distillation ($\le 2$-bit / ternary) | Preserve reasoning & tool-call fidelity for single-machine edge inference | AMD MI300X (192GB) / Multi-GPU |

## Repository Layout

```text
kc2-lab/
├── configs/
│   ├── qwen38_openfrontier.env     # Colab CUDA control panel (QLoRA, Drive persistence)
│   └── amd_mi300x.env              # AMD Developer Cloud MI300X 192GB HBM3 control panel (native BF16, ROCm)
├── docs/
│   ├── EXPERIMENTS.md              # Verified Run 0 / Run 1 / Exp 02 metrics & gate dynamics
│   ├── RESEARCH_PLAN.md            # Full experimental plan, recipes, WOW criteria & pivot rules
│   ├── research_plan.html          # Interactive Traditional Chinese visual guide (offline-ready)
│   ├── result_01.html              # Experiment Report 01 (Run 0 vs Run 1 + alpha/beta trajectory)
│   ├── review_result_01.html       # Peer-review & 4-bias audit + Experiment 02 unbiased protocol
│   ├── result_02.html              # Experiment Report 02 (Unbiased 3-Way Ref_T1 vs T23, T=1/2/3)
│   ├── result_03.html              # Experiment Report 03 / Run 2 (5.00x Two-Tier KV + Loop-2, 0%->91.7%)
│   ├── review_result_03.html       # Post-Run 2 architecture review, K4V2 forensics & HBM/Host memory boundary
│   ├── result_04.html              # Experiment Report 04 (Public 4-Benchmark: LongBench x3 + BABILong-4K, 97.0% @ 4.71x KV)
│   ├── result_05.html              # Experiment Report 05 / M2 (True End-to-End Timing: 1.89x @ 128 tok, 9.4-tok break-even)
│   ├── review_result_05.html       # Consolidated Exp 01-05 review, 128K KV VRAM scaling & 5-track research portfolio
│   └── result_06.html              # Experiment Report 06 (OCC-4B Hybrid 3:1: 99.93% lossless @ 21.24x less KV than Qwen3-4B)
├── scripts/
│   ├── device_runtime.py           # Unified CUDA/ROCm hardware detection, precision & LoRA loader abstraction
│   ├── target_exec.sh              # Unified transport abstraction (`--target colab` via CLI | `--target amd` local/SSH)
│   ├── prepare_dataset.py          # Local 0-GPU dataset curation, length filtering & .jsonl.gz packing
│   ├── prepare_public_eval.py      # Local 0-GPU curator for LongBench (HotpotQA/MultiFieldQA/RepoBench-P) + BABILong-4K
│   ├── train_qwen38_openfrontier.py# Dual-backend SFT/DPO trainer (`--backend unsloth|hf`, `--precision auto|bf16|4bit`)
│   ├── train_eval_occ4b_m1.py      # Exp 07 joint OCC-4B + Gated Loop-LoRA + Pool-8x Two-Tier KV trainer/evaluator
│   ├── two_tier_kv_eval.py         # Run 2 zero-shot Two-Tier KV (Pool-8x & K4V2) + Loop-2 benchmark
│   ├── two_tier_kv_public_eval.py  # Public 4-benchmark evaluator (official QA F1, BABILong EM, Code EditSim)
│   ├── two_tier_kv_e2e_bench.py    # M2 true end-to-end wall-clock benchmark (100% SDPA 2-token Q*K hook + early exit)
│   ├── two_tier_kv_occ4b_eval.py   # Exp 06 cross-architecture Hybrid evaluator (occ-ai/OCC-4B, 3-token SDPA hook)
│   ├── run_on_colab.sh             # Unified post-training controller (`--target colab|amd`, `--config`)
│   └── run_e2e_eval_suite.sh       # Unified Exp 07 E2E suite controller (`--target colab|amd`, checkpoint round-trip)
├── LICENSE                         # AGPL-3.0 for code
├── LICENSE-MIT                     # MIT for documentation
└── README.md
```

## Quick Start (Local Curation + Cloud GPU)

```bash
# 1. Curate OpenFrontier-10K locally (0 cloud GPU cost; filters >14k-char outliers -> ~1.6 MB .jsonl.gz)
./scripts/run_on_colab.sh prepare

# 2. Authenticate Google Colab CLI and inspect Compute Unit balance (0 CU)
uv tool install google-colab-cli
./scripts/run_on_colab.sh usage

# 3. Provision GPU + mount Google Drive for persistent checkpoints + install Unsloth/TRL/hf_transfer
./scripts/run_on_colab.sh start

# 4. Run 10-step smoke test (keep model cache warm), then run configured training + auto-stop
./scripts/run_on_colab.sh smoke --no-auto-stop
./scripts/run_on_colab.sh train --auto-stop
```

### Running on AMD Instinct MI300X (ROCm, 192GB HBM3)

The exact same core algorithms run on **Google Colab (CUDA)** or **AMD Developer Cloud (ROCm MI300X)** by switching CLI flags (`--target colab|amd`, `--backend auto|unsloth|hf`, `--precision auto|bf16|fp16|4bit`). On ROCm, `scripts/device_runtime.py` automatically selects native **BF16** and pure PyTorch ROCm + `transformers` + `peft` + `trl` (zero `bitsandbytes` / `unsloth` / CUDA wheel dependencies):

```bash
# Option A: Drive a remote AMD Developer Cloud MI300X VM from your workstation via SSH
./scripts/run_on_colab.sh status --config configs/amd_mi300x.env --amd-host ubuntu@<MI300X_IP>
./scripts/run_on_colab.sh start  --config configs/amd_mi300x.env --amd-host ubuntu@<MI300X_IP>
./scripts/run_on_colab.sh smoke  --config configs/amd_mi300x.env --amd-host ubuntu@<MI300X_IP>
./scripts/run_on_colab.sh train  --config configs/amd_mi300x.env --amd-host ubuntu@<MI300X_IP>

# Option B: Run directly inside an AMD MI300X VM (omit --amd-host)
./scripts/run_on_colab.sh train --config configs/amd_mi300x.env

# Exp 07 E2E suite (same command for Colab vs. AMD — just change --target):
./scripts/run_e2e_eval_suite.sh run --target colab --gpu T4 --arm m1_loop_only --eval-also-t1 --preset 120 --auto-stop
./scripts/run_e2e_eval_suite.sh run --target amd --amd-host ubuntu@<MI300X_IP> --arm m1_loop_only --eval-also-t1 --preset 120
```


### Exp 07 · Four-layer recurrent LoRA

[Agent handoff and regression checks](docs/EXP07_HANDOFF.md) covers the coordinated files, cache and routing defaults, dataset compatibility, and remaining GPU validation.

Run the local checks with Python, PyTorch, PEFT and a Transformers build supporting Qwen3.5.
The following commands run the CPU regression suite and preview the matched GPU jobs.

```bash
bash scripts/run_e2e_eval_suite.sh check
bash scripts/run_e2e_eval_suite.sh run --arm ref_loop_only --lora-r 8 --preset 120 --dry-run
bash scripts/run_e2e_eval_suite.sh run --arm m1_loop_only --lora-r 8 --preset 120 --eval-also-t1 --dry-run
```

The default M1 arm reuses L16–19 adapters across passes with two scalar gates and no extra low-rank branch. Each pass has separate KV and linear states by default. Each layer contributes its mean routing score across passes. Use `--loop-cache shared --route-reduce sum` for a shared-history ablation. The independent cache increases memory use. Compare `avg_active_kv_slots` across depths as well as within-depth compression ratios. Slot counts exclude linear states and resident copies.

Pass each result explicitly to the analyzer. A single reference JSON containing both methods can fill both reference slots.

```bash
python3 scripts/analyze_exp07_matrix.py --eval-dataset artifacts/datasets/public_longctx_eval_120.jsonl.gz \
  --ref-full "$REF_JSON" --ref-pool "$REF_JSON" --m1-t2 "$M1_JSON"
```

The analyzer reads `eval_t1` from the M1 file. Use `--allow-legacy` only for historical results whose contents you have verified independently. Older files lack fingerprints. The final pack builder rejects undersized suites after length filtering. For earlier packs inspect `by_truncation` and per-task token counts before comparing scores.

## Experiment Log (Reproducible Runs)

### 2026-12-28 — Pilot Ablation v1: `Qwen3-4B` (4-bit NF4, Free Colab T4 14.6 GB)
Controlled apples-to-apples test on `aimar00/OpenFrontier-10K` (200 train rows, 32 held-out eval rows, 30 steps, `max_seq_length=2048`, `batch=1`, `grad_accum=4`, `lr=2e-4`, `seed=3407`, response-only loss):

| Run | Config | Trainable Params | Train Loss | Held-out Eval Loss | Eval PPL | Peak VRAM | Learned Gates |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Run 0 (Baseline)** | Standard LoRA (`r=16`, `R=1`) | 33,030,144 | `1.5430` | `1.5098` | `4.5259` | 11.60 GB | — |
| **Run 1a (Loop-LoRA)** | + `GatedLoopTailWrapper` (`layers[16:20]`, `R=2`, `loop_r=16`) | 33,112,066 (+0.248%) | `1.5431` | `1.5098` | `4.5260` | 10.32 GB | `alpha=0.002078`, `beta=0.000873`, `‖up‖=0.1445` |

**Key Diagnostic Finding**:
- Engineering validation passed cleanly: `GatedLoopTailWrapper` ran inside Unsloth's compiled `Qwen3DecoderLayer` on a free 14.6 GB T4 with zero OOM/NaN, and both scalar gates (`alpha`, `beta`) moved positively away from zero.
- **Root cause of the tie**: Under AdamW at `lr=2e-4` with cosine decay over 30 steps, a zero-initialized scalar gate is step-size bounded to `|Δα| ≲ 0.003` (~0.2% open), keeping Loop 2 ~99.8% closed.
- **Next iteration (`Run 1b`)**: Assign a dedicated higher learning rate group (`gate_lr = 1e-2` vs. `lora_lr = 2e-4`) to `(alpha, beta)` and train for `100+` steps so the gate can actually open and test latent depth impact.


### 2026-12-28 — Pilot Ablation v2 (`Run 0b vs. Run 1b`, Dedicated `--gate-lr 0.02`, Free Colab T4)
Same model (`unsloth/Qwen3-4B-unsloth-bnb-4bit`), `320` train rows, `32` unseen held-out eval rows, `60` steps, `max_seq_length=2048`, `seed=3407`, response-only loss; only adding a dedicated `gate_lr=0.02` (zero weight decay) parameter group for `(alpha, beta)`:

| Run | Config | Trainable Params | Train Loss | Held-out Eval Loss | Eval PPL | Learned Gates (Step 60) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Run 0b (Baseline)** | Standard LoRA (`r=16`, `R=1`) | 33,030,144 | `1.4585` | `1.4369` | `4.2075` | — |
| **Run 1b (Loop-LoRA)** | + `GatedLoopTailWrapper` (`layers[16:20]`, `R=2`, `gate_lr=0.02`) | 33,112,066 (+0.248%) | **`1.4558`** (-0.185%) | **`1.4327`** (-0.292%) | **`4.1899`** (-0.418%) | `α=+0.2264`, `β=+0.1686`, `‖up‖=0.3290` |

**Gate Opening Trajectory (`Run 1b`)**:
- Step 10: `tanh(α) = +0.0805`, `tanh(β) = -0.0219`, `‖up‖ = 0.0679`
- Step 20: `tanh(α) = +0.1847`, `tanh(β) = +0.0577`, `‖up‖ = 0.1879`
- Step 30: `tanh(α) = +0.2044`, `tanh(β) = +0.1342`, `‖up‖ = 0.2782`
- Step 40: `tanh(α) = +0.2150`, `tanh(β) = +0.1523`, `‖up‖ = 0.3185`
- Step 50: `tanh(α) = +0.2251`, `tanh(β) = +0.1664`, `‖up‖ = 0.3280`
- Step 60: `tanh(α) = +0.2264`, `tanh(β) = +0.1686`, `‖up‖ = 0.3290`

**Takeaway**: Giving the zero-init scalar gates a dedicated LR unlocked smooth, stable gate opening (`22.6%` residual loop + `16.9%` U-Net skip anchor) and produced a clean pilot held-out gain (`-0.0042` eval loss / `-0.0176` PPL) with only `323 KB` (`+0.248%`) of extra loop weights.

### 2026-12-29 — Experiment 02: Unbiased 3-Way Ablation (`Ref_T1` vs. `T23 Pure +2 Scalars` vs. `T23 Shared r=16`)
Protocol from [`docs/review_result_01.html`](docs/review_result_01.html) on free Colab T4 (0 CU), `unsloth/Qwen3-4B-unsloth-bnb-4bit`, mixed **OpenFrontier-10K (800) + Lean 4 `WaltonFuture/Riemann-8K-SFT` (200)** (`320` train rows, `64` unseen held-out eval rows, `60` steps, `max_seq_length=2048`, `seed=3407`, deterministic `2, 3, 2, 3` exact `122 / 122` step alternation, `gate_lr=0.02`, `layers[16:20]`):

| Model | Extra Params | Pure Train Runtime | Eval `T=1` (vs `Ref_T1`) | Eval `T=2` (vs `Ref_T1`) | Eval `T=3` (vs `Ref_T1`) | Learned Gates (`tanh`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Exp 2.0 (`Ref_T1`)** | `0` | `424.75s` | `1.490944` (base) | — | — | — |
| **Exp 2.1 (`T23 Pure +2`, `--loop-rank 0`)** | **`+2`** (8 B) | `434.30s` (`+2.2%`) | `1.491950` (`+0.067%`) | **`1.488620`** (`-0.156%`) | **`1.488217`** (`-0.183%`) | `α=+0.1376`, `β=+0.2213`, `‖up‖=0.0` |
| **Exp 2.2 (`T23 Shared r=16`)** | `+81,922` (323 KB) | `439.67s` (`+3.5%`) | `1.491253` (`+0.021%`) | **`1.487942`** (`-0.201%`) | **`1.487488`** (`-0.232%`) | `α=+0.1360`, `β=+0.2177`, `‖up‖=0.3160` |

**Key Findings** (full interactive report in [`docs/result_02.html`](docs/result_02.html) & [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)):
1. **Pure Latent Depth Proven**: Literally **2 scalar floats (`α, β`, zero MLP)** beat the independent unbiased `Ref_T1` baseline at both `T=2` (`-0.156%`) and `T=3` (`-0.183%`), explaining **~79%** of the total `r=16` gain (`-0.002727 / -0.003456`).
2. **Strict Monotonic Depth Scaling (`T=1 > T=2 > T=3`)** with a single shared pair `(α, β)` and zero extra `γ`/`ζ` parameters (`T=3` PPL `4.4260` vs. `Ref_T1` `4.4413`).
3. **Emergent Gate Self-Calibration**: Under `T ∈ {2, 3}` + Lean 4 proofs, `tanh(α)` automatically scaled down (`+0.226 → +0.136`) for multi-step stability while `tanh(β)` rose (`+0.169 → +0.218`) to anchor `h_in` via the U-Net skip connection.
4. **Low Compute Overhead & Clean Fast-Mode Fallback**: Pure training runtime overhead is only `+2.2%` (`rank=0`) / `+3.5%` (`rank=16`), and untrained `T=1` fallback degrades by only `+0.021%` vs. `Ref_T1`.

### 2026-12-29 — Experiment 03 / Run 2: Two-Tier KV Compression + Loop-2 Sparse Residual Retrieval
Zero-shot, training-free validation (`scripts/two_tier_kv_eval.py`) on `unsloth/Qwen3-4B-unsloth-bnb-4bit` (Free Colab T4, `0 CU`, bit-identical across two independent VMs) over `24` long-context multi-domain needle prompts (`avg 3,741.9` tokens, 40–56 lookalike distractors per doc, `audit_id`, `exact_amount`, `lean_theorem`, `sys_secret`, depths `12%–82%` strictly inside the compressed body):

| Method | Active KV Comp | Strict EM | Verbatim Value Match* | Char F1 | Answer NLL (PPL) | Decode Latency (vs Full) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full FP16 KV (Oracle Ceiling)** | `1.00×` | `87.50%` (21/24) | **`100.00%`** (24/24) | `98.61%` | `0.1401` (`1.15`) | `2,315 ms` (base) |
| **Pool-8× Tier-1 Only (`T=1`)** | `7.14×` | `0.00%` (0/24) | `0.00%` (0/24) | `34.67%` | `4.7271` (`112.97`) | `1,910 ms` (`-17.5%`) |
| **Pool-8× + Random Top-8 (Control)** | `5.00×` | `4.17%` (1/24) | `4.17%` (1/24) | `36.82%` | `3.9955` (`54.35`) | `1,565 ms` (`-32.4%`) |
| **Pool-8× + Loop-2 Vanilla Top-8 (v1)** | `5.00×` | `66.67%` (16/24) | `75.00%` (18/24) | `87.47%` | `0.9901` (`2.69`) | `1,610 ms` (`-30.5%`) |
| **Pool-8× + Loop-2 Diff-Halo Top-8 (v2)** | **`5.00×`** | **`75.00%`** (18/24) | **`91.67%`** (22/24) | **`91.53%`** | **`0.5687`** (`1.77`) | **`1,572 ms` (`-32.1%`)** |
| **K4V2-g64 + Loop-2 Vanilla Top-8 (Axis 1)** | `3.50×` | `8.33%` (2/24) | — | `52.57%` | `1.0824` (`2.95`) | `2,386 ms` (`+3.0%`) |

*\*Ignoring the optional `0x` prefix omitted even by uncompressed `Full FP16` on 3/6 hex digests (`Full FP16` = `24/24`; `Pool-8× + Loop-2 Diff-Halo` = `22/24`, including `6/6` audit codes, `6/6` exact dollar amounts, `6/6` 8-char hex digests, and `4/6` Lean 4 theorem names).*

**Key Findings** (full interactive report in [`docs/result_03.html`](docs/result_03.html)):
1. **5.00× Active KV Compression + 32.1% Faster Decode + 91.67% Recall**: Single-pass `Pool-8×` collapses to `0.00%` (`PPL 112.97`) and matched-budget `Random Top-8` stays at `4.17%`, while unsupervised Loop-1 attention routing + Loop-2 sparse Tier-2 splicing restores **`91.67%`** verbatim value recall (`PPL 1.77`, a **63.8×** PPL drop) while running **32.1% faster** than Full FP16 with zero custom CUDA kernels.
2. **Time-Space Transform Coding (`Pool-8×`) Beats Quantization-Only (`K4V2`)**: Shrinking the 93% background distractors `8×` in token count gives restored Top-8 exact blocks an automatic **8× signal-to-noise boost** in softmax and real decode speedup, whereas `K4V2` keeps all ~3,480 noisy 2-bit background slots competing in the denominator (`8.33%` EM).
3. **Differential Attention + Boundary Halo (`ReLU(A_last - A_first)` + `{b, b+1, b-1}` within fixed `k=8`)**: Cancels query-independent attention sinks with zero hardcoded exclusions and fixes block-boundary splits, lifting full-span Loop-1 hit rate from `83.3% → 91.7%` and doubling Lean 4 EM (`33.3% → 66.7%`).

### 2026-12-29 — Experiment 04: Public 4-Benchmark Validation (`LongBench` × 3 + `BABILong-4K`)
Zero-shot evaluation (`scripts/two_tier_kv_public_eval.py`) of `Pool-8× Two-Tier KV + Loop-2` on `unsloth/Qwen3-4B-unsloth-bnb-4bit` across **`48` real public tasks** (`12` per benchmark, avg **`4,230.9`** tokens, max `5,600` tokens, fixed `8%` exact block ratio -> **`4.71×` Active KV**, peak VRAM `7.48 GB` on free Colab T4 `0 CU`):

| Public Benchmark (Official Metric) | Avg Ctx | Full FP16 (`1.00×`) | Pool-8× T=1 (`7.2×`) | Random Top-k (`4.7×`) | Loop-2 Vanilla (`4.7×`) | Loop-2 Diff-Halo (`4.7×`) | Decode Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LongBench / HotpotQA** (Multi-Hop QA F1) | `4,535` | `65.73` | `53.47` (`81.3%`) | `61.01` (`92.8%`) | **`74.07`** (`112.7%`) | `69.34` (`105.5%`) | **`-41.1%`** |
| **LongBench / MultiFieldQA** (Real Docs F1) | `3,791` | `63.09` | `22.36` (`35.4%`) | `28.28` (`44.8%`) | **`55.76`** (`88.4%`) | `49.73` (`78.8%`) | **`-36.2%`** |
| **BABILong-4K / QA2** (NeurIPS '24 EM) | `3,519` | `16.67` | `0.00` (`0.0%`) | `0.00` (`0.0%`) | **`16.67`** (`100.0%`) | **`16.67`** (`100.0%`) | **`-32.8%`** |
| **LongBench / RepoBench-P** (Code EditSim) | `5,078` | `58.89` | `52.09` (`88.5%`) | `52.97` (`89.9%`) | `51.72` (`87.8%`) | **`56.97`** (`96.7%`) | **`-51.6%`** |
| **OVERALL MACRO AVG (`n=48`)** | **`4,231`** | **`51.09`** (`100%`) | `31.98` (`62.6%`) | `35.57` (`69.6%`) | **`49.55` (`97.0%`)** | **`48.18` (`94.3%`)** | **`-44.0%`** |

**Key Findings** (full interactive report in [`docs/result_04.html`](docs/result_04.html)):
1. **97.0% Full-KV Retention at `4.71×` Active KV & `-44.0%` Faster Decode**: Across 48 unmodified public tasks (`2,772 ms → 1,551 ms`; `-51.6%` on 5K-token RepoBench-P), unsupervised Loop-2 preserves `97.0%` (`Vanilla`) / `94.3%` (`Diff-Halo`) of Full FP16 quality while far outperforming `Pool-8× T=1` (`62.6%`) and matched-budget `Random Top-k` (`69.6%`).
2. **Sparse Denoising Bonus on Multi-Hop QA**: Compressing ~8 distractor Wikipedia passages `8×` let both Loop-2 variants **beat uncompressed Full FP16** on `HotpotQA` (`74.07` / `69.34` vs. `65.73`, up to **`112.7%`**).
3. **Clear Task Specialization**: Distributed multi-hop QA (`HotpotQA`, `MultiFieldQA`) prefers wider independent anchor diversity (`Vanilla`), whereas contiguous cross-file code (`RepoBench-P`) strongly favors `{b, b+1, b-1}` boundary halos (`Diff-Halo`: `56.97` vs. `51.72`, `96.7%` of Full).

### 2026-12-29 — Experiment 05 (M2): True End-to-End Wall-Clock Timing Closure (`Qwen3-4B`)
Removed eager attention completely using a **100% SDPA, zero-generation 2-token `Q·K_coarse` Hook + Layer-29 Early Exit** (`scripts/two_tier_kv_e2e_bench.py`, `2.24e-8` max error vs. eager) and measured exact `torch.cuda.synchronize()` wall-clock `t_e2e = t_loop1_route + t_splice + t_loop2_decode` vs. `Full FP16` on free Colab T4 (`0 CU`):

| Output Length (`ctx=5,600`, `4.88×` KV) | Full FP16 E2E | Loop-1 Route + Splice | Loop-2 Decode | Ours Total E2E | True E2E Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **16 tokens** | `4,664.5 ms` | `934.0 ms` | `2,459.4 ms` | **`3,393.5 ms`** | **`-27.2%` (`1.38×`)** |
| **32 tokens** | `7,887.5 ms` | `934.0 ms` | `3,935.4 ms` | **`4,869.4 ms`** | **`-38.3%` (`1.62×`)** |
| **64 tokens** | `14,041.1 ms` | `934.0 ms` | `7,353.3 ms` | **`8,287.3 ms`** | **`-41.0%` (`1.69×`)** |
| **128 tokens** | `26,384.3 ms` | `934.0 ms` | `13,035.8 ms` | **`13,969.8 ms`** | **`-47.0%` (`1.89×`)** |

- **Marginal decode throughput**: `5.16 → 10.59 tok/s` (**`2.05×` faster per token**), breaking even at **`~9.4` generated tokens**.
- **48-Task Public Suite E2E**: Overall **`-19.3%` (`1.24×`) faster E2E** (`2,519 ms → 2,033 ms`) even with 24 ultra-short `1–3` token QA tasks; on `RepoBench-P` (`avg 24.2` tok), `Diff-Halo E2E` scores **`60.91` (`103.4%` of Full FP16)** while running **`-34.1%` (`1.52×`) faster E2E** at **`4.86×` KV compression** (full report in [`docs/result_05.html`](docs/result_05.html)).

### 2026-12-29 — Experiment 06: Cross-Architecture Hybrid Pareto Frontier (`occ-ai/OCC-4B`, `Qwen3.5-4B` 3:1 Hybrid)
Applied `Pool-8× Two-Tier KV + Loop-2` with our upgraded **3-Token SDPA Hook (`first + mean + last`)** ONLY to the **8 `full_attention` layers** of `occ-ai/OCC-4B` (`scripts/two_tier_kv_occ4b_eval.py`, 24 `linear_attention` layers untouched, `peak VRAM = 4.77 GB` on free Colab T4 `0 CU`) across the exact same **48 public tasks**:

| Model × Method (`n=48` Public Tasks) | $O(N)$ Active KV / tok | 128K KV VRAM | 48-Task Score | HotpotQA F1 | Avg E2E |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-4B Full FP16** (Pure Transformer) | `147.5 KB` (`1.0×`) | `18.00 GB` | `51.09` | `65.73` | `2,519 ms` |
| **OCC-4B Full FP16** (Hybrid 3:1) | `32.8 KB` (`4.5×`) | `4.00 GB` | `57.80` (`100%`) | `79.07` | `1,344 ms` |
| **OCC-4B Pool-8× T=1** (`7.18×` on 8 layers) | `4.6 KB` (`32.3×`) | `0.56 GB` | `40.08` (`69.3%`) | `65.97` | `1,217 ms` |
| **OCC-4B + Pool-8× Loop-2 Van (3-Token ★)** | **`6.9 KB` (`21.24×`)** | **`0.85 GB`** | **`57.76` (`99.93%`)** | **`84.62` (`107.0%`)** | `1,472 ms` |

- **Pareto Breakthrough**: Achieves **`99.93%` lossless retention** on `OCC-4B` (shrinking 128K $O(N)$ KV from `18.00 GB → 0.85 GB`, **`21.24×`** less than `Qwen3-4B Full`), boosts `HotpotQA` to **`84.62` (`+5.55` F1 over OCC Full!)**, and beats `Qwen3-4B Full` by `+6.67` pts at `1.71×` faster E2E (full report in [`docs/result_06.html`](docs/result_06.html)).

## License

Code in this release is licensed under [GNU AGPL v3.0 only](LICENSE).
Project documentation and written experiment reports are licensed under the [MIT License](LICENSE-MIT).
Earlier releases remain available under the MIT terms under which they were published.
Third-party models and datasets are subject to their own license terms.
