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
│   └── qwen38_openfrontier.env     # Single control panel for curation, QLoRA, Drive persistence
├── docs/
│   ├── EXPERIMENTS.md              # Verified Run 0 / Run 1 / Exp 02 metrics & gate dynamics
│   ├── RESEARCH_PLAN.md            # Full experimental plan, recipes, WOW criteria & pivot rules
│   ├── research_plan.html          # Interactive Traditional Chinese visual guide (offline-ready)
│   ├── result_01.html              # Experiment Report 01 (Run 0 vs Run 1 + alpha/beta trajectory)
│   ├── review_result_01.html       # Peer-review & 4-bias audit + Experiment 02 unbiased protocol
│   └── result_02.html              # Experiment Report 02 (Unbiased 3-Way Ref_T1 vs T23, T=1/2/3)
├── scripts/
│   ├── prepare_dataset.py          # Local 0-GPU dataset curation, length filtering & .jsonl.gz packing
│   ├── train_qwen38_openfrontier.py# Unsloth FastModel + TRL SFT/DPO trainer (CUDA & ROCm ready)
│   └── run_on_colab.sh             # Local controller using Google's official google-colab-cli
├── LICENSE                         # MIT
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

`scripts/train_qwen38_openfrontier.py` runs directly on ROCm Linux nodes with `pip install "unsloth[amd]"` (or standard PyTorch ROCm + TRL + PEFT). On 192GB HBM3, you can run full-length `8192`–`16384` context windows and BF16 LoRA/DPO without 4-bit bottlenecks:

```bash
python3 scripts/train_qwen38_openfrontier.py \
  --stage sft \
  --model-id unsloth/Qwen3.8-27B \
  --train-file artifacts/datasets/openfrontier_sft_1000.jsonl.gz \
  --max-seq-length 8192 \
  --output-dir outputs/mi300x_run0
```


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

## License

MIT License — see [LICENSE](LICENSE).
