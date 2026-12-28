# KC2 Lab

> **Minimalist AI Research Lab (Singapore)**  
> Memory-efficient LLM post-training, **Gated Loop-LoRA** recurrent depth, and **Two-Tier KV Cache Compression** for long-context reasoning on CUDA and AMD ROCm.

## Research Thesis

Standard long-context reasoning models hit a coupled **KV cache bandwidth wall** and **autoregressive error-compounding wall** under aggressive compression. By the Data Processing Inequality, any lossy sub-linear compression ($o(N)$ space) preserves low-frequency semantic gist while inevitably losing high-frequency fine-grained details (exact IDs, verbatim numbers, rare code symbols).

**KC2 Lab** investigates a **four-axis optimization roadmap** anchored on open-weight models (`Qwen3.8-27B` and smaller `Qwen3` prototypes) and `aimar00/OpenFrontier-10K`:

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
│   ├── RESEARCH_PLAN.md            # Full experimental plan, recipes, WOW criteria & pivot rules
│   └── research_plan.html          # Interactive Traditional Chinese visual guide (offline-ready)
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

## License

MIT License — see [LICENSE](LICENSE).
