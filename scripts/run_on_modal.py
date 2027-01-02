#!/usr/bin/env python3
"""Serverless GPU runner for KC2 Lab post-training on Modal.

Reuses `configs/qwen38_openfrontier.env` and `scripts/train_qwen38_openfrontier.py`
with per-second billing, persistent Hugging Face & run Volumes, automatic local
dataset upload (0 GPU seconds), and automatic adapter bundle download.

Prerequisites:
  1. Set a Workspace Spend Limit in Modal Dashboard -> Usage & Billing.
  2. Authenticate once locally:
       uv run --with modal modal setup
  3. (Optional) Create a Modal Secret if pushing to Hugging Face Hub:
       uv run --with modal modal secret create kc2-hf-token HF_TOKEN=hf_xxx

Usage:
  # 10-step smoke test (default GPU: A100-40GB, default timeout: 3600s)
  uv run --with modal modal run scripts/run_on_modal.py --mode smoke

  # Full configured training on A100-80GB or L40S
  MODAL_GPU=L40S uv run --with modal modal run scripts/run_on_modal.py --mode train

  # Forward extra flags to train_qwen38_openfrontier.py (e.g. Gated Loop-LoRA)
  MODAL_GPU=L4 uv run --with modal modal run scripts/run_on_modal.py \\
    --mode train \\
    --extra-args "--model-id unsloth/Qwen3-4B-unsloth-bnb-4bit --num-loops 2 --eval-samples 32"
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
TRAIN_SCRIPT = SCRIPT_DIR / "train_qwen38_openfrontier.py"
DEVICE_RUNTIME_SCRIPT = SCRIPT_DIR / "device_runtime.py"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "qwen38_openfrontier.env"
LOCAL_OUT_DIR = REPO_ROOT / "artifacts" / "modal_posttrain"

MODAL_APP_NAME = os.environ.get("MODAL_APP_NAME", "kc2-lab-posttrain")
MODAL_GPU = os.environ.get("MODAL_GPU", "A100-40GB")
MODAL_TIMEOUT_SEC = int(os.environ.get("MODAL_TIMEOUT_SEC", "3600"))
MODAL_HF_SECRET = os.environ.get("MODAL_HF_SECRET", "").strip()

HF_CACHE_MOUNT = "/root/.cache/huggingface"
RUNS_MOUNT = "/vol/runs"
REMOTE_TRAIN_SCRIPT = "/root/train_qwen38_openfrontier.py"
REMOTE_DEVICE_RUNTIME = "/root/device_runtime.py"

hf_cache_vol = modal.Volume.from_name("kc2-hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("kc2-lab-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .uv_pip_install(
        "unsloth",
        "trl",
        "peft",
        "bitsandbytes",
        "accelerate",
        "datasets",
        "huggingface_hub",
        "hf_transfer",
        "sentencepiece",
        "protobuf",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_MOUNT,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": "/root",
        }
    )
    .add_local_file(str(TRAIN_SCRIPT), remote_path=REMOTE_TRAIN_SCRIPT)
    .add_local_file(str(DEVICE_RUNTIME_SCRIPT), remote_path=REMOTE_DEVICE_RUNTIME)
)

app = modal.App(MODAL_APP_NAME)
_SECRETS = [modal.Secret.from_name(MODAL_HF_SECRET)] if MODAL_HF_SECRET else []


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE pairs from a shell-style .env file."""
    if not path.is_file():
        return {}
    cfg: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if val and val[0] in ('"', "'"):
            quote = val[0]
            end_idx = val.find(quote, 1)
            val = val[1:end_idx] if end_idx != -1 else val[1:]
        else:
            val = val.split("#", 1)[0].strip()
        cfg[key] = val
    return cfg


def resolve_local_path(raw: str) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else (REPO_ROOT / p)


@app.function(
    image=image,
    gpu=MODAL_GPU,
    timeout=MODAL_TIMEOUT_SEC,
    volumes={
        HF_CACHE_MOUNT: hf_cache_vol,
        RUNS_MOUNT: runs_vol,
    },
    secrets=_SECRETS,
)
def run_training_job(train_args: list[str]) -> dict[str, object]:
    """Execute train_qwen38_openfrontier.py inside a GPU container and commit Volumes."""
    t0 = time.monotonic()
    cmd = [sys.executable, REMOTE_TRAIN_SCRIPT, *train_args]
    print("+", " ".join(shlex.quote(c) for c in cmd), flush=True)
    rc = 1
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
    finally:
        # Always persist downloaded HF weights and any saved checkpoints/bundles.
        hf_cache_vol.commit()
        runs_vol.commit()

    elapsed_sec = round(time.monotonic() - t0, 1)
    if rc != 0:
        raise RuntimeError(f"Training exited with status {rc} after {elapsed_sec}s")
    return {"exit_code": rc, "elapsed_sec": elapsed_sec}


def build_train_args(
    cfg: dict[str, str],
    mode: str,
    run_name: str,
    remote_train_file: str,
    extra_args: list[str],
) -> tuple[list[str], str]:
    """Build CLI arguments for train_qwen38_openfrontier.py and return (args, bundle_rel_path)."""
    stage = cfg.get("STAGE", "sft")
    model_id = cfg.get("MODEL_ID", "unsloth/Qwen3.8-27B-unsloth-bnb-4bit")
    dataset_id = cfg.get("DATASET_ID", "aimar00/OpenFrontier-10K")
    lora_r = cfg.get("LORA_R", "16")
    lora_alpha = cfg.get("LORA_ALPHA", "16")

    output_dir = f"{RUNS_MOUNT}/{run_name}"
    bundle_rel = f"{run_name}/adapter_bundle.tar.gz"
    bundle_abs = f"{RUNS_MOUNT}/{bundle_rel}"

    if mode == "smoke":
        args = [
            "--stage", stage,
            "--model-id", model_id,
            "--dataset-id", dataset_id,
            "--output-dir", output_dir,
            "--max-samples", "64",
            "--max-steps", "10",
            "--max-seq-length", "2048",
            "--batch-size", "1",
            "--grad-accum", "4",
            "--lora-r", lora_r,
            "--lora-alpha", lora_alpha,
            "--logging-steps", "1",
            "--save-steps", "10",
            "--bundle-path", bundle_abs,
        ]
    elif mode == "train":
        args = [
            "--stage", stage,
            "--model-id", model_id,
            "--dataset-id", dataset_id,
            "--output-dir", output_dir,
            "--max-seq-length", cfg.get("MAX_SEQ_LENGTH", "4096"),
            "--max-steps", cfg.get("MAX_STEPS", "-1"),
            "--num-epochs", cfg.get("NUM_EPOCHS", "1.0"),
            "--batch-size", cfg.get("BATCH_SIZE", "1"),
            "--grad-accum", cfg.get("GRAD_ACCUM", "8"),
            "--lora-r", lora_r,
            "--lora-alpha", lora_alpha,
            "--save-steps", cfg.get("SAVE_STEPS", "50"),
            "--logging-steps", cfg.get("LOGGING_STEPS", "5"),
            "--bundle-path", bundle_abs,
        ]
        if cfg.get("ADAPTER_PATH"):
            args.extend(["--adapter-path", cfg["ADAPTER_PATH"]])
        if cfg.get("RESUME_FROM_CHECKPOINT"):
            args.extend(["--resume-from-checkpoint", cfg["RESUME_FROM_CHECKPOINT"]])
        if cfg.get("LEARNING_RATE"):
            args.extend(["--lr", cfg["LEARNING_RATE"]])
        if cfg.get("RESPONSES_ONLY", "1") == "1":
            args.append("--responses-only")
        else:
            args.append("--no-responses-only")
        if cfg.get("HF_PUSH_REPO"):
            args.extend(["--hf-push-repo", cfg["HF_PUSH_REPO"]])
        if cfg.get("EXPORT_GGUF"):
            args.extend(["--export-gguf", cfg["EXPORT_GGUF"]])
    else:
        raise ValueError(f"Unsupported --mode {mode!r}; choose 'smoke' or 'train'.")

    if remote_train_file:
        args.extend(["--train-file", remote_train_file])
    args.extend(extra_args)
    return args, bundle_rel


def download_bundle(bundle_rel: str, run_name: str) -> Path:
    """Stream adapter_bundle.tar.gz from Modal Volume to local artifacts and extract."""
    ts = time.strftime("%Y%m%d-%H%M%S")
    dest_dir = LOCAL_OUT_DIR / f"{run_name}-{ts}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive_path = dest_dir / "adapter_bundle.tar.gz"

    print(f"[modal] downloading volume:{bundle_rel} -> {archive_path}", flush=True)
    with archive_path.open("wb") as fh:
        for chunk in runs_vol.read_file(bundle_rel):
            fh.write(chunk)

    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=dest_dir, filter="data")

    adapter_dir = dest_dir / "final_adapter"
    print(f"[local] extracted adapter to {adapter_dir}", flush=True)
    return adapter_dir


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    config: str = str(DEFAULT_CONFIG),
    data: str = "",
    run_tag: str = "",
    extra_args: str = "",
    pull: bool = True,
) -> None:
    cfg = parse_env_file(Path(config))
    session = cfg.get("COLAB_SESSION", "kc2-qwen38-openfrontier")
    stage = cfg.get("STAGE", "sft")
    suffix = run_tag.strip() or (mode if mode == "smoke" else stage)
    run_name = f"{session}_{suffix}"

    # Upload pre-curated local dataset to Volume before spawning GPU (0 GPU seconds).
    local_data_raw = data or cfg.get("LOCAL_CURATED_DATA", "")
    local_data = resolve_local_path(local_data_raw)
    remote_train_file = ""
    if local_data is not None and local_data.is_file():
        vol_data_rel = f"datasets/{local_data.name}"
        print(
            f"[modal] uploading curated dataset {local_data} -> volume:{vol_data_rel} (0 GPU sec)",
            flush=True,
        )
        with runs_vol.batch_upload(force=True) as batch:
            batch.put_file(str(local_data), f"/{vol_data_rel}")
        remote_train_file = f"{RUNS_MOUNT}/{vol_data_rel}"
    else:
        print(
            f"[modal] local curated dataset not found ({local_data}); "
            f"container will load {cfg.get('DATASET_ID', 'aimar00/OpenFrontier-10K')} from HF Hub",
            flush=True,
        )

    parsed_extra = shlex.split(extra_args) if extra_args.strip() else []
    train_args, bundle_rel = build_train_args(
        cfg=cfg,
        mode=mode,
        run_name=run_name,
        remote_train_file=remote_train_file,
        extra_args=parsed_extra,
    )

    print(
        f"[modal] launching mode={mode} gpu={MODAL_GPU} timeout={MODAL_TIMEOUT_SEC}s "
        f"run={run_name}",
        flush=True,
    )
    result = run_training_job.remote(train_args)
    print(f"[modal] completed: {result}", flush=True)

    if pull:
        download_bundle(bundle_rel, run_name)
