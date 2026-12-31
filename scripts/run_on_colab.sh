#!/usr/bin/env bash
# Unified controller for running KC2 Lab post-training on EITHER Google Colab
# (`--target colab`) OR AMD Developer Cloud (`--target amd`, Instinct MI300X ROCm
# locally or via SSH), driven by `configs/qwen38_openfrontier.env` / `configs/amd_mi300x.env`.
#
# Usage:
#   ./scripts/run_on_colab.sh prepare
#   ./scripts/run_on_colab.sh start  [--target colab|amd] [--amd-host USER@HOST]
#   ./scripts/run_on_colab.sh smoke  [--target colab|amd] [--config configs/amd_mi300x.env]
#   ./scripts/run_on_colab.sh train  [--target colab|amd] [--config configs/amd_mi300x.env]
#   ./scripts/run_on_colab.sh pull   [--target colab|amd]
#   ./scripts/run_on_colab.sh status [--target colab|amd]
#   ./scripts/run_on_colab.sh stop   [--target colab|amd]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/train_qwen38_openfrontier.py"
RUNTIME_SCRIPT="${SCRIPT_DIR}/device_runtime.py"
PREP_SCRIPT="${SCRIPT_DIR}/prepare_dataset.py"
CONFIG_FILE="${COLAB_CONFIG:-${REPO_ROOT}/configs/qwen38_openfrontier.env}"

# shellcheck source=target_exec.sh
source "${SCRIPT_DIR}/target_exec.sh"

# Defaults (overridden by config .env, then by CLI flags)
TARGET="${TARGET:-colab}"
BACKEND="auto"
PRECISION="auto"
DRY_RUN="0"

COLAB_SESSION="kc2-qwen38-openfrontier"
COLAB_GPU="A100"
COLAB_HIGH_MEM="1"
MOUNT_DRIVE="1"
DRIVE_WORK_DIR="/content/drive/MyDrive/kc2_lab"
AUTO_STOP="1"

STAGE="sft"
DATASET_ID="aimar00/OpenFrontier-10K"
PREP_MAX_SAMPLES="1000"
PREP_MIN_CHARS="64"
PREP_MAX_CHARS="14000"
PREP_SEED="3407"
EXTRA_TRACES_GLOB=""
LOCAL_CURATED_DATA="artifacts/datasets/openfrontier_sft_1000.jsonl.gz"

MODEL_ID="unsloth/Qwen3.8-27B-unsloth-bnb-4bit"
ADAPTER_PATH=""
RESUME_FROM_CHECKPOINT="auto"
MAX_SEQ_LENGTH="4096"
MAX_STEPS="-1"
NUM_EPOCHS="1.0"
BATCH_SIZE="1"
GRAD_ACCUM="8"
LEARNING_RATE=""
LORA_R="16"
LORA_ALPHA="16"
SAVE_STEPS="50"
LOGGING_STEPS="5"
RESPONSES_ONLY="1"
HF_PUSH_REPO=""
EXPORT_GGUF=""

if [[ -f "${CONFIG_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${CONFIG_FILE}"
fi

LOCAL_OUT_DIR="${REPO_ROOT}/artifacts/colab_posttrain"

refresh_remote_paths() {
  WORK_DIR="$(target_work_dir)"
  REMOTE_SCRIPT="${WORK_DIR}/train_qwen38_openfrontier.py"
  REMOTE_RUNTIME="${WORK_DIR}/device_runtime.py"
  REMOTE_DATA="${WORK_DIR}/curated_dataset.jsonl.gz"
  REMOTE_BUNDLE="${WORK_DIR}/outputs/adapter_bundle.tar.gz"
}

usage() {
  cat <<'EOF'
Usage: run_on_colab.sh <command> [options]

Unified Colab / AMD Developer Cloud post-training controller.
Reads configs/qwen38_openfrontier.env by default (pass --config configs/amd_mi300x.env or --target amd for AMD MI300X).

Commands:
  prepare             Curate & pack dataset locally (0 GPU cost) -> .jsonl.gz
  usage               [Colab] Sign in via OAuth2 and check Compute Unit balance
  start               Provision/prepare GPU target and install target-appropriate packages
  smoke               Run a fast 10-step sanity check (64 rows, 2048 seq len)
  train               Run configured post-training (auto-uploads LOCAL_CURATED_DATA if present)
  pull                Download adapter_bundle.tar.gz and extract locally
  status              Show GPU status (nvidia-smi on Colab; amd-smi/rocm-smi on AMD)
  stop                Stop Colab VM (or print reminder on AMD Developer Cloud)

Target & Controller flags:
  --target colab|amd  Execution backend (default: colab)
  --amd-host HOST     AMD MI300X SSH target (e.g. ubuntu@<ip>); omit or 'local' to run directly on AMD VM
  --amd-work-dir DIR  Working directory on AMD VM (default: kc2_work)
  --amd-ssh-key PATH  Optional SSH private key path for AMD host
  --amd-ssh-port PORT Optional SSH port for AMD host
  --backend TYPE      Training loader backend: auto | unsloth | hf
  --precision TYPE    Model precision: auto | bf16 | fp16 | 4bit
  --model-id ID       Override MODEL_ID
  --config FILE       Path to alternative .env config file (e.g. configs/amd_mi300x.env)
  --session NAME      Override COLAB_SESSION
  --gpu TYPE          Override COLAB_GPU (L4 | A100 | H100; Colab only)
  --data FILE         Override LOCAL_CURATED_DATA to upload
  --no-drive          Skip Google Drive mount / checkpoint persistence
  --no-high-mem       Do not request high-RAM shape (Colab only)
  --auto-stop         Pull bundle and stop VM after smoke/train
  --no-auto-stop      Keep VM running after smoke/train
  --dry-run           Print exact target and training command without executing

Any unrecognized flags during 'smoke' or 'train' are forwarded directly to train_qwen38_openfrontier.py.
EOF
}

resolve_local_path() {
  local p="$1"
  if [[ -z "${p}" ]]; then
    echo ""
  elif [[ "${p}" == /* ]]; then
    echo "${p}"
  else
    echo "${REPO_ROOT}/${p}"
  fi
}

remote_output_dir() {
  local run_tag="$1"
  if [[ "${TARGET}" == "colab" && "${MOUNT_DRIVE}" == "1" ]]; then
    echo "${DRIVE_WORK_DIR}/runs/${COLAB_SESSION}_${run_tag}"
  else
    echo "${WORK_DIR}/outputs/${COLAB_SESSION}_${run_tag}"
  fi
}

run_local_prepare() {
  local out_path
  out_path="$(resolve_local_path "${LOCAL_CURATED_DATA}")"
  local -a prep_args=(
    --stage "${STAGE}"
    --dataset-id "${DATASET_ID}"
    --output "${out_path}"
    --max-samples "${PREP_MAX_SAMPLES}"
    --min-chars "${PREP_MIN_CHARS}"
    --max-chars "${PREP_MAX_CHARS}"
    --seed "${PREP_SEED}"
  )
  if [[ -n "${EXTRA_TRACES_GLOB}" ]]; then
    prep_args+=(--extra-traces "${EXTRA_TRACES_GLOB}")
  fi

  echo "[local] curating dataset (0 GPU cost) -> ${out_path}"
  if command -v uv >/dev/null 2>&1; then
    (cd "${REPO_ROOT}" && uv run --with datasets python "${PREP_SCRIPT}" "${prep_args[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
  else
    (cd "${REPO_ROOT}" && python3 "${PREP_SCRIPT}" "${prep_args[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
  fi
}

run_remote_install() {
  if [[ "${TARGET}" == "colab" ]]; then
    echo "[colab] installing Unsloth, TRL, PEFT, BitsAndBytes, hf_transfer on '${COLAB_SESSION}'..."
    target_exec_python "${COLAB_SESSION}" 0 <<'PY'
import os, subprocess, sys

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
cmds = [
    [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "pip"],
    [
        sys.executable, "-m", "pip", "install", "-q", "--no-deps",
        "bitsandbytes", "accelerate", "xformers", "peft", "trl", "triton", "cut_cross_entropy",
    ],
    [
        sys.executable, "-m", "pip", "install", "-q",
        "unsloth", "datasets", "huggingface_hub", "hf_transfer", "sentencepiece", "protobuf",
    ],
]
for cmd in cmds:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)

import torch
print(
    f"[ready] torch={torch.__version__} cuda={torch.cuda.is_available()} "
    f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
    flush=True,
)
PY
  else
    echo "[amd] installing pure-Python HF/PEFT/TRL stack (preserving system PyTorch ROCm) on '${AMD_HOST:-local}'..."
    target_exec_python "${COLAB_SESSION}" 0 <<'PY'
import os, subprocess, sys

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
cmd = [
    sys.executable, "-m", "pip", "install", "-q",
    "transformers", "accelerate", "peft", "trl", "datasets",
    "huggingface_hub", "hf_transfer", "sentencepiece", "protobuf",
]
print("+", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
if proc.wait() != 0:
    raise subprocess.CalledProcessError(proc.returncode, cmd)

import torch
print(
    f"[ready] torch={torch.__version__} hip={getattr(torch.version, 'hip', None)} "
    f"available={torch.cuda.is_available()} "
    f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
    flush=True,
)
PY
  fi
}

upload_script_and_data() {
  target_prepare_workdir "${COLAB_SESSION}"
  echo "[${TARGET}] uploading ${RUNTIME_SCRIPT} -> ${REMOTE_RUNTIME}"
  target_upload "${COLAB_SESSION}" "${RUNTIME_SCRIPT}" "${REMOTE_RUNTIME}"
  echo "[${TARGET}] uploading ${TRAIN_SCRIPT} -> ${REMOTE_SCRIPT}"
  target_upload "${COLAB_SESSION}" "${TRAIN_SCRIPT}" "${REMOTE_SCRIPT}"

  UPLOADED_DATA=""
  local local_data_abs
  local_data_abs="$(resolve_local_path "${LOCAL_CURATED_DATA}")"
  if [[ -n "${local_data_abs}" && -f "${local_data_abs}" ]]; then
    echo "[${TARGET}] uploading curated local dataset ${local_data_abs} -> ${REMOTE_DATA}"
    target_upload "${COLAB_SESSION}" "${local_data_abs}" "${REMOTE_DATA}"
    UPLOADED_DATA="${REMOTE_DATA}"
  else
    echo "[${TARGET}] no local curated file at '${local_data_abs}'; target will load ${DATASET_ID} directly from HF Hub"
  fi
}

run_remote_training() {
  local -a train_args=("$@")

  if [[ "${DRY_RUN}" == "1" ]]; then
    local local_data_abs
    local_data_abs="$(resolve_local_path "${LOCAL_CURATED_DATA}")"
    if [[ -n "${local_data_abs}" && -f "${local_data_abs}" ]]; then
      train_args+=(--train-file "${REMOTE_DATA}")
    fi
    echo "[dry-run] target=${TARGET} host=${AMD_HOST:-local} work_dir=${WORK_DIR}"
    echo "[dry-run] python3 ${REMOTE_SCRIPT} ${train_args[*]}"
    return 0
  fi

  upload_script_and_data
  if [[ -n "${UPLOADED_DATA}" ]]; then
    train_args+=(--train-file "${UPLOADED_DATA}")
  fi

  local args_json
  args_json="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${train_args[@]}")"
  local hf_token_json
  hf_token_json="$(python3 -c 'import json, os; print(json.dumps(os.environ.get("HF_TOKEN", "")))')"

  echo "[${TARGET}] executing training (${AMD_HOST:-${COLAB_SESSION}}) with args: ${args_json}"
  target_exec_python "${COLAB_SESSION}" 0 <<PY
import os, subprocess, sys

work_dir = os.path.expanduser("${WORK_DIR}")
remote_script = os.path.join(work_dir, "train_qwen38_openfrontier.py")

env = os.environ.copy()
env["HF_XET_HIGH_PERFORMANCE"] = "1"
env["PYTHONPATH"] = work_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
hf_token = ${hf_token_json}
if hf_token:
    env["HF_TOKEN"] = hf_token

cmd = [sys.executable, remote_script, *${args_json}]
print("+", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise subprocess.CalledProcessError(rc, cmd)
PY
}

pull_bundle() {
  local ts
  ts="$(date +%Y%m%d-%H%M%S)"
  local dest_dir="${LOCAL_OUT_DIR}/${COLAB_SESSION}-${ts}"
  mkdir -p "${dest_dir}"
  local local_archive="${dest_dir}/adapter_bundle.tar.gz"

  echo "[${TARGET}] downloading ${REMOTE_BUNDLE} -> ${local_archive}"
  target_download "${COLAB_SESSION}" "${REMOTE_BUNDLE}" "${local_archive}"
  tar -xzf "${local_archive}" -C "${dest_dir}"
  echo "[local] extracted adapter to ${dest_dir}/final_adapter"
  ls -lh "${dest_dir}/final_adapter"
}

stop_session() {
  target_stop_session "${COLAB_SESSION}"
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

case "$1" in
  -h|--help|help)
    usage
    exit 0
    ;;
esac

CMD="$1"
shift

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  if target_parse_flag "$@"; then
    shift "${TARGET_FLAG_SHIFT}"
    continue
  fi
  case "$1" in
    --config)
      require_opt_value "$1" "$#"
      CONFIG_FILE="$2"
      # shellcheck disable=SC1090
      source "${CONFIG_FILE}"
      shift 2 # consume flag + value
      ;;
    --backend)
      require_opt_value "$1" "$#"
      BACKEND="$2"
      shift 2
      ;;
    --precision)
      require_opt_value "$1" "$#"
      PRECISION="$2"
      shift 2
      ;;
    --model-id)
      require_opt_value "$1" "$#"
      MODEL_ID="$2"
      shift 2
      ;;
    --session)
      require_opt_value "$1" "$#"
      COLAB_SESSION="$2"
      shift 2
      ;;
    --gpu)
      require_opt_value "$1" "$#"
      COLAB_GPU="$2"
      shift 2
      ;;
    --data)
      require_opt_value "$1" "$#"
      LOCAL_CURATED_DATA="$2"
      shift 2
      ;;
    --no-drive)
      MOUNT_DRIVE="0"
      shift
      ;;
    --no-high-mem)
      COLAB_HIGH_MEM="0"
      shift
      ;;
    --auto-stop)
      AUTO_STOP="1"
      shift
      ;;
    --no-auto-stop)
      AUTO_STOP="0"
      shift
      ;;
    --dry-run)
      DRY_RUN="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

refresh_remote_paths

case "${CMD}" in
  prepare)
    run_local_prepare
    exit 0
    ;;
esac

if [[ "${DRY_RUN}" != "1" ]]; then
  target_require
else
  target_validate
fi

case "${CMD}" in
  usage|login)
    if [[ "${TARGET}" == "colab" ]]; then
      colab usage
    else
      echo "[amd] billing/credits are managed in AMD Developer Cloud console (no CLI usage command)."
    fi
    ;;
  start)
    if [[ "${TARGET}" == "colab" ]]; then
      NEW_FLAGS=(-s "${COLAB_SESSION}" --gpu "${COLAB_GPU}")
      if [[ "${COLAB_HIGH_MEM}" == "1" ]]; then
        NEW_FLAGS+=(--high-mem)
      fi
      echo "[colab] provisioning session '${COLAB_SESSION}' (gpu=${COLAB_GPU}, high_mem=${COLAB_HIGH_MEM})..."
      colab new "${NEW_FLAGS[@]}"
      if [[ "${MOUNT_DRIVE}" == "1" ]]; then
        echo "[colab] mounting Google Drive at /content/drive for persistent checkpoints..."
        colab drivemount -s "${COLAB_SESSION}" /content/drive
      fi
    else
      echo "[amd] preparing working directory '${WORK_DIR}' on ${AMD_HOST:-local}..."
      target_prepare_workdir "${COLAB_SESSION}"
    fi
    run_remote_install
    ;;
  smoke)
    OUT_DIR="$(remote_output_dir "smoke")"
    run_remote_training \
      --stage "${STAGE}" \
      --backend "${BACKEND}" \
      --precision "${PRECISION}" \
      --model-id "${MODEL_ID}" \
      --dataset-id "${DATASET_ID}" \
      --output-dir "${OUT_DIR}" \
      --max-samples 64 \
      --max-steps 10 \
      --max-seq-length 2048 \
      --batch-size 1 \
      --grad-accum 4 \
      --lora-r "${LORA_R}" \
      --lora-alpha "${LORA_ALPHA}" \
      --logging-steps 1 \
      --save-steps 10 \
      --bundle-path "${REMOTE_BUNDLE}" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    if [[ "${DRY_RUN}" != "1" && "${AUTO_STOP}" == "1" ]]; then
      pull_bundle
      stop_session
    fi
    ;;
  train)
    OUT_DIR="$(remote_output_dir "${STAGE}")"
    TRAIN_FLAGS=(
      --stage "${STAGE}"
      --backend "${BACKEND}"
      --precision "${PRECISION}"
      --model-id "${MODEL_ID}"
      --dataset-id "${DATASET_ID}"
      --output-dir "${OUT_DIR}"
      --max-seq-length "${MAX_SEQ_LENGTH}"
      --max-steps "${MAX_STEPS}"
      --num-epochs "${NUM_EPOCHS}"
      --batch-size "${BATCH_SIZE}"
      --grad-accum "${GRAD_ACCUM}"
      --lora-r "${LORA_R}"
      --lora-alpha "${LORA_ALPHA}"
      --save-steps "${SAVE_STEPS}"
      --logging-steps "${LOGGING_STEPS}"
      --bundle-path "${REMOTE_BUNDLE}"
    )
    if [[ -n "${ADAPTER_PATH}" ]]; then
      TRAIN_FLAGS+=(--adapter-path "${ADAPTER_PATH}")
    fi
    if [[ -n "${RESUME_FROM_CHECKPOINT}" ]]; then
      TRAIN_FLAGS+=(--resume-from-checkpoint "${RESUME_FROM_CHECKPOINT}")
    fi
    if [[ -n "${LEARNING_RATE}" ]]; then
      TRAIN_FLAGS+=(--lr "${LEARNING_RATE}")
    fi
    if [[ "${RESPONSES_ONLY}" == "1" ]]; then
      TRAIN_FLAGS+=(--responses-only)
    else
      TRAIN_FLAGS+=(--no-responses-only)
    fi
    if [[ -n "${HF_PUSH_REPO}" ]]; then
      TRAIN_FLAGS+=(--hf-push-repo "${HF_PUSH_REPO}")
    fi
    if [[ -n "${EXPORT_GGUF}" ]]; then
      TRAIN_FLAGS+=(--export-gguf "${EXPORT_GGUF}")
    fi
    run_remote_training "${TRAIN_FLAGS[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    if [[ "${DRY_RUN}" != "1" && "${AUTO_STOP}" == "1" ]]; then
      pull_bundle
      stop_session
    fi
    ;;
  pull)
    pull_bundle
    ;;
  status)
    target_gpu_status "${COLAB_SESSION}"
    ;;
  stop)
    stop_session
    ;;
  *)
    echo "Unknown command: ${CMD}" >&2
    usage
    exit 1
    ;;
esac
