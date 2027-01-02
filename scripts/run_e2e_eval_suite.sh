#!/usr/bin/env bash
# Unified End-to-End Evaluation Suite for Pillar A (Gated Loop-LoRA),
# Pillar B (Pool-8x Two-Tier KV + 3-Token Loop-2), and Joint M1 (A + B)
# on EITHER Google Colab (`--target colab`) OR AMD Developer Cloud (`--target amd`).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_DIR="${ROOT_DIR}/scripts"
DATA_DIR="${ROOT_DIR}/artifacts/datasets"
OUT_DIR="${ROOT_DIR}/artifacts/e2e_eval"
CKPT_DIR="${OUT_DIR}/checkpoints"

# shellcheck source=target_exec.sh
source "${SCRIPT_DIR}/target_exec.sh"

usage() {
  cat <<'EOF'
Usage:
  run_e2e_eval_suite.sh check
      Local 0-GPU verification: compile check, device_runtime + interp/additive
      unit tests, and optional dataset leakage audit when local packs exist.

  run_e2e_eval_suite.sh status [--target colab|amd] [--amd-host USER@HOST] [--session NAME]
      Show GPU status (nvidia-smi on Colab; amd-smi/rocm-smi + PyTorch ROCm on AMD).

  run_e2e_eval_suite.sh run [options]
      Train + evaluate an arm on Colab OR AMD Developer Cloud, download BOTH JSON
      and checkpoint (.tar.gz) locally BEFORE optional --auto-stop.

  run_e2e_eval_suite.sh eval-saved [options]
      Upload a locally saved checkpoint (.tar.gz) and evaluate it with
      --mode eval_saved at any loop depth (T=1, 2, 3), preset (48/120/200), or KV mode.

Target / Hardware Options (shared by `run`, `eval-saved`, `status`):
  --target       colab | amd             Execution backend (default: colab)
  --amd-host     USER@HOST | local       SSH host for AMD VM (omit or 'local' to run on AMD VM directly)
  --amd-work-dir DIR                     Remote/local work dir on AMD (default: kc2_work)
  --amd-ssh-key  PATH                    Optional SSH identity file for AMD host
  --amd-ssh-port PORT                    Optional SSH port for AMD host
  --precision    auto|bf16|fp16|4bit     Model precision (default: auto -> 4bit on Colab, bf16 on AMD)
  --model-id     REPO_ID                 Base model repo ID (default: occ-ai/OCC-4B)

Options for both evaluation commands:
  --loop-cache   per_pass | shared       Independent recurrent states (default) or historical snapshots
  --route-reduce mean | first | last | sum  Per-layer routing aggregation (default: mean)

Options for `run`:
  --preset       48 | 120 | 200          Eval pack (default: 120)
  --arm          base | ref_t1 | ref_loop_only | m1_all | m1_loop_only (default) | m1_gates_only
  --kv           both | full_only | pool8_only   (default: both)
  --lora-r       INT                     LoRA rank r (default: 16; e.g. 16, 8, 4)
  --loop-blocks  SPEC                    Optional disjoint loop spans, e.g. '4:8,16:20' (default: 16:20)
  --loop-rank    INT | auto              Extra loop_down/up rank (default: auto -> 0 for loop_only arms, 16 otherwise)
  --loop-formula interp | additive       Loop update formula (default: interp)
  --eval-also-t1                         Also evaluate T=1 on the same trained M1 checkpoint
  --gpu          T4 | L4 | A100          Colab GPU variant (default: T4; ignored on --target amd)
  --session      NAME                    Colab session name
  --reuse-session                        Reuse an existing warm Colab session
  --max-steps    INT                     Training steps (default: 40)
  --lr           FLOAT                   LoRA learning rate (default: 1e-4)
  --gate-lr      FLOAT                   Dedicated (alpha, beta) gate LR (default: 0.02)
  --auto-stop                            Stop Colab VM AFTER downloading JSON & checkpoint
  --dry-run                              Print exact commands without touching Colab or AMD

Options for `eval-saved`:
  --ckpt         PATH                    Local checkpoint .tar.gz downloaded by `run` (required)
  --preset       48 | 120 | 200          Eval pack (default: 120)
  --loops        1 | 2 | 3               Inference depth T (default: 2)
  --kv           both | full_only | pool8_only   (default: both)
  --gpu          T4 | L4 | A100          Colab GPU variant (default: T4; ignored on --target amd)
  --session      NAME                    Colab session name
  --reuse-session                        Reuse an existing warm Colab session
  --auto-stop                            Stop Colab VM after downloading JSON
  --dry-run                              Print exact commands without touching Colab or AMD
EOF
}

cmd_check() {
  echo "[1/3] Compiling Python scripts..."
  python3 -m py_compile \
    "${SCRIPT_DIR}/device_runtime.py" \
    "${SCRIPT_DIR}/two_tier_kv_eval.py" \
    "${SCRIPT_DIR}/two_tier_kv_public_eval.py" \
    "${SCRIPT_DIR}/two_tier_kv_occ4b_eval.py" \
    "${SCRIPT_DIR}/two_tier_kv_e2e_bench.py" \
    "${SCRIPT_DIR}/train_eval_occ4b_m1.py" \
    "${SCRIPT_DIR}/train_qwen38_openfrontier.py" \
    "${SCRIPT_DIR}/analyze_exp07_matrix.py" \
    "${SCRIPT_DIR}/prepare_m1_datasets.py" \
    "${SCRIPT_DIR}/prepare_independent_test.py"

  echo "[2/3] Running CUDA/ROCm runtime & algorithm unit tests..."
  python3 "${SCRIPT_DIR}/device_runtime.py" --unit-test
  python3 "${SCRIPT_DIR}/train_qwen38_openfrontier.py" --unit-test
  python3 "${SCRIPT_DIR}/train_eval_occ4b_m1.py" --unit-test
  python3 "${SCRIPT_DIR}/test_exp07.py"
  python3 "${SCRIPT_DIR}/two_tier_kv_eval.py" --unit-test
  python3 "${SCRIPT_DIR}/two_tier_kv_public_eval.py" --unit-test
  python3 "${SCRIPT_DIR}/two_tier_kv_occ4b_eval.py" --unit-test
  python3 "${SCRIPT_DIR}/two_tier_kv_e2e_bench.py" --unit-test

  echo "[3/3] Checking optional local eval packs in ${DATA_DIR}..."
  if [[ -f "${DATA_DIR}/m1_train_1000.jsonl.gz" && -f "${DATA_DIR}/public_longctx_eval_48.jsonl.gz" && -f "${DATA_DIR}/public_longctx_eval_120.jsonl.gz" ]]; then
    python3 - "${DATA_DIR}" <<'PY'
import gzip, json, sys
from pathlib import Path

data_dir = Path(sys.argv[1])
with gzip.open(data_dir / "m1_train_1000.jsonl.gz", "rt", encoding="utf-8") as f:
    train_rows = [json.loads(line) for line in f]
for label, fname, expected in [
    ("eval_48", "public_longctx_eval_48.jsonl.gz", 48),
    ("eval_120", "public_longctx_eval_120.jsonl.gz", 120),
]:
    with gzip.open(data_dir / fname, "rt", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f]
    assert len(tasks) == expected, f"{label}: expected {expected}, got {len(tasks)}"
    fps = set()
    for r in tasks:
        q = r["question"].lower().replace("question:", "").replace("answer:", "").strip()
        if len(q) >= 20:
            fps.add(q[:80])
        c = r["context"].lower().strip()[:100]
        if len(c) >= 40:
            fps.add(c)
    leaks = sum(1 for tr in train_rows if any(fp in " ".join(m["content"].lower() for m in tr["messages"]) for fp in fps))
    assert leaks == 0, f"{label}: detected {leaks} train/test overlaps!"
    print(f"  [OK] {label:8s}: {len(tasks):3d} tasks | overlap_with_train={leaks}")
PY
  else
    echo "  [SKIP] Local dataset packs not generated yet (run prepare_public_eval.py to materialize)."
  fi
  if [[ -f "${DATA_DIR}/public_longctx_final_test_200.jsonl.gz" ]]; then
    python3 - "${DATA_DIR}/public_longctx_final_test_200.jsonl.gz" <<'PACK'
import gzip, json, sys
with gzip.open(sys.argv[1], "rt", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]
if len(rows) != 200 or len({r["task_id"] for r in rows}) != 200:
    raise ValueError("Expected 200 distinct final task IDs")
n = sum(len(r["context"]) > 30000 for r in rows)
print(f"  [{'WARN' if n else 'OK'}] final_200: {n} contexts exceed 30,000 characters")
PACK
  fi
  echo "KC2_E2E_CHECK_PASSED"
}

cmd_status() {
  local session="kc2-e2e-status"
  while [[ $# -gt 0 ]]; do
    if target_parse_flag "$@"; then
      shift "${TARGET_FLAG_SHIFT}"
      continue
    fi
    case "$1" in
      --session) require_opt_value "$1" "$#"; session="$2"; shift 2 ;; # consume flag + value
      -h|--help) usage; exit 0 ;;
      *) echo "Unknown flag: $1" >&2; exit 2 ;;
    esac
  done
  target_require
  target_gpu_status "${session}"
}

cmd_run() {
  local preset="120"
  local arm="m1_loop_only"
  local kv="both"
  local lora_r="16"
  local loop_blocks=""
  local loop_rank="auto"
  local loop_formula="interp"
  local eval_also_t1="0"
  local gpu="T4"
  local session=""
  local reuse_session="0"
  local max_steps="40"
  local lr="1e-4"
  local gate_lr="0.02"
  local loop_cache="per_pass" route_reduce="mean"
  local precision="auto"
  local model_id="occ-ai/OCC-4B"
  local auto_stop="0"
  local dry_run="0"

  while [[ $# -gt 0 ]]; do
    if target_parse_flag "$@"; then
      shift "${TARGET_FLAG_SHIFT}"
      continue
    fi
    case "$1" in
      --loop-cache)   require_opt_value "$1" "$#"; loop_cache="$2"; shift 2 ;;
      --route-reduce) require_opt_value "$1" "$#"; route_reduce="$2"; shift 2 ;;
      --precision)    require_opt_value "$1" "$#"; precision="$2";    shift 2 ;; # consume flag + value
      --model-id)     require_opt_value "$1" "$#"; model_id="$2";     shift 2 ;;
      --preset)       require_opt_value "$1" "$#"; preset="$2";       shift 2 ;;
      --arm)          require_opt_value "$1" "$#"; arm="$2";          shift 2 ;;
      --kv)           require_opt_value "$1" "$#"; kv="$2";           shift 2 ;;
      --lora-r)       require_opt_value "$1" "$#"; lora_r="$2";       shift 2 ;;
      --loop-blocks)  require_opt_value "$1" "$#"; loop_blocks="$2";  shift 2 ;;
      --loop-rank)    require_opt_value "$1" "$#"; loop_rank="$2";    shift 2 ;;
      --loop-formula) require_opt_value "$1" "$#"; loop_formula="$2"; shift 2 ;;
      --eval-also-t1) eval_also_t1="1"; shift ;;
      --gpu)          require_opt_value "$1" "$#"; gpu="$2";          shift 2 ;;
      --session)      require_opt_value "$1" "$#"; session="$2";      shift 2 ;;
      --reuse-session) reuse_session="1"; shift ;;
      --max-steps)    require_opt_value "$1" "$#"; max_steps="$2";    shift 2 ;;
      --lr)           require_opt_value "$1" "$#"; lr="$2";           shift 2 ;;
      --gate-lr)      require_opt_value "$1" "$#"; gate_lr="$2";      shift 2 ;;
      --auto-stop)    auto_stop="1"; shift ;;
      --dry-run)      dry_run="1"; shift ;;
      -h|--help) usage; exit 0 ;;
      *) echo "Unknown flag: $1" >&2; exit 2 ;;
    esac
  done

  target_validate
  if [[ "$preset" != "48" && "$preset" != "120" && "$preset" != "200" ]]; then
    echo "Error: --preset must be 48, 120, or 200" >&2; exit 2
  fi
  if [[ "$kv" != "both" && "$kv" != "full_only" && "$kv" != "pool8_only" ]]; then
    echo "Error: --kv must be both, full_only, or pool8_only" >&2; exit 2
  fi
  if [[ "$loop_formula" != "interp" && "$loop_formula" != "additive" ]]; then
    echo "Error: --loop-formula must be interp or additive" >&2; exit 2
  fi

  local mode="" scope="all_layers" has_ckpt="1"
  case "$arm" in
    base)          mode="eval_base";      scope="all_layers"; has_ckpt="0" ;;
    ref_t1)        mode="train_eval_ref"; scope="all_layers" ;;
    ref_loop_only) mode="train_eval_ref"; scope="loop_only" ;;
    m1_all)        mode="train_eval_m1";  scope="all_layers" ;;
    m1_loop_only)  mode="train_eval_m1";  scope="loop_only" ;;
    m1_gates_only) mode="train_eval_m1";  scope="gates_only" ;;
    *) echo "Error: unknown --arm '$arm'" >&2; exit 2 ;;
  esac

  if ! [[ "$lora_r" =~ ^[1-9][0-9]*$ && "$loop_rank" =~ ^(auto|[0-9]+)$ ]]; then
    echo "Invalid rank" >&2; exit 2
  fi
  if [[ "$loop_rank" == "auto" ]]; then
    if [[ "$arm" == "m1_loop_only" || "$arm" == "ref_loop_only" ]]; then
      loop_rank="0"
    else
      loop_rank="16"
    fi
  fi

  if [[ -z "$session" ]]; then
    session="kc2-e2e-${preset}-${arm//_/-}"
  fi

  local work_dir
  work_dir="$(target_work_dir)"
  case "$loop_cache" in per_pass|shared) ;; *) echo "Invalid --loop-cache" >&2; exit 2 ;; esac
  case "$route_reduce" in mean|first|last|sum) ;; *) echo "Invalid --route-reduce" >&2; exit 2 ;; esac
  local eval_fname="public_longctx_eval_${preset}.jsonl.gz"
  if [[ "$preset" == "200" ]]; then
    eval_fname="public_longctx_final_test_200.jsonl.gz"
  fi
  local eval_gz="${DATA_DIR}/${eval_fname}"
  local remote_eval="${work_dir}/${eval_fname}"
  local remote_train="${work_dir}/m1_train_1000.jsonl.gz"
  local run_tag="e2e_${preset}_${arm}_${loop_formula}_${kv}"
  if [[ -n "$loop_blocks" ]]; then
    local btag="${loop_blocks//:/-}"
    btag="${btag//,/_}"
    run_tag="e2e_${preset}_${arm}_b${btag}_r${lora_r}_lr${loop_rank}_${loop_formula}_${kv}"
  elif [[ "$arm" == "m1_loop_only" || "$arm" == "ref_loop_only" || "$lora_r" != "16" || "$loop_rank" != "16" ]]; then
    run_tag="e2e_${preset}_${arm}_r${lora_r}_lr${loop_rank}_${loop_formula}_${kv}"
  fi
  if [[ "${TARGET}" == "amd" ]]; then
    run_tag="${run_tag}_amd"
  fi
  run_tag="${run_tag}_${loop_cache}_${route_reduce}"
  local remote_out="${work_dir}/outputs/${run_tag}.json"
  local local_out="${OUT_DIR}/${run_tag}.json"
  local remote_ckpt="${work_dir}/outputs/ckpt_${run_tag}"
  local remote_ckpt_tgz="${work_dir}/outputs/ckpt_${run_tag}.tar.gz"
  local local_ckpt_tgz="${CKPT_DIR}/ckpt_${run_tag}.tar.gz"

  local target_desc="colab(session=${session}, gpu=${gpu})"
  if [[ "${TARGET}" == "amd" ]]; then
    target_desc="amd(host=${AMD_HOST:-local}, work_dir=${work_dir})"
  fi

  echo "[e2e-suite:run] target=${target_desc} | precision=${precision} | model=${model_id}"
  echo "[e2e-suite:run] preset=${preset} | arm=${arm} (mode=${mode}, scope=${scope}, blocks=${loop_blocks:-16:20}, lora_r=${lora_r}, loop_rank=${loop_rank}, formula=${loop_formula}) | kv=${kv} | also_t1=${eval_also_t1}"
  echo "[e2e-suite:run] json -> ${local_out}"
  if [[ "$has_ckpt" == "1" ]]; then
    echo "[e2e-suite:run] ckpt -> ${local_ckpt_tgz}"
  fi

  local extra_flag=""
  if [[ "$eval_also_t1" == "1" ]]; then
    extra_flag="--eval-also-t1"
  fi
  local blocks_flag=""
  if [[ -n "$loop_blocks" ]]; then
    blocks_flag="--loop-blocks ${loop_blocks}"
  fi

  if [[ "$dry_run" == "1" ]]; then
    echo "[dry-run] Would run on ${target_desc}:"
    echo "  python3 ${work_dir}/train_eval_occ4b_m1.py \\"
    echo "    --model-id ${model_id} --precision ${precision} --loop-cache ${loop_cache} --route-reduce ${route_reduce} \\"
    echo "    --mode ${mode} --adapter-scope ${scope} --loop-formula ${loop_formula} \\"
    echo "    --eval-preset ${preset} --train-file ${remote_train} --eval-file ${remote_eval} --eval-kv ${kv} ${extra_flag} \\"
    echo "    --max-seq-length 1536 --max-steps ${max_steps} --grad-accum 4 \\"
    echo "    --lr ${lr} --gate-lr ${gate_lr} --lora-r ${lora_r} \\"
    echo "    --loop-start 16 --loop-end 20 ${blocks_flag} --loop-rank ${loop_rank} \\"
    echo "    --save-adapter-dir ${remote_ckpt} --output-json ${remote_out}"
    return 0
  fi

  target_require
  mkdir -p "${OUT_DIR}" "${CKPT_DIR}"
  if [[ "${TARGET}" == "colab" ]]; then
    if [[ "$reuse_session" == "0" ]]; then
      colab new -s "${session}" --gpu "${gpu}"
    fi
  else
    target_prepare_workdir "${session}"
  fi

  target_upload "${session}" "${SCRIPT_DIR}/device_runtime.py" "${work_dir}/device_runtime.py"
  target_upload "${session}" "${SCRIPT_DIR}/two_tier_kv_eval.py" "${work_dir}/two_tier_kv_eval.py"
  target_upload "${session}" "${SCRIPT_DIR}/two_tier_kv_public_eval.py" "${work_dir}/two_tier_kv_public_eval.py"
  target_upload "${session}" "${SCRIPT_DIR}/two_tier_kv_occ4b_eval.py" "${work_dir}/two_tier_kv_occ4b_eval.py"
  target_upload "${session}" "${SCRIPT_DIR}/exp07_data.py" "${work_dir}/exp07_data.py"
  target_upload "${session}" "${SCRIPT_DIR}/train_eval_occ4b_m1.py" "${work_dir}/train_eval_occ4b_m1.py"
  target_upload "${session}" "${DATA_DIR}/m1_train_1000.jsonl.gz" "${remote_train}"
  target_upload "${session}" "${eval_gz}" "${remote_eval}"

  target_exec_python "${session}" 0 <<EOF
import os, subprocess, sys, tarfile

target = '${TARGET}'
precision = '${precision}'
work_dir = os.path.expanduser('${work_dir}')
train_script = os.path.join(work_dir, 'train_eval_occ4b_m1.py')
train_file = os.path.join(work_dir, 'm1_train_1000.jsonl.gz')
eval_file = os.path.join(work_dir, '${eval_fname}')
out_json = os.path.join(work_dir, 'outputs', '${run_tag}.json')
ckpt_dir = os.path.join(work_dir, 'outputs', 'ckpt_${run_tag}')
ckpt_tgz = os.path.join(work_dir, 'outputs', 'ckpt_${run_tag}.tar.gz')

pkgs = ['peft', 'accelerate']
if target == 'colab' or precision == '4bit':
    pkgs = ['bitsandbytes'] + pkgs
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *pkgs])

env = dict(os.environ, PYTHONUNBUFFERED='1')
if target == 'colab':
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
env['PYTHONPATH'] = work_dir + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')

cmd = [
    sys.executable, train_script,
    '--model-id', '${model_id}',
    '--precision', precision,
    '--loop-cache', '${loop_cache}',
    '--route-reduce', '${route_reduce}',
    '--mode', '${mode}',
    '--adapter-scope', '${scope}',
    '--loop-formula', '${loop_formula}',
    '--eval-preset', '${preset}',
    '--train-file', train_file,
    '--eval-file', eval_file,
    '--eval-kv', '${kv}',
    '--max-seq-length', '1536',
    '--max-steps', '${max_steps}',
    '--grad-accum', '4',
    '--lr', '${lr}',
    '--gate-lr', '${gate_lr}',
    '--lora-r', '${lora_r}',
    '--loop-start', '16',
    '--loop-end', '20',
    '--loop-rank', '${loop_rank}',
    '--save-adapter-dir', ckpt_dir,
    '--output-json', out_json,
]
if '${eval_also_t1}' == '1':
    cmd.append('--eval-also-t1')
if '${loop_blocks}':
    cmd.extend(['--loop-blocks', '${loop_blocks}'])
p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end='', flush=True)
rc = p.wait()
assert rc == 0, f'E2E run exited with {rc}'

if '${has_ckpt}' == '1' and os.path.isdir(ckpt_dir):
    with tarfile.open(ckpt_tgz, 'w:gz') as tf:
        tf.add(ckpt_dir, arcname='ckpt')
    print(f'[e2e-suite] Packed checkpoint -> {ckpt_tgz} ({os.path.getsize(ckpt_tgz)/1024:.1f} KB)', flush=True)
EOF

  target_download "${session}" "${remote_out}" "${local_out}"
  echo "[e2e-suite:run] Downloaded JSON -> ${local_out}"
  if [[ "$has_ckpt" == "1" ]]; then
    target_download "${session}" "${remote_ckpt_tgz}" "${local_ckpt_tgz}"
    echo "[e2e-suite:run] Downloaded Checkpoint -> ${local_ckpt_tgz}"
  fi

  if [[ "$auto_stop" == "1" ]]; then
    target_stop_session "${session}"
  fi
}

cmd_eval_saved() {
  local ckpt=""
  local preset="120"
  local loops="2"
  local eval_block_loops=""
  local kv="both"
  local gpu="T4"
  local session=""
  local reuse_session="0"
  local loop_cache="per_pass" route_reduce="mean"
  local precision="auto"
  local model_id="occ-ai/OCC-4B"
  local auto_stop="0"
  local dry_run="0"

  while [[ $# -gt 0 ]]; do
    if target_parse_flag "$@"; then
      shift "${TARGET_FLAG_SHIFT}"
      continue
    fi
    case "$1" in
      --loop-cache)   require_opt_value "$1" "$#"; loop_cache="$2"; shift 2 ;;
      --route-reduce) require_opt_value "$1" "$#"; route_reduce="$2"; shift 2 ;;
      --precision)    require_opt_value "$1" "$#"; precision="$2"; shift 2 ;; # consume flag + value
      --model-id)     require_opt_value "$1" "$#"; model_id="$2";  shift 2 ;;
      --ckpt)         require_opt_value "$1" "$#"; ckpt="$2";      shift 2 ;;
      --preset)       require_opt_value "$1" "$#"; preset="$2";    shift 2 ;;
      --loops)        require_opt_value "$1" "$#"; loops="$2";     shift 2 ;;
      --eval-block-loops) require_opt_value "$1" "$#"; eval_block_loops="$2"; shift 2 ;;
      --kv)           require_opt_value "$1" "$#"; kv="$2";        shift 2 ;;
      --gpu)          require_opt_value "$1" "$#"; gpu="$2";       shift 2 ;;
      --session)      require_opt_value "$1" "$#"; session="$2";   shift 2 ;;
      --reuse-session) reuse_session="1"; shift ;;
      --auto-stop)    auto_stop="1"; shift ;;
      --dry-run)      dry_run="1"; shift ;;
      -h|--help) usage; exit 0 ;;
      *) echo "Unknown flag: $1" >&2; exit 2 ;;
    esac
  done

  target_validate
  if [[ -z "$ckpt" ]]; then
    echo "Error: --ckpt PATH (.tar.gz) is required for eval-saved" >&2; exit 2
  fi
  if [[ "$dry_run" == "0" && ! -f "$ckpt" ]]; then
    echo "Error: checkpoint file not found: $ckpt" >&2; exit 2
  fi
  if [[ "$preset" != "48" && "$preset" != "120" && "$preset" != "200" ]]; then
    echo "Error: --preset must be 48, 120, or 200" >&2; exit 2
  fi

  local work_dir
  work_dir="$(target_work_dir)"
  local ckpt_base
  ckpt_base="$(basename "${ckpt}" .tar.gz)"
  if [[ -z "$session" ]]; then
    session="kc2-eval-${preset}-T${loops}"
  fi

  case "$loop_cache" in per_pass|shared) ;; *) echo "Invalid --loop-cache" >&2; exit 2 ;; esac
  case "$route_reduce" in mean|first|last|sum) ;; *) echo "Invalid --route-reduce" >&2; exit 2 ;; esac
  local eval_fname="public_longctx_eval_${preset}.jsonl.gz"
  if [[ "$preset" == "200" ]]; then
    eval_fname="public_longctx_final_test_200.jsonl.gz"
  fi
  local eval_gz="${DATA_DIR}/${eval_fname}"
  local remote_eval="${work_dir}/${eval_fname}"
  local remote_ckpt_tgz="${work_dir}/${ckpt_base}.tar.gz"
  local remote_ckpt_dir="${work_dir}/loaded_ckpt_${ckpt_base}"
  local depth_label="T${loops}"
  if [[ -n "$eval_block_loops" ]]; then
    depth_label="T${eval_block_loops//,/-}"
  fi
  local out_tag="eval_saved_${ckpt_base}_p${preset}_${depth_label}_${kv}"
  if [[ "${TARGET}" == "amd" ]]; then
    out_tag="${out_tag}_amd"
  fi
  out_tag="${out_tag}_${loop_cache}_${route_reduce}"
  local remote_out="${work_dir}/outputs/${out_tag}.json"
  local local_out="${OUT_DIR}/${out_tag}.json"

  local target_desc="colab(session=${session}, gpu=${gpu})"
  if [[ "${TARGET}" == "amd" ]]; then
    target_desc="amd(host=${AMD_HOST:-local}, work_dir=${work_dir})"
  fi

  echo "[e2e-suite:eval-saved] target=${target_desc} | precision=${precision} | model=${model_id}"
  echo "[e2e-suite:eval-saved] ckpt=${ckpt} | preset=${preset} | loops=${depth_label} | kv=${kv}"
  echo "[e2e-suite:eval-saved] output -> ${local_out}"

  if [[ "$dry_run" == "1" ]]; then
    echo "[dry-run] Would upload ${ckpt} -> ${remote_ckpt_tgz}, extract to ${remote_ckpt_dir}/ckpt, and run on ${target_desc}:"
    echo "  python3 ${work_dir}/train_eval_occ4b_m1.py \\"
    echo "    --model-id ${model_id} --precision ${precision} --loop-cache ${loop_cache} --route-reduce ${route_reduce} \\"
    echo "    --mode eval_saved --load-adapter-dir ${remote_ckpt_dir}/ckpt \\"
    echo "    --eval-loops ${loops} $([[ -n "$eval_block_loops" ]] && echo "--eval-block-loops ${eval_block_loops}") --eval-preset ${preset} --eval-file ${remote_eval} \\"
    echo "    --eval-kv ${kv} --output-json ${remote_out}"
    return 0
  fi

  target_require
  mkdir -p "${OUT_DIR}"
  if [[ "${TARGET}" == "colab" ]]; then
    if [[ "$reuse_session" == "0" ]]; then
      colab new -s "${session}" --gpu "${gpu}"
    fi
  else
    target_prepare_workdir "${session}"
  fi

  target_upload "${session}" "${SCRIPT_DIR}/device_runtime.py" "${work_dir}/device_runtime.py"
  target_upload "${session}" "${SCRIPT_DIR}/two_tier_kv_eval.py" "${work_dir}/two_tier_kv_eval.py"
  target_upload "${session}" "${SCRIPT_DIR}/two_tier_kv_public_eval.py" "${work_dir}/two_tier_kv_public_eval.py"
  target_upload "${session}" "${SCRIPT_DIR}/two_tier_kv_occ4b_eval.py" "${work_dir}/two_tier_kv_occ4b_eval.py"
  target_upload "${session}" "${SCRIPT_DIR}/exp07_data.py" "${work_dir}/exp07_data.py"
  target_upload "${session}" "${SCRIPT_DIR}/train_eval_occ4b_m1.py" "${work_dir}/train_eval_occ4b_m1.py"
  target_upload "${session}" "${eval_gz}" "${remote_eval}"
  target_upload "${session}" "${ckpt}" "${remote_ckpt_tgz}"

  target_exec_python "${session}" 0 <<EOF
import os, shutil, subprocess, sys, tarfile

target = '${TARGET}'
precision = '${precision}'
work_dir = os.path.expanduser('${work_dir}')
train_script = os.path.join(work_dir, 'train_eval_occ4b_m1.py')
eval_file = os.path.join(work_dir, '${eval_fname}')
ckpt_tgz = os.path.join(work_dir, '${ckpt_base}.tar.gz')
ckpt_dir = os.path.join(work_dir, 'loaded_ckpt_${ckpt_base}')
out_json = os.path.join(work_dir, 'outputs', '${out_tag}.json')

pkgs = ['peft', 'accelerate']
if target == 'colab' or precision == '4bit':
    pkgs = ['bitsandbytes'] + pkgs
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *pkgs])

if os.path.isdir(ckpt_dir):
    shutil.rmtree(ckpt_dir)
os.makedirs(ckpt_dir, exist_ok=True)
with tarfile.open(ckpt_tgz, 'r:gz') as tf:
    tf.extractall(ckpt_dir)

env = dict(os.environ, PYTHONUNBUFFERED='1')
if target == 'colab':
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
env['PYTHONPATH'] = work_dir + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')

cmd = [
    sys.executable, train_script,
    '--model-id', '${model_id}',
    '--precision', precision,
    '--loop-cache', '${loop_cache}',
    '--route-reduce', '${route_reduce}',
    '--mode', 'eval_saved',
    '--load-adapter-dir', os.path.join(ckpt_dir, 'ckpt'),
    '--eval-loops', '${loops}',
    '--eval-preset', '${preset}',
    '--eval-file', eval_file,
    '--eval-kv', '${kv}',
    '--output-json', out_json,
]
if '${eval_block_loops}':
    cmd.extend(['--eval-block-loops', '${eval_block_loops}'])
p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end='', flush=True)
rc = p.wait()
assert rc == 0, f'eval_saved exited with {rc}'
EOF

  target_download "${session}" "${remote_out}" "${local_out}"
  echo "[e2e-suite:eval-saved] Downloaded JSON -> ${local_out}"

  if [[ "$auto_stop" == "1" ]]; then
    target_stop_session "${session}"
  fi
}

case "${1:-}" in
  check)      cmd_check ;;
  status)     shift; cmd_status "$@" ;;
  run)        shift; cmd_run "$@" ;;
  eval-saved) shift; cmd_eval_saved "$@" ;;
  *)          usage; exit 1 ;;
esac
