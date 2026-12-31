#!/usr/bin/env bash
# Shared execution transport abstraction for running identical experiment scripts
# on either Google Colab (`--target colab`) or AMD Developer Cloud (`--target amd`).
#
# Modes:
#   TARGET=colab                     -> google-colab-cli (colab new/upload/exec/download/stop)
#   TARGET=amd, AMD_HOST=""|"local"  -> execute directly on the current AMD ROCm Linux VM
#   TARGET=amd, AMD_HOST="user@host" -> execute remotely over SSH + scp from Mac/workstation

TARGET="${TARGET:-colab}"
AMD_HOST="${AMD_HOST:-}"
AMD_WORK_DIR="${AMD_WORK_DIR:-kc2_work}"
AMD_PYTHON="${AMD_PYTHON:-python3}"
AMD_SSH_KEY="${AMD_SSH_KEY:-}"
AMD_SSH_PORT="${AMD_SSH_PORT:-}"
TARGET_FLAG_SHIFT=0

# Explicit guard for options that take a value (`--flag <value>`).
# Usage: require_opt_value "$1" "$#"
require_opt_value() {
  local flag="$1"
  local remaining_argc="$2"
  if [[ "${remaining_argc}" -lt 2 ]]; then
    echo "Error: ${flag} requires a value" >&2
    exit 2
  fi
}

# Parse shared `--target` / `--amd-*` CLI options (supports both `--flag val` and `--flag=val`).
# Sets TARGET_FLAG_SHIFT to the number of argv tokens consumed (1 or 2) and returns 0 if matched.
target_parse_flag() {
  TARGET_FLAG_SHIFT=0
  local arg="${1:-}"
  case "${arg}" in
    --target=*)       TARGET="${arg#*=}";       TARGET_FLAG_SHIFT=1; return 0 ;;
    --amd-host=*)     AMD_HOST="${arg#*=}";     TARGET_FLAG_SHIFT=1; return 0 ;;
    --amd-work-dir=*) AMD_WORK_DIR="${arg#*=}"; TARGET_FLAG_SHIFT=1; return 0 ;;
    --amd-ssh-key=*)  AMD_SSH_KEY="${arg#*=}";  TARGET_FLAG_SHIFT=1; return 0 ;;
    --amd-ssh-port=*) AMD_SSH_PORT="${arg#*=}"; TARGET_FLAG_SHIFT=1; return 0 ;;
    --target)       require_opt_value "$1" "$#"; TARGET="$2";       TARGET_FLAG_SHIFT=2; return 0 ;;
    --amd-host)     require_opt_value "$1" "$#"; AMD_HOST="$2";     TARGET_FLAG_SHIFT=2; return 0 ;;
    --amd-work-dir) require_opt_value "$1" "$#"; AMD_WORK_DIR="$2"; TARGET_FLAG_SHIFT=2; return 0 ;;
    --amd-ssh-key)  require_opt_value "$1" "$#"; AMD_SSH_KEY="$2";  TARGET_FLAG_SHIFT=2; return 0 ;;
    --amd-ssh-port) require_opt_value "$1" "$#"; AMD_SSH_PORT="$2"; TARGET_FLAG_SHIFT=2; return 0 ;;
    *) return 1 ;;
  esac
}

target_validate() {
  if [[ "${TARGET}" != "colab" && "${TARGET}" != "amd" ]]; then
    echo "Error: --target must be 'colab' or 'amd' (got '${TARGET}')" >&2
    exit 2
  fi
}

target_is_amd_local() {
  [[ "${TARGET}" == "amd" && ( -z "${AMD_HOST}" || "${AMD_HOST}" == "local" ) ]]
}

target_work_dir() {
  if [[ "${TARGET}" == "colab" ]]; then
    echo "/content"
    return
  fi
  local wd="${AMD_WORK_DIR}"
  # Normalize leading ~/ to relative path (remote ssh/scp resolve against $HOME)
  if [[ "${wd}" == "~/"* ]]; then
    wd="${wd#\~/}"
  elif [[ "${wd}" == "~" ]]; then
    wd="."
  fi
  if target_is_amd_local; then
    if [[ "${wd}" == /* ]]; then
      echo "${wd}"
    else
      echo "${HOME}/${wd}"
    fi
  else
    echo "${wd}"
  fi
}

target_ssh_args() {
  local -a opts=(-o BatchMode=no -o ServerAliveInterval=30 -o ServerAliveCountMax=6)
  if [[ -n "${AMD_SSH_KEY}" ]]; then
    opts+=(-i "${AMD_SSH_KEY}")
  fi
  if [[ -n "${AMD_SSH_PORT}" ]]; then
    opts+=(-p "${AMD_SSH_PORT}")
  fi
  printf '%s\n' "${opts[@]}"
}

target_scp_args() {
  local -a opts=(-o BatchMode=no)
  if [[ -n "${AMD_SSH_KEY}" ]]; then
    opts+=(-i "${AMD_SSH_KEY}")
  fi
  if [[ -n "${AMD_SSH_PORT}" ]]; then
    opts+=(-P "${AMD_SSH_PORT}")
  fi
  printf '%s\n' "${opts[@]}"
}

target_require() {
  target_validate
  if [[ "${TARGET}" == "colab" ]]; then
    if ! command -v colab >/dev/null 2>&1; then
      echo "Error: 'colab' CLI not found. Install with: uv tool install google-colab-cli" >&2
      exit 1
    fi
  elif ! target_is_amd_local; then
    for bin in ssh scp; do
      if ! command -v "${bin}" >/dev/null 2>&1; then
        echo "Error: '${bin}' not found for remote AMD target (${AMD_HOST})" >&2
        exit 1
      fi
    done
  fi
}

# Run an arbitrary shell command on the AMD host (local or SSH).
target_amd_sh() {
  local cmd="$1"
  if target_is_amd_local; then
    bash -lc "${cmd}"
  else
    local -a ssh_opts=()
    while IFS= read -r line; do
      ssh_opts+=("${line}")
    done < <(target_ssh_args)
    ssh "${ssh_opts[@]}" "${AMD_HOST}" "${cmd}"
  fi
}

target_prepare_workdir() {
  local session="${1:-}"
  if [[ "${TARGET}" == "colab" ]]; then
    return 0
  fi
  local wd
  wd="$(target_work_dir)"
  target_amd_sh "mkdir -p '${wd}' '${wd}/outputs'"
}

target_upload() {
  local session="$1"
  local local_path="$2"
  local remote_path="$3"
  if [[ "${TARGET}" == "colab" ]]; then
    colab upload -s "${session}" "${local_path}" "${remote_path}"
  elif target_is_amd_local; then
    mkdir -p "$(dirname "${remote_path}")"
    if [[ "$(cd "$(dirname "${local_path}")" && pwd)/$(basename "${local_path}")" != "${remote_path}" ]]; then
      cp -f "${local_path}" "${remote_path}"
    fi
  else
    local -a scp_opts=()
    while IFS= read -r line; do
      scp_opts+=("${line}")
    done < <(target_scp_args)
    local rdir
    rdir="$(dirname "${remote_path}")"
    target_amd_sh "mkdir -p '${rdir}'"
    scp "${scp_opts[@]}" "${local_path}" "${AMD_HOST}:${remote_path}"
  fi
}

target_download() {
  local session="$1"
  local remote_path="$2"
  local local_path="$3"
  mkdir -p "$(dirname "${local_path}")"
  if [[ "${TARGET}" == "colab" ]]; then
    colab download -s "${session}" "${remote_path}" "${local_path}"
  elif target_is_amd_local; then
    if [[ "${remote_path}" != "${local_path}" ]]; then
      cp -f "${remote_path}" "${local_path}"
    fi
  else
    local -a scp_opts=()
    while IFS= read -r line; do
      scp_opts+=("${line}")
    done < <(target_scp_args)
    scp "${scp_opts[@]}" "${AMD_HOST}:${remote_path}" "${local_path}"
  fi
}

# Stream a Python script from stdin to execute on Colab or AMD (local/SSH).
target_exec_python() {
  local session="$1"
  local timeout="${2:-0}"
  if [[ "${TARGET}" == "colab" ]]; then
    colab exec -s "${session}" --timeout "${timeout}"
  elif target_is_amd_local; then
    "${AMD_PYTHON}" -
  else
    local -a ssh_opts=()
    while IFS= read -r line; do
      ssh_opts+=("${line}")
    done < <(target_ssh_args)
    ssh "${ssh_opts[@]}" "${AMD_HOST}" "${AMD_PYTHON} -"
  fi
}

target_gpu_status() {
  local session="$1"
  if [[ "${TARGET}" == "colab" ]]; then
    colab usage
    colab sessions
    colab exec -s "${session}" --timeout 30 <<'PY'
import subprocess
subprocess.run(["nvidia-smi"], check=False)
PY
  else
    target_exec_python "${session}" 30 <<'PY'
import shutil, subprocess
for tool in ("amd-smi", "rocm-smi", "nvidia-smi"):
    if shutil.which(tool):
        cmd = [tool, "static"] if tool == "amd-smi" else [tool]
        print(f"=== {tool} ===", flush=True)
        subprocess.run(cmd, check=False)
        break
import torch
print(
    f"[torch] version={torch.__version__} hip={getattr(torch.version, 'hip', None)} "
    f"cuda={getattr(torch.version, 'cuda', None)} available={torch.cuda.is_available()} "
    f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}",
    flush=True,
)
PY
  fi
}

target_stop_session() {
  local session="$1"
  if [[ "${TARGET}" == "colab" ]]; then
    echo "[colab] stopping session '${session}' to halt Compute Unit usage..."
    colab stop -s "${session}"
  else
    echo "[amd] run completed on AMD target (${AMD_HOST:-local}). Stop/delete your droplet in AMD Developer Cloud console when idle to save credits."
  fi
}
