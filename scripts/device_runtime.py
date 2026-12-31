#!/usr/bin/env python3
"""Unified GPU runtime abstraction for CUDA (Colab/NVIDIA) and ROCm (AMD Developer Cloud).

Keeps core research algorithms (Gated Loop-LoRA, Two-Tier KV, SFT/DPO) 100%
backend-agnostic while encapsulating hardware detection, precision selection,
quantization vs. native BF16 loading, and PEFT k-bit vs. native LoRA setup.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
from dataclasses import asdict, dataclass
from typing import Any

# Default Colab 4-bit bnb repos -> native BF16/FP16 Hugging Face equivalents
# used automatically when running native BF16/FP16 (e.g., on AMD MI300X 192GB).
BNB_TO_NATIVE_MODEL_MAP: dict[str, str] = {
    "unsloth/Qwen3-4B-unsloth-bnb-4bit": "Qwen/Qwen3-4B",
    "unsloth/Qwen3.8-27B-unsloth-bnb-4bit": "Qwen/Qwen3.8-27B",
}


@dataclass(frozen=True)
class HardwareInfo:
    backend: str  # "rocm" | "cuda" | "cpu"
    device_name: str
    runtime_version: str
    arch_or_sm: str
    vram_gb: float
    bf16_supported: bool

    @property
    def is_rocm(self) -> bool:
        return self.backend == "rocm"

    @property
    def is_cuda(self) -> bool:
        return self.backend == "cuda"

    @property
    def has_gpu(self) -> bool:
        return self.backend in ("rocm", "cuda")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_hardware() -> HardwareInfo:
    """Detect whether PyTorch is running on AMD ROCm (HIP), NVIDIA CUDA, or CPU."""
    import torch

    hip_ver = getattr(torch.version, "hip", None)
    cuda_ver = getattr(torch.version, "cuda", None)

    if not torch.cuda.is_available():
        return HardwareInfo(
            backend="cpu",
            device_name="cpu",
            runtime_version="none",
            arch_or_sm="cpu",
            vram_gb=0.0,
            bf16_supported=False,
        )

    device_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / (1024**3), 2)
    major, minor = torch.cuda.get_device_capability(0)

    if hip_ver:
        gcn_arch = getattr(props, "gcnArchName", "") or f"gfx{major}{minor}"
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        return HardwareInfo(
            backend="rocm",
            device_name=device_name,
            runtime_version=str(hip_ver),
            arch_or_sm=str(gcn_arch),
            vram_gb=vram_gb,
            bf16_supported=bf16_ok,
        )

    # NVIDIA CUDA: require Ampere+ (SM >= 8.0) for native GPU bf16;
    # newer PyTorch may report True via emulation on T4 (SM 7.5).
    bf16_ok = (major >= 8) and bool(torch.cuda.is_bf16_supported())
    return HardwareInfo(
        backend="cuda",
        device_name=device_name,
        runtime_version=str(cuda_ver or "unknown"),
        arch_or_sm=f"sm_{major}.{minor}",
        vram_gb=vram_gb,
        bf16_supported=bf16_ok,
    )


def print_hardware_info(require_gpu: bool = True) -> HardwareInfo:
    hw = detect_hardware()
    if require_gpu and not hw.has_gpu:
        raise RuntimeError(
            "No GPU detected (neither CUDA nor ROCm). Provision a Colab GPU or AMD Developer Cloud node."
        )
    print(
        f"[hw] backend={hw.backend} runtime={hw.runtime_version} device={hw.device_name} "
        f"arch={hw.arch_or_sm} vram={hw.vram_gb:.1f}GB bf16={hw.bf16_supported}",
        flush=True,
    )
    return hw


def resolve_precision(
    requested: str = "auto",
    *,
    hw: HardwareInfo | None = None,
    cuda_default: str = "4bit",
    rocm_default: str = "bf16",
    cpu_default: str = "fp32",
) -> str:
    """Resolve effective precision ('bf16' | 'fp16' | '4bit' | 'fp32').

    In 'auto' mode:
      - ROCm (AMD MI300X etc.) defaults to native `bf16` (no bitsandbytes needed).
      - CUDA (Colab T4/L4/A100) preserves each script's `cuda_default` for reproducibility.
      - CPU falls back to `fp32`.
    """
    req = (requested or "auto").strip().lower()
    valid = {"auto", "bf16", "fp16", "4bit", "fp32"}
    if req not in valid:
        raise ValueError(f"Unsupported --precision '{requested}'. Choose from {sorted(valid)}.")

    info = hw if hw is not None else detect_hardware()
    if req == "auto":
        if info.is_rocm:
            return rocm_default if info.bf16_supported else "fp16"
        if info.is_cuda:
            if cuda_default == "bf16" and not info.bf16_supported:
                return "fp16"
            return cuda_default
        return cpu_default

    if req == "bf16" and info.has_gpu and not info.bf16_supported:
        print(
            f"[runtime] warning: --precision bf16 requested on {info.device_name} ({info.arch_or_sm}) "
            f"without native bf16 support; continuing as requested.",
            flush=True,
        )
    return req


def resolve_backend(
    requested: str = "auto",
    *,
    hw: HardwareInfo | None = None,
    has_unsloth: bool | None = None,
) -> str:
    """Resolve training loader backend: 'unsloth' (CUDA fast path) or 'hf' (ROCm/portable path)."""
    req = (requested or "auto").strip().lower()
    if req not in {"auto", "unsloth", "hf"}:
        raise ValueError(f"Unsupported --backend '{requested}'. Choose from auto, unsloth, hf.")
    info = hw if hw is not None else detect_hardware()
    if req != "auto":
        return req
    if info.is_rocm or not info.has_gpu:
        return "hf"
    unsloth_ok = (importlib.util.find_spec("unsloth") is not None) if has_unsloth is None else has_unsloth
    return "unsloth" if unsloth_ok else "hf"


def resolve_model_id_for_precision(model_id: str, precision: str) -> str:
    """Remap known pre-quantized bnb-4bit default IDs to native weights when running bf16/fp16."""
    if precision in ("bf16", "fp16", "fp32") and model_id in BNB_TO_NATIVE_MODEL_MAP:
        native_id = BNB_TO_NATIVE_MODEL_MAP[model_id]
        print(
            f"[runtime] remapped 4-bit default '{model_id}' -> native '{native_id}' for precision={precision}",
            flush=True,
        )
        return native_id
    return model_id


def precision_to_torch_dtype(precision: str) -> Any:
    import torch

    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return torch.float32


def _from_pretrained_dtype_kwargs(model_cls: Any, torch_dtype: Any) -> dict[str, Any]:
    """Use `dtype=` on newer Transformers and fall back to `torch_dtype=` on older ROCm images."""
    try:
        params = inspect.signature(model_cls.from_pretrained).parameters
        if "dtype" in params:
            return {"dtype": torch_dtype}
    except (TypeError, ValueError):
        pass
    return {"torch_dtype": torch_dtype}


def load_causal_lm(
    model_id: str,
    *,
    precision: str = "auto",
    cuda_default: str = "4bit",
    rocm_default: str = "bf16",
    attn_implementation: str = "sdpa",
    device_map: Any = "auto",
    trust_remote_code: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load an AutoModelForCausalLM + AutoTokenizer cleanly on CUDA or ROCm.

    - In `4bit` mode: lazily imports `BitsAndBytesConfig` (NF4 double-quant).
    - In `bf16` / `fp16` / `fp32` mode: zero `bitsandbytes` dependency.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hw = detect_hardware()
    eff_precision = resolve_precision(
        precision, hw=hw, cuda_default=cuda_default, rocm_default=rocm_default
    )
    eff_model_id = resolve_model_id_for_precision(model_id, eff_precision)
    tokenizer = AutoTokenizer.from_pretrained(eff_model_id, trust_remote_code=trust_remote_code)

    common_kwargs: dict[str, Any] = {
        "attn_implementation": attn_implementation,
        "trust_remote_code": trust_remote_code,
    }
    if hw.has_gpu and device_map is not None:
        common_kwargs["device_map"] = device_map

    if eff_precision == "4bit":
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if hw.bf16_supported else torch.float16
        # Preserve exact fp16 compute dtype on CUDA T4/L4 (non-bf16 or explicit 4bit compat)
        if hw.is_cuda and not hw.bf16_supported:
            compute_dtype = torch.float16
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            eff_model_id,
            quantization_config=bnb_cfg,
            **common_kwargs,
        )
    else:
        t_dtype = precision_to_torch_dtype(eff_precision)
        dtype_kw = _from_pretrained_dtype_kwargs(AutoModelForCausalLM, t_dtype)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                eff_model_id,
                **dtype_kw,
                **common_kwargs,
            )
        except TypeError:
            # Older transformers builds may reject `dtype=` even when **kwargs accepts it.
            model = AutoModelForCausalLM.from_pretrained(
                eff_model_id,
                torch_dtype=t_dtype,
                **common_kwargs,
            )

    runtime_meta: dict[str, Any] = {
        **hw.to_dict(),
        "precision": eff_precision,
        "model_id_requested": model_id,
        "model_id_resolved": eff_model_id,
        "attn_implementation": attn_implementation,
    }
    print(
        f"[runtime] loaded model={eff_model_id} precision={eff_precision} "
        f"backend={hw.backend} device={hw.device_name} attn={attn_implementation}",
        flush=True,
    )
    return model, tokenizer, runtime_meta


def prepare_lora_base(
    model: Any,
    *,
    precision: str,
    use_gradient_checkpointing: bool = False,
) -> Any:
    """Prepare a base model for PEFT LoRA in either 4-bit (k-bit) or native BF16/FP16 mode."""
    if precision == "4bit":
        from peft import prepare_model_for_kbit_training

        return prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=use_gradient_checkpointing
        )

    for p in model.parameters():
        p.requires_grad = False
    if use_gradient_checkpointing:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    return model


def sync_device() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def empty_cache() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def peak_vram_gb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / 1e9, 2)


def run_unit_test() -> None:
    mi300x = HardwareInfo("rocm", "AMD Instinct MI300X", "6.2.41133", "gfx942", 192.0, True)
    t4 = HardwareInfo("cuda", "Tesla T4", "12.4", "sm_7.5", 14.6, False)
    a100 = HardwareInfo("cuda", "NVIDIA A100-SXM4-40GB", "12.4", "sm_8.0", 40.0, True)
    cpu = HardwareInfo("cpu", "cpu", "none", "cpu", 0.0, False)

    # Precision auto-resolution
    assert resolve_precision("auto", hw=mi300x, cuda_default="4bit") == "bf16"
    assert resolve_precision("auto", hw=mi300x, cuda_default="fp16") == "bf16"
    assert resolve_precision("auto", hw=t4, cuda_default="4bit") == "4bit"
    assert resolve_precision("auto", hw=t4, cuda_default="fp16") == "fp16"
    assert resolve_precision("auto", hw=t4, cuda_default="bf16") == "fp16"
    assert resolve_precision("auto", hw=a100, cuda_default="bf16") == "bf16"
    assert resolve_precision("auto", hw=cpu) == "fp32"
    assert resolve_precision("bf16", hw=a100) == "bf16"
    assert resolve_precision("4bit", hw=mi300x) == "4bit"

    # Backend auto-resolution
    assert resolve_backend("auto", hw=mi300x, has_unsloth=True) == "hf"
    assert resolve_backend("auto", hw=t4, has_unsloth=True) == "unsloth"
    assert resolve_backend("auto", hw=t4, has_unsloth=False) == "hf"
    assert resolve_backend("hf", hw=a100, has_unsloth=True) == "hf"

    # Model ID remapping for native precision
    assert resolve_model_id_for_precision("unsloth/Qwen3-4B-unsloth-bnb-4bit", "bf16") == "Qwen/Qwen3-4B"
    assert resolve_model_id_for_precision("unsloth/Qwen3-4B-unsloth-bnb-4bit", "4bit") == "unsloth/Qwen3-4B-unsloth-bnb-4bit"
    assert resolve_model_id_for_precision("occ-ai/OCC-4B", "bf16") == "occ-ai/OCC-4B"

    print("DEVICE_RUNTIME_UNIT_TEST_PASSED")


def main() -> None:
    p = argparse.ArgumentParser(description="Shared CUDA/ROCm runtime helper")
    p.add_argument("--unit-test", action="store_true")
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    if args.unit_test:
        run_unit_test()
    elif args.probe:
        print_hardware_info(require_gpu=False)
    else:
        run_unit_test()


if __name__ == "__main__":
    main()
