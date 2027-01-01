"""
Zero-dependency 2-axis Hardware & Model Tier Router for local and cloud AI agent harnesses.

Axis 1 — Model Tier (`compact` | `balanced` | `frontier`):
  Controls reasoning & harness rules (tool schema simplicity, validation retries,
  subagent spawning permission, child step cap).

Axis 2 — Hardware Tier (`cpu_low` | `edge_gpu` | `pro_gpu` | `cloud`):
  Controls safe resource limits (context window, history compaction turns,
  observation char cap, parallel subagent concurrency, embedding runtime).
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

_CLOUD_PREFIXES = ("cloud:", "openai:", "gemini:", "anthropic:", "groq:", "openrouter:", "deepseek:")
_CLOUD_MODEL_HINTS = (
    "gpt-4", "gpt-5", "o1", "o3", "o4",
    "claude-", "gemini-", "sonar-",
)

_MOE_RE = re.compile(r"(?<!\d)(\d{1,2})\s*x\s*(\d+(?:\.\d+)?)\s*b\b", re.IGNORECASE)
_PARAM_RE = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*b\b", re.IGNORECASE)


@dataclass(frozen=True)
class HardwareProfile:
    """Detected or supplied host compute profile."""
    has_gpu: bool
    vram_total_gb: float
    ram_total_gb: float
    cpu_count: int
    gpu_name: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimePolicy:
    """Computed 2-axis runtime policy for an agent harness."""
    model_name: str
    is_cloud: bool
    param_billions: Optional[float]
    model_tier: str                 # "compact" | "balanced" | "frontier"
    hw_tier: str                    # "cpu_low" | "edge_gpu" | "pro_gpu" | "cloud"
    context_window: int
    keep_recent_turns: int
    obs_char_cap: int
    tool_schema_mode: str           # "compact" | "full"
    tool_validation_retries: int
    can_spawn_subagents: bool
    max_concurrent_subagents: int
    subagent_max_depth: int
    subagent_max_steps: int
    embedding_runtime: str          # "onnx_int8" | "pytorch"
    reason: str

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _detect_ram_gb() -> float:
    """Best-effort total physical RAM detection without external dependencies."""
    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024 ** 3), 2)
        except Exception:
            pass
    else:
        try:
            if hasattr(os, "sysconf"):
                pages = os.sysconf("SC_PHYS_PAGES")
                page_size = os.sysconf("SC_PAGE_SIZE")
                if pages > 0 and page_size > 0:
                    return round((pages * page_size) / (1024 ** 3), 2)
        except Exception:
            pass
    return 8.0


def _detect_nvidia_gpu() -> tuple[bool, float, Optional[str]]:
    """Queries nvidia-smi (if present) for GPU name and total VRAM in GB."""
    kwargs: Dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": 3,
        "check": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            **kwargs,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 2:
                name = parts[0] or None
                vram_mb = float(parts[1])
                return True, round(vram_mb / 1024.0, 2), name
    except Exception:
        pass
    return False, 0.0, None


def detect_hardware() -> HardwareProfile:
    """Detects host RAM, CPU count, and NVIDIA GPU VRAM using stdlib only."""
    has_gpu, vram_gb, gpu_name = _detect_nvidia_gpu()
    ram_gb = _detect_ram_gb()
    cpus = max(1, os.cpu_count() or 1)
    return HardwareProfile(
        has_gpu=has_gpu,
        vram_total_gb=vram_gb,
        ram_total_gb=ram_gb,
        cpu_count=cpus,
        gpu_name=gpu_name,
    )


def _is_cloud_model_name(model_name: str) -> bool:
    low = (model_name or "").strip().lower()
    if not low:
        return False
    if low.startswith(_CLOUD_PREFIXES):
        return True
    return any(tok in low for tok in _CLOUD_MODEL_HINTS)


def infer_model_params_b(model_name: str) -> Optional[float]:
    """
    Infers approximate parameter count (in billions) from common model tags.

    Examples:
      - ``"llama3.2:1b"`` -> ``1.0``
      - ``"qwen3:14b"`` -> ``14.0``
      - ``"mixtral:8x7b"`` -> ``56.0`` (nominal total)
      - ``"cloud:gemini:gemini-2.5-flash"`` -> ``None``
    """
    low = (model_name or "").strip().lower()
    if not low:
        return None
    m_moe = _MOE_RE.search(low)
    if m_moe:
        experts = float(m_moe.group(1))
        per_expert = float(m_moe.group(2))
        return round(experts * per_expert, 2)
    m = _PARAM_RE.search(low)
    if m:
        return round(float(m.group(1)), 2)
    return None


def _classify_model_tier(is_cloud: bool, param_b: Optional[float]) -> str:
    if is_cloud:
        return "frontier"
    if param_b is None:
        return "balanced"
    if param_b < 7.0:
        return "compact"
    if param_b < 30.0:
        return "balanced"
    return "frontier"


def _classify_hw_tier(is_cloud: bool, has_gpu: bool, vram_gb: float) -> str:
    if is_cloud:
        return "cloud"
    if has_gpu and vram_gb >= 20.0:
        return "pro_gpu"
    if has_gpu and vram_gb > 0.0:
        return "edge_gpu"
    return "cpu_low"


def _compute_context_window(hw_tier: str, vram_gb: float, ram_gb: float, provider_max_ctx: Optional[int]) -> int:
    if hw_tier == "cloud":
        base = 128_000
        if provider_max_ctx and provider_max_ctx > 0:
            return max(4096, min(int(provider_max_ctx), 1_048_576))
        return base
    if hw_tier == "pro_gpu":
        ctx = 32_768 if vram_gb >= 24.0 else 16_384
    elif hw_tier == "edge_gpu":
        if vram_gb >= 12.0:
            ctx = 16_384
        elif vram_gb >= 8.0:
            ctx = 8_192
        else:
            ctx = 4_096
    else:
        ctx = 4_096 if ram_gb >= 8.0 else 2_048
    if provider_max_ctx and provider_max_ctx > 0:
        ctx = min(ctx, int(provider_max_ctx))
    return ctx


def _scale_compaction(context_window: int, model_tier: str) -> tuple[int, int]:
    """Returns (keep_recent_turns, obs_char_cap) scaled dynamically from context window."""
    if model_tier == "frontier":
        turns = max(12, min(48, context_window // 4096))
        obs = max(7500, min(60_000, int(context_window * 0.45)))
    elif model_tier == "balanced":
        turns = max(6, min(24, context_window // 2048))
        obs = max(4500, min(24_000, int(context_window * 0.40)))
    else:
        turns = max(4, min(10, context_window // 1024))
        obs = max(2000, min(8000, int(context_window * 0.35)))
    return turns, obs


def resolve_runtime_policy(
    model_name: str,
    *,
    hardware: Optional[HardwareProfile] = None,
    vram_gb: Optional[float] = None,
    ram_gb: Optional[float] = None,
    has_gpu: Optional[bool] = None,
    is_cloud: Optional[bool] = None,
    param_billions: Optional[float] = None,
    provider_max_ctx: Optional[int] = None,
) -> RuntimePolicy:
    """
    Computes a safe, adaptive 2-axis runtime policy for any local or cloud LLM.

    All hardware and model parameters can be auto-detected or explicitly supplied
    for deterministic testing and multi-tenant servers.
    """
    clean_model = str(model_name or "").strip()
    cloud_flag = _is_cloud_model_name(clean_model) if is_cloud is None else bool(is_cloud)
    params = infer_model_params_b(clean_model) if param_billions is None else float(param_billions)

    hw = hardware if hardware is not None else (
        HardwareProfile(has_gpu=False, vram_total_gb=0.0, ram_total_gb=0.0, cpu_count=1)
        if cloud_flag and vram_gb is None and ram_gb is None and has_gpu is None
        else detect_hardware()
    )

    eff_vram = hw.vram_total_gb if vram_gb is None else max(0.0, float(vram_gb))
    eff_ram = hw.ram_total_gb if ram_gb is None else max(0.0, float(ram_gb))
    eff_has_gpu = (eff_vram > 0.0) if has_gpu is None else bool(has_gpu)

    model_tier = _classify_model_tier(cloud_flag, params)
    hw_tier = _classify_hw_tier(cloud_flag, eff_has_gpu, eff_vram)
    ctx = _compute_context_window(hw_tier, eff_vram, eff_ram, provider_max_ctx)
    keep_turns, obs_cap = _scale_compaction(ctx, model_tier)

    schema_mode = "compact" if model_tier == "compact" else "full"
    retries = 0 if model_tier == "compact" else (1 if model_tier == "balanced" else 2)

    can_spawn = model_tier in ("balanced", "frontier")
    if not can_spawn:
        max_conc = 0
        child_steps = 0
    elif hw_tier == "cloud":
        max_conc = 5
        child_steps = 20
    elif hw_tier == "pro_gpu":
        max_conc = 3
        child_steps = 20 if model_tier == "frontier" else 12
    else:
        max_conc = 1
        child_steps = 12 if model_tier == "balanced" else 20

    # Embedding runtime: keep low-RAM hosts lean with quantized ONNX
    embed_runtime = "onnx_int8" if (not cloud_flag and 0.0 < eff_ram <= 8.5) else "pytorch"

    reason = (
        f"model={model_tier} (params={params}B, cloud={cloud_flag}), "
        f"hw={hw_tier} (vram={eff_vram}GB, ram={eff_ram}GB) -> "
        f"ctx={ctx}, schema={schema_mode}, subagents={max_conc}"
    )

    return RuntimePolicy(
        model_name=clean_model,
        is_cloud=cloud_flag,
        param_billions=params,
        model_tier=model_tier,
        hw_tier=hw_tier,
        context_window=ctx,
        keep_recent_turns=keep_turns,
        obs_char_cap=obs_cap,
        tool_schema_mode=schema_mode,
        tool_validation_retries=retries,
        can_spawn_subagents=can_spawn,
        max_concurrent_subagents=max_conc,
        subagent_max_depth=1 if can_spawn else 0,
        subagent_max_steps=child_steps,
        embedding_runtime=embed_runtime,
        reason=reason,
    )
