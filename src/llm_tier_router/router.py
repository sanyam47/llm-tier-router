"""
Zero-dependency 2-axis Hardware & Model Tier Router for local and cloud AI agent harnesses.

Axis 1 — Model Tier (`compact` | `balanced` | `frontier`):
  Controls reasoning & harness rules (tool schema simplicity, validation retries,
  subagent spawning permission, child step cap).

Axis 2 — Hardware Tier (`cpu_low` | `edge_gpu` | `pro_gpu` | `cloud`):
  Controls safe resource limits (context window, history compaction turns,
  observation char cap, parallel subagent concurrency, embedding runtime),
  grounded in real-time free VRAM, quantization density, and KV-cache headroom.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import subprocess
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

_CLOUD_PREFIXES: Tuple[str, ...] = (
    "cloud:",
    "openai:",
    "gemini:",
    "anthropic:",
    "groq:",
    "openrouter:",
    "deepseek:",
    "cohere:",
    "xai:",
)
_CLOUD_MODEL_HINTS: Tuple[str, ...] = (
    "gpt-4",
    "gpt-5",
    "o1",
    "o3",
    "o4",
    "claude-",
    "gemini-",
    "sonar-",
    "mistral-large",
    "mistral-medium",
    "command-r",
    "grok-",
    "qwen-max",
    "qwen-plus",
)

_MOE_RE = re.compile(r"(?<!\d)(\d{1,2})\s*x\s*(\d+(?:\.\d+)?)\s*b\b", re.IGNORECASE)
# Require >=2 digits for 'm' suffix (e.g. 135m, 500m) so context tags like '1m'/'2m' aren't parsed as params.
_PARAM_RE = re.compile(
    r"(?<![a-z0-9.])(?:(\d+(?:\.\d+)?)\s*(b)|(\d{2,4}(?:\.\d+)?)\s*(m))\b",
    re.IGNORECASE,
)

# Approximate GB of VRAM per billion model parameters by quantization level
# (includes slight GGUF/tensor metadata padding).
_QUANT_GB_PER_B: Dict[str, float] = {
    "q2": 0.35,
    "q3": 0.48,
    "q4": 0.65,
    "q5": 0.78,
    "q6": 0.90,
    "q8": 1.12,
    "fp16": 2.08,
    "bf16": 2.08,
    "fp32": 4.12,
    "unknown": 0.70,  # Typical local Q4_K_M / Q5 default
}

_QUANT_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:^|[^a-z0-9])(f32|fp32)(?:$|[^a-z0-9])", re.IGNORECASE), "fp32"),
    (re.compile(r"(?:^|[^a-z0-9])(bf16)(?:$|[^a-z0-9])", re.IGNORECASE), "bf16"),
    (re.compile(r"(?:^|[^a-z0-9])(f16|fp16|half)(?:$|[^a-z0-9])", re.IGNORECASE), "fp16"),
    (re.compile(r"(?:^|[^a-z0-9])(q8[_a-z0-9]*|int8|fp8)(?:$|[^a-z0-9])", re.IGNORECASE), "q8"),
    (re.compile(r"(?:^|[^a-z0-9])(q6[_a-z0-9]*)(?:$|[^a-z0-9])", re.IGNORECASE), "q6"),
    (re.compile(r"(?:^|[^a-z0-9])(q5[_a-z0-9]*)(?:$|[^a-z0-9])", re.IGNORECASE), "q5"),
    (
        re.compile(
            r"(?:^|[^a-z0-9])(q4[_a-z0-9]*|iq4[_a-z0-9]*|int4|nf4|awq|gptq|exl2)(?:$|[^a-z0-9])",
            re.IGNORECASE,
        ),
        "q4",
    ),
    (re.compile(r"(?:^|[^a-z0-9])(q3[_a-z0-9]*|iq3[_a-z0-9]*)(?:$|[^a-z0-9])", re.IGNORECASE), "q3"),
    (re.compile(r"(?:^|[^a-z0-9])(q2[_a-z0-9]*|iq2[_a-z0-9]*)(?:$|[^a-z0-9])", re.IGNORECASE), "q2"),
)

_CTX_STEPS: Tuple[int, ...] = (32_768, 24_576, 16_384, 12_288, 8_192, 6_144, 4_096, 2_048, 1_024)

_HW_CACHE_LOCK = threading.Lock()
_HW_CACHE: Optional[Tuple[float, "HardwareProfile"]] = None
_DEFAULT_HW_CACHE_TTL_S = 15.0

_OLLAMA_CACHE_LOCK = threading.Lock()
_OLLAMA_CACHE: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
_DEFAULT_OLLAMA_CACHE_TTL_S = 600.0


@dataclass(frozen=True)
class GpuDevice:
    """Single detected GPU or unified-memory compute device."""

    name: str
    vendor: str                 # "nvidia" | "amd" | "apple" | "unknown"
    vram_total_gb: float
    vram_free_gb: float
    is_unified_memory: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HardwareProfile:
    """Detected or supplied host compute profile."""

    has_gpu: bool
    vram_total_gb: float
    ram_total_gb: float
    cpu_count: int
    gpu_name: Optional[str] = None
    vram_free_gb: Optional[float] = None
    ram_free_gb: Optional[float] = None
    gpu_vendor: str = "none"    # "nvidia" | "amd" | "apple" | "none"
    gpu_count: int = 0
    is_unified_memory: bool = False
    gpus: Tuple[GpuDevice, ...] = ()
    detection_source: str = "supplied"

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
    quantization: str = "unknown"
    estimated_vram_gb: float = 0.0
    kv_cache_gb: float = 0.0
    memory_clamped: bool = False
    offload_required: bool = False
    vram_free_gb: Optional[float] = None
    gpu_vendor: str = "none"
    gpu_count: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def clear_hardware_cache() -> None:
    """Clears the TTL hardware detection cache."""
    global _HW_CACHE
    with _HW_CACHE_LOCK:
        _HW_CACHE = None


def clear_ollama_cache() -> None:
    """Clears the cached Ollama /api/show metadata entries."""
    with _OLLAMA_CACHE_LOCK:
        _OLLAMA_CACHE.clear()


def _subprocess_kwargs(timeout: float = 3.0) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": timeout,
        "check": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return kwargs


def _parse_vm_stat_available_gb() -> Optional[float]:
    """Parses macOS `vm_stat` output to estimate available RAM in GB."""
    try:
        proc = subprocess.run(["vm_stat"], **_subprocess_kwargs(timeout=2.0))
        if proc.returncode != 0 or not proc.stdout:
            return None
        page_size = 4096
        m_ps = re.search(r"page size of\s+(\d+)\s+bytes", proc.stdout)
        if m_ps:
            page_size = int(m_ps.group(1))
        free_pages = 0
        for label in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
            m = re.search(rf"{label}:\s+(\d+)\.", proc.stdout)
            if m:
                free_pages += int(m.group(1))
        if free_pages > 0:
            return round((free_pages * page_size) / (1024 ** 3), 2)
    except Exception:
        pass
    return None


def _detect_ram_gb() -> Tuple[float, Optional[float]]:
    """Best-effort (total_gb, free_gb) physical RAM detection using stdlib only."""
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
                total = round(stat.ullTotalPhys / (1024 ** 3), 2)
                free = round(stat.ullAvailPhys / (1024 ** 3), 2)
                return total, free
        except Exception:
            pass
    else:
        total_gb: Optional[float] = None
        free_gb: Optional[float] = None

        # Linux /proc/meminfo gives exact MemTotal & MemAvailable
        try:
            if os.path.exists("/proc/meminfo"):
                with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as fh:
                    meminfo = fh.read()
                m_total = re.search(r"^MemTotal:\s+(\d+)\s+kB", meminfo, re.MULTILINE)
                m_avail = re.search(r"^MemAvailable:\s+(\d+)\s+kB", meminfo, re.MULTILINE)
                if m_total:
                    total_gb = round(int(m_total.group(1)) / (1024 ** 2), 2)
                if m_avail:
                    free_gb = round(int(m_avail.group(1)) / (1024 ** 2), 2)
                if total_gb:
                    return total_gb, free_gb
        except Exception:
            pass

        # macOS sysctl hw.memsize + vm_stat
        if platform.system() == "Darwin":
            try:
                proc = subprocess.run(["sysctl", "-n", "hw.memsize"], **_subprocess_kwargs(timeout=2.0))
                if proc.returncode == 0 and proc.stdout.strip().isdigit():
                    total_gb = round(int(proc.stdout.strip()) / (1024 ** 3), 2)
                    free_gb = _parse_vm_stat_available_gb()
                    return total_gb, free_gb
            except Exception:
                pass

        try:
            if hasattr(os, "sysconf"):
                pages = os.sysconf("SC_PHYS_PAGES")
                page_size = os.sysconf("SC_PAGE_SIZE")
                if pages > 0 and page_size > 0:
                    total_gb = round((pages * page_size) / (1024 ** 3), 2)
                    if hasattr(os, "sysconf") and "SC_AVPHYS_PAGES" in os.sysconf_names:
                        avail_pages = os.sysconf("SC_AVPHYS_PAGES")
                        if avail_pages >= 0:
                            free_gb = round((avail_pages * page_size) / (1024 ** 3), 2)
                    return total_gb, free_gb
        except Exception:
            pass

    return 8.0, None


def _detect_nvidia_gpus() -> Tuple[GpuDevice, ...]:
    """Queries nvidia-smi for ALL NVIDIA GPUs (name, total VRAM, free VRAM)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            **_subprocess_kwargs(timeout=3.0),
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return ()
        devices = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            name = parts[0] or "NVIDIA GPU"
            total_gb = round(float(parts[1]) / 1024.0, 2)
            free_gb = round(float(parts[2]) / 1024.0, 2) if len(parts) >= 3 else total_gb
            free_gb = max(0.0, min(free_gb, total_gb))
            devices.append(
                GpuDevice(
                    name=name,
                    vendor="nvidia",
                    vram_total_gb=total_gb,
                    vram_free_gb=free_gb,
                    is_unified_memory=False,
                )
            )
        return tuple(devices)
    except Exception:
        return ()


def _detect_amd_rocm_gpus() -> Tuple[GpuDevice, ...]:
    """Queries rocm-smi JSON output for ALL AMD ROCm GPUs."""
    try:
        proc = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--showproductname", "--json"],
            **_subprocess_kwargs(timeout=3.0),
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return ()
        raw = proc.stdout.strip()
        start = raw.find("{")
        if start < 0:
            return ()
        data = json.loads(raw[start:])
        if not isinstance(data, dict):
            return ()

        devices = []
        for key, info in sorted(data.items()):
            if not isinstance(info, dict):
                continue
            total_b = info.get("VRAM Total Memory (B)")
            used_b = info.get("VRAM Total Used Memory (B)")
            if total_b is None:
                continue
            try:
                total_val = float(total_b)
                used_val = float(used_b) if used_b is not None else 0.0
            except (TypeError, ValueError):
                continue
            if total_val <= 0:
                continue
            total_gb = round(total_val / (1024 ** 3), 2)
            free_gb = round(max(0.0, total_val - used_val) / (1024 ** 3), 2)
            card_name = (
                str(info.get("Card series") or info.get("Card Series") or info.get("Card Model") or "").strip()
                or f"AMD ROCm GPU ({key})"
            )
            devices.append(
                GpuDevice(
                    name=card_name,
                    vendor="amd",
                    vram_total_gb=total_gb,
                    vram_free_gb=free_gb,
                    is_unified_memory=False,
                )
            )
        return tuple(devices)
    except Exception:
        return ()


def _detect_apple_silicon(ram_total_gb: float, ram_free_gb: Optional[float]) -> Tuple[GpuDevice, ...]:
    """Detects Apple Silicon unified memory budget via sysctl + available RAM."""
    if platform.system() != "Darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        return ()
    if ram_total_gb <= 0:
        return ()

    chip_name = "Apple Silicon"
    try:
        proc = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], **_subprocess_kwargs(timeout=2.0))
        if proc.returncode == 0 and proc.stdout.strip():
            chip_name = proc.stdout.strip()
    except Exception:
        pass

    wired_limit_gb: Optional[float] = None
    try:
        proc = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], **_subprocess_kwargs(timeout=2.0))
        if proc.returncode == 0 and proc.stdout.strip().isdigit():
            val_mb = int(proc.stdout.strip())
            if val_mb > 0:
                wired_limit_gb = val_mb / 1024.0
    except Exception:
        pass

    default_fraction = 0.70 if ram_total_gb >= 16.0 else 0.60
    metal_budget = ram_total_gb * default_fraction
    if wired_limit_gb is not None:
        metal_budget = min(wired_limit_gb, ram_total_gb * 0.85)
    total_gb = round(max(1.0, metal_budget), 2)

    if ram_free_gb is not None:
        free_gb = round(max(0.0, min(total_gb, ram_free_gb * 0.85)), 2)
    else:
        free_gb = round(total_gb * 0.80, 2)

    return (
        GpuDevice(
            name=f"{chip_name} (Unified Memory)",
            vendor="apple",
            vram_total_gb=total_gb,
            vram_free_gb=free_gb,
            is_unified_memory=True,
        ),
    )


def detect_hardware(
    *,
    force_refresh: bool = False,
    cache_ttl_s: float = _DEFAULT_HW_CACHE_TTL_S,
) -> HardwareProfile:
    """
    Detects host RAM, CPU count, and GPU VRAM (NVIDIA multi-GPU -> AMD ROCm ->
    Apple Silicon unified memory -> CPU RAM fallback) using stdlib only.

    Results are cached for `cache_ttl_s` seconds to avoid repeated subprocess spawns
    on hot routing paths.
    """
    global _HW_CACHE
    now = time.monotonic()
    if not force_refresh and cache_ttl_s > 0:
        with _HW_CACHE_LOCK:
            if _HW_CACHE is not None and (now - _HW_CACHE[0]) < cache_ttl_s:
                return _HW_CACHE[1]

    ram_total_gb, ram_free_gb = _detect_ram_gb()
    cpus = max(1, os.cpu_count() or 1)

    devices = _detect_nvidia_gpus()
    source = "nvidia-smi"
    if not devices:
        devices = _detect_amd_rocm_gpus()
        source = "rocm-smi"
    if not devices:
        devices = _detect_apple_silicon(ram_total_gb, ram_free_gb)
        source = "apple-silicon"

    if devices:
        total_vram = round(sum(d.vram_total_gb for d in devices), 2)
        free_vram = round(sum(d.vram_free_gb for d in devices), 2)
        vendor = devices[0].vendor
        is_unified = any(d.is_unified_memory for d in devices)
        if len(devices) == 1:
            gpu_name = devices[0].name
        else:
            gpu_name = f"{len(devices)}x {devices[0].name}"
        profile = HardwareProfile(
            has_gpu=True,
            vram_total_gb=total_vram,
            ram_total_gb=ram_total_gb,
            cpu_count=cpus,
            gpu_name=gpu_name,
            vram_free_gb=free_vram,
            ram_free_gb=ram_free_gb,
            gpu_vendor=vendor,
            gpu_count=len(devices),
            is_unified_memory=is_unified,
            gpus=devices,
            detection_source=source,
        )
    else:
        profile = HardwareProfile(
            has_gpu=False,
            vram_total_gb=0.0,
            ram_total_gb=ram_total_gb,
            cpu_count=cpus,
            gpu_name=None,
            vram_free_gb=0.0,
            ram_free_gb=ram_free_gb,
            gpu_vendor="none",
            gpu_count=0,
            is_unified_memory=False,
            gpus=(),
            detection_source="ram-fallback",
        )

    with _HW_CACHE_LOCK:
        _HW_CACHE = (now, profile)
    return profile


def _is_cloud_model_name(
    model_name: str,
    *,
    extra_cloud_prefixes: Optional[Iterable[str]] = None,
    extra_cloud_hints: Optional[Iterable[str]] = None,
) -> bool:
    low = (model_name or "").strip().lower()
    if not low:
        return False
    prefixes = _CLOUD_PREFIXES + tuple(str(p).lower() for p in (extra_cloud_prefixes or ()))
    if low.startswith(prefixes):
        return True
    hints = _CLOUD_MODEL_HINTS + tuple(str(h).lower() for h in (extra_cloud_hints or ()))
    return any(tok in low for tok in hints)


def _is_moe_model_name(model_name: str) -> bool:
    return bool(_MOE_RE.search(model_name or ""))


def infer_model_params_b(model_name: str) -> Optional[float]:
    """
    Infers approximate parameter count (in billions) from common model tags.

    Examples:
      - ``"llama3.2:1b"`` -> ``1.0``
      - ``"smollm2:500m"`` -> ``0.5``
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
        if m.group(1) is not None:
            return round(float(m.group(1)), 2)
        return round(float(m.group(3)) / 1000.0, 3)
    return None


def infer_quantization(model_name: str, quantization_level: Optional[str] = None) -> str:
    """
    Normalizes quantization level from an explicit metadata string (e.g. Ollama
    `details.quantization_level`) or model tag (e.g. `llama3:8b-q4_K_M`, `qwen3:8b-fp16`).
    Returns one of: `q2`, `q3`, `q4`, `q5`, `q6`, `q8`, `fp16`, `bf16`, `fp32`, `unknown`.
    """
    for candidate in (quantization_level, model_name):
        if not candidate:
            continue
        text = str(candidate).strip()
        for pat, norm in _QUANT_PATTERNS:
            if pat.search(text):
                return norm
    return "unknown"


def estimate_model_memory_gb(
    param_billions: float,
    quantization: str = "q4",
    context_window: int = 4096,
    *,
    is_moe: bool = False,
) -> Dict[str, float]:
    """
    Estimates total local runtime memory footprint in GB:
      total_gb = weights_gb + kv_cache_gb + runtime_overhead_gb

    Uses a realistic GQA-aware KV-cache approximation and runtime buffer so long
    contexts don't silently OOM consumer GPUs.
    """
    params = max(0.1, float(param_billions))
    q_key = infer_quantization("", quantization) if quantization not in _QUANT_GB_PER_B else quantization
    gb_per_b = _QUANT_GB_PER_B.get(q_key, _QUANT_GB_PER_B["unknown"])

    weights_gb = params * gb_per_b
    # GQA-aware KV-cache approximation (scales sub-linearly with parameter count).
    # For MoE, active KV footprint is typically closer to a dense sub-model than total params.
    kv_param_eff = (params * 0.55) if is_moe else params
    ctx = max(256, int(context_window))
    kv_cache_gb = 0.000018 * (kv_param_eff ** 0.7) * ctx
    runtime_overhead_gb = 0.25 if params < 2.0 else 0.60

    return {
        "weights_gb": round(weights_gb, 2),
        "kv_cache_gb": round(kv_cache_gb, 2),
        "runtime_overhead_gb": round(runtime_overhead_gb, 2),
        "total_gb": round(weights_gb + kv_cache_gb + runtime_overhead_gb, 2),
    }


def query_ollama_model_metadata(
    model_name: str,
    ollama_url: str,
    *,
    timeout_s: float = 1.5,
    cache_ttl_s: float = _DEFAULT_OLLAMA_CACHE_TTL_S,
) -> Dict[str, Any]:
    """
    Opt-in helper that queries Ollama `/api/show` for exact parameter count,
    quantization level, and trained max context length on custom model aliases.
    Never called unless `ollama_url` is explicitly provided.
    """
    empty: Dict[str, Any] = {
        "param_billions": None,
        "quantization_level": None,
        "trained_max_ctx": None,
    }
    clean_model = (model_name or "").strip()
    clean_url = (ollama_url or "").strip().rstrip("/")
    if not clean_model or not clean_url:
        return empty

    cache_key = (clean_url.lower(), clean_model.lower())
    now = time.monotonic()
    if cache_ttl_s > 0:
        with _OLLAMA_CACHE_LOCK:
            cached = _OLLAMA_CACHE.get(cache_key)
            if cached and (now - cached[0]) < cache_ttl_s:
                return dict(cached[1])

    out = dict(empty)
    try:
        req = urllib.request.Request(
            f"{clean_url}/api/show",
            data=json.dumps({"name": clean_model}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            info = json.loads(resp.read().decode("utf-8"))

        details = info.get("details") or {}
        out["param_billions"] = infer_model_params_b(str(details.get("parameter_size") or ""))
        if out["param_billions"] is None:
            out["param_billions"] = infer_model_params_b(str(details.get("family") or ""))
        quant = details.get("quantization_level")
        if quant:
            out["quantization_level"] = str(quant)

        model_info = info.get("model_info") or {}
        for k, v in model_info.items():
            if str(k).endswith(".context_length") and isinstance(v, (int, float)) and v > 0:
                out["trained_max_ctx"] = int(v)
                break
        if out["trained_max_ctx"] is None:
            params_txt = str(info.get("parameters") or "")
            m_ctx = re.search(r"\bnum_ctx\s+(\d+)", params_txt)
            if m_ctx:
                out["trained_max_ctx"] = int(m_ctx.group(1))
    except Exception:
        return empty

    with _OLLAMA_CACHE_LOCK:
        _OLLAMA_CACHE[cache_key] = (now, out)
    return dict(out)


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


def _compute_tier_max_context(
    hw_tier: str,
    vram_total_gb: float,
    vram_free_gb: float,
    ram_gb: float,
    provider_max_ctx: Optional[int],
) -> int:
    if hw_tier == "cloud":
        base = 128_000
        if provider_max_ctx and provider_max_ctx > 0:
            return max(4096, min(int(provider_max_ctx), 1_048_576))
        return base

    headroom = vram_free_gb if vram_free_gb > 0 else vram_total_gb
    if hw_tier == "pro_gpu":
        ctx = 32_768 if (vram_total_gb >= 24.0 and headroom >= 12.0) else (16_384 if headroom >= 6.0 else 8_192)
    elif hw_tier == "edge_gpu":
        if vram_total_gb >= 12.0 and headroom >= 6.0:
            ctx = 16_384
        elif vram_total_gb >= 8.0 and headroom >= 5.0:
            ctx = 8_192
        else:
            ctx = 4_096
    else:
        ctx = 4_096 if ram_gb >= 8.0 else 2_048

    if provider_max_ctx and provider_max_ctx > 0:
        ctx = min(ctx, int(provider_max_ctx))
    return ctx


def _fit_context_to_memory(
    ceiling_ctx: int,
    memory_budget_gb: float,
    param_b: Optional[float],
    quantization: str,
    *,
    is_moe: bool = False,
) -> Tuple[int, Dict[str, float], bool, bool]:
    """
    Fits context window into `memory_budget_gb` accounting for weights, KV-cache,
    and runtime overhead.

    Returns: `(allocated_ctx, mem_estimate, memory_clamped, offload_required)`
    """
    if param_b is None or memory_budget_gb <= 0:
        return ceiling_ctx, {"weights_gb": 0.0, "kv_cache_gb": 0.0, "total_gb": 0.0}, False, False

    candidates = [ceiling_ctx] + [c for c in _CTX_STEPS if c < ceiling_ctx]
    best_mem = estimate_model_memory_gb(param_b, quantization, ceiling_ctx, is_moe=is_moe)
    if best_mem["total_gb"] <= memory_budget_gb:
        return ceiling_ctx, best_mem, False, False

    # Try stepping context window down until total fits in budget
    for ctx in candidates[1:]:
        mem = estimate_model_memory_gb(param_b, quantization, ctx, is_moe=is_moe)
        if mem["total_gb"] <= memory_budget_gb:
            return ctx, mem, True, False

    # Even minimal 1024 ctx does not fit wholly in budget -> offload required
    min_ctx = min(ceiling_ctx, 2048 if memory_budget_gb >= 4.0 else 1024)
    min_mem = estimate_model_memory_gb(param_b, quantization, min_ctx, is_moe=is_moe)
    return min_ctx, min_mem, True, True


def _scale_compaction(context_window: int, model_tier: str) -> Tuple[int, int]:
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
    vram_free_gb: Optional[float] = None,
    ram_gb: Optional[float] = None,
    has_gpu: Optional[bool] = None,
    is_cloud: Optional[bool] = None,
    param_billions: Optional[float] = None,
    quantization: Optional[str] = None,
    provider_max_ctx: Optional[int] = None,
    ollama_url: Optional[str] = None,
    extra_cloud_prefixes: Optional[Iterable[str]] = None,
    extra_cloud_hints: Optional[Iterable[str]] = None,
) -> RuntimePolicy:
    """
    Computes a safe, adaptive 2-axis runtime policy for any local or cloud LLM.

    - All hardware & model parameters can be auto-detected or explicitly supplied
      for deterministic testing and multi-tenant servers.
    - For local models, context window is bounded by BOTH hardware tier ceiling and
      real memory fit (`weights + KV-cache + runtime_overhead <= free_vram_or_ram`).
    - Setting `ollama_url` opts into querying `/api/show` for custom local aliases.
    """
    clean_model = str(model_name or "").strip()
    cloud_flag = (
        _is_cloud_model_name(
            clean_model,
            extra_cloud_prefixes=extra_cloud_prefixes,
            extra_cloud_hints=extra_cloud_hints,
        )
        if is_cloud is None
        else bool(is_cloud)
    )

    ollama_meta: Dict[str, Any] = {}
    if not cloud_flag and ollama_url:
        ollama_meta = query_ollama_model_metadata(clean_model, ollama_url)

    params = (
        float(param_billions)
        if param_billions is not None
        else (infer_model_params_b(clean_model) or ollama_meta.get("param_billions"))
    )
    eff_quant = infer_quantization(
        clean_model,
        quantization if quantization is not None else ollama_meta.get("quantization_level"),
    )
    eff_provider_ctx = provider_max_ctx if provider_max_ctx is not None else ollama_meta.get("trained_max_ctx")

    hw = hardware if hardware is not None else (
        HardwareProfile(has_gpu=False, vram_total_gb=0.0, ram_total_gb=0.0, cpu_count=1, detection_source="cloud")
        if cloud_flag and vram_gb is None and ram_gb is None and has_gpu is None
        else detect_hardware()
    )

    eff_vram_total = hw.vram_total_gb if vram_gb is None else max(0.0, float(vram_gb))
    if vram_free_gb is not None:
        eff_vram_free = max(0.0, float(vram_free_gb))
    elif vram_gb is not None:
        # Caller specified total VRAM explicitly without overriding free VRAM
        eff_vram_free = eff_vram_total
    elif hw.vram_free_gb is not None:
        eff_vram_free = max(0.0, float(hw.vram_free_gb))
    else:
        eff_vram_free = eff_vram_total

    eff_ram_total = hw.ram_total_gb if ram_gb is None else max(0.0, float(ram_gb))
    eff_ram_free = hw.ram_free_gb if (ram_gb is None and hw.ram_free_gb is not None) else eff_ram_total
    eff_has_gpu = (eff_vram_total > 0.0) if has_gpu is None else bool(has_gpu)

    model_tier = _classify_model_tier(cloud_flag, params)
    hw_tier = _classify_hw_tier(cloud_flag, eff_has_gpu, eff_vram_total)

    ceiling_ctx = _compute_tier_max_context(hw_tier, eff_vram_total, eff_vram_free, eff_ram_total, eff_provider_ctx)

    mem_clamped = False
    offload_required = False
    est_vram = 0.0
    kv_gb = 0.0
    if cloud_flag:
        ctx = ceiling_ctx
    else:
        # GPU memory budget uses free VRAM; CPU-only uses ~75% of free system RAM.
        memory_budget = eff_vram_free if eff_has_gpu else (eff_ram_free * 0.75)
        ctx, mem, mem_clamped, offload_required = _fit_context_to_memory(
            ceiling_ctx,
            memory_budget,
            params,
            eff_quant,
            is_moe=_is_moe_model_name(clean_model),
        )
        est_vram = mem.get("total_gb", 0.0)
        kv_gb = mem.get("kv_cache_gb", 0.0)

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
        max_conc = 3 if not offload_required else 1
        child_steps = 20 if model_tier == "frontier" else 12
    else:
        max_conc = 1
        child_steps = 12 if model_tier == "balanced" else 20

    embed_runtime = "onnx_int8" if (not cloud_flag and 0.0 < eff_ram_total <= 8.5) else "pytorch"

    extras = []
    if mem_clamped:
        extras.append(f"mem_clamped(est={est_vram}GB, kv={kv_gb}GB)")
    if offload_required:
        extras.append("cpu_offload_required")
    extra_str = f" [{', '.join(extras)}]" if extras else ""

    eff_vendor = "cloud" if cloud_flag else hw.gpu_vendor
    reason = (
        f"model={model_tier} (params={params}B, quant={eff_quant}, cloud={cloud_flag}), "
        f"hw={hw_tier} (vendor={eff_vendor}, vram_free={eff_vram_free}/{eff_vram_total}GB, "
        f"ram={eff_ram_total}GB) -> ctx={ctx}, schema={schema_mode}, subagents={max_conc}{extra_str}"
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
        quantization=eff_quant,
        estimated_vram_gb=est_vram,
        kv_cache_gb=kv_gb,
        memory_clamped=mem_clamped,
        offload_required=offload_required,
        vram_free_gb=eff_vram_free if not cloud_flag else None,
        gpu_vendor=hw.gpu_vendor if not cloud_flag else "cloud",
        gpu_count=hw.gpu_count if not cloud_flag else 0,
    )
