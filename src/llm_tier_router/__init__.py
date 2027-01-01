"""llm-tier-router: Zero-dependency 2-axis hardware & model tier router for AI agent harnesses."""

from .router import (
    GpuDevice,
    HardwareProfile,
    RuntimePolicy,
    clear_hardware_cache,
    clear_ollama_cache,
    detect_hardware,
    estimate_model_memory_gb,
    infer_model_params_b,
    infer_quantization,
    query_ollama_model_metadata,
    resolve_runtime_policy,
)

__version__ = "0.2.0"
__all__ = [
    "GpuDevice",
    "HardwareProfile",
    "RuntimePolicy",
    "clear_hardware_cache",
    "clear_ollama_cache",
    "detect_hardware",
    "estimate_model_memory_gb",
    "infer_model_params_b",
    "infer_quantization",
    "query_ollama_model_metadata",
    "resolve_runtime_policy",
    "__version__",
]
