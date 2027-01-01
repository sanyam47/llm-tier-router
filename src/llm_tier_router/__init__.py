"""llm-tier-router: Zero-dependency 2-axis hardware & model tier router for AI agent harnesses."""

from .router import (
    HardwareProfile,
    RuntimePolicy,
    detect_hardware,
    infer_model_params_b,
    resolve_runtime_policy,
)

__version__ = "0.1.0"
__all__ = [
    "HardwareProfile",
    "RuntimePolicy",
    "detect_hardware",
    "infer_model_params_b",
    "resolve_runtime_policy",
    "__version__",
]
