# llm-tier-router

[![PyPI version](https://img.shields.io/pypi/v/llm-tier-router.svg)](https://pypi.org/project/llm-tier-router/)
[![Python versions](https://img.shields.io/pypi/pyversions/llm-tier-router.svg)](https://pypi.org/project/llm-tier-router/)
[![Downloads](https://static.pepy.tech/badge/llm-tier-router)](https://pepy.tech/projects/llm-tier-router)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

**Zero-dependency 2-axis hardware & model tier router for local and cloud AI agent harnesses.**

Extracted from [Unleash-Agent](https://github.com/sanyam47/unleash-agent). Works on Windows, macOS, and Linux using only the Python standard library.

## Why?

Most AI agent harnesses hardcode one context window, one tool schema, and one subagent limit — causing small local models to crash/OOM on 6 GB laptops while artificially throttling 1M-context cloud models.

`llm-tier-router` computes a safe, adaptive runtime policy from **two independent axes** grounded in real-time memory headroom:

- **Axis 1 — Model Tier (`compact` | `balanced` | `frontier`):** controls reasoning rules (`tool_schema_mode`, `tool_validation_retries`, `can_spawn_subagents`, `subagent_max_steps`).
- **Axis 2 — Hardware Tier (`cpu_low` | `edge_gpu` | `pro_gpu` | `cloud`):** controls safe resource limits (`context_window`, `keep_recent_turns`, `obs_char_cap`, `max_concurrent_subagents`, `embedding_runtime`).

### What's New in `v0.2.0`
- **Multi-vendor & multi-GPU detection:** NVIDIA (`nvidia-smi`, all GPUs aggregated), AMD ROCm (`rocm-smi --json`), Apple Silicon unified memory (`sysctl` + `vm_stat` + `iogpu.wired_limit_mb`), and cross-platform RAM fallback.
- **Free VRAM + KV-cache memory fitting:** computes `weights_gb + kv_cache_gb + runtime_overhead_gb` against **free** VRAM (or available RAM on CPU), flagging `memory_clamped` and `offload_required`.
- **Quantization awareness:** parses `q2`/`q3`/`q4`/`q5`/`q6`/`q8`/`fp16`/`bf16`/`fp32` from model tags or metadata (`infer_quantization()`, `estimate_model_memory_gb()`).
- **Opt-in Ollama `/api/show` metadata probe:** pass `ollama_url="http://127.0.0.1:11434"` to resolve custom local aliases (parameter count, quantization level, trained max context). Disabled by default so routing stays 100% offline.
- **TTL caching:** caches hardware detection (15s default) and Ollama metadata (600s default) to avoid spawning subprocesses on hot paths.
- **Extensible cloud hints:** updated built-in cloud list + caller-supplied `extra_cloud_prefixes` / `extra_cloud_hints`.

## Install

```bash
pip install llm-tier-router
```

*(Local dev install: `pip install -e ".[dev]"`)*

## Quickstart

```python
from llm_tier_router import resolve_runtime_policy

# Local 3B model on a 6 GB laptop GPU (with only 5 GB free VRAM)
p1 = resolve_runtime_policy("llama3.2:3b-q4_K_M", vram_gb=6.0, vram_free_gb=5.0, ram_gb=16.0)
# -> model_tier='compact', hw_tier='edge_gpu', ctx=4096, offload_required=False

# Same 3B model in FP16 (~6.24 GB weights) detects CPU offload needed
p1_fp16 = resolve_runtime_policy("llama3.2:3b-fp16", vram_gb=6.0, vram_free_gb=5.0, ram_gb=16.0)
# -> memory_clamped=True, offload_required=True

# Local 14B model on a 24 GB workstation GPU
p2 = resolve_runtime_policy("qwen3:14b", vram_gb=24.0, ram_gb=64.0)
# -> model_tier='balanced', hw_tier='pro_gpu', ctx=32768, subagents=3

# Frontier cloud model with 1M context
p3 = resolve_runtime_policy("cloud:gemini:gemini-2.5-flash", provider_max_ctx=1_000_000)
# -> model_tier='frontier', hw_tier='cloud', ctx=1_000_000, keep_recent_turns=48, subagents=5

# Custom local Ollama alias with opt-in metadata lookup
p4 = resolve_runtime_policy("my-coding-bot", ollama_url="http://127.0.0.1:11434")
print(p4.as_dict())
```

## Verified Hardware Matrix

| Hardware / OS | Verification | Observed Behavior |
|---|---|---|
| **Windows + NVIDIA RTX 3050 6 GB** | Live (`nvidia-smi`) | `5.43/6.0 GB` free detected; `qwen3:8b-q4_K_M` flagged `mem_clamped, cpu_offload_required` |
| **Linux + Dual NVIDIA Tesla T4 (30 GB)** | Live (Kaggle `T4 x2`) | `gpu_count=2`, `29.12/30.0 GB` free; `qwen3:14b` → `32K ctx, 3 subagents`; `70b-q4` → `mem_clamped, 1 subagent` |
| **macOS Apple Silicon M1 (`arm64`)** | Live (GitHub Actions `macos-latest`) | `vendor=apple`, `is_unified_memory=True`, `4.2 GB` Metal budget / `2.62 GB` free via `vm_stat` |
| **Linux CPU (`py 3.10–3.12`) & Windows CPU (`py 3.12`)** | Live (GitHub Actions) | Safe RAM fallback & full unit test matrix passing |
| **AMD ROCm (`rocm-smi --json`)** | Unit-test mocked | Multi-card JSON parsing & VRAM headroom verified against schema mocks |

## Run Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT © 2027 Sanyam Asopa
