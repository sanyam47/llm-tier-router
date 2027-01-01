# llm-tier-router

**Zero-dependency 2-axis hardware & model tier router for local and cloud AI agent harnesses.**

Extracted from [Unleash-Agent](https://github.com/sanyam47/unleash-agent). Works on Windows, macOS, and Linux using only the Python standard library.

## Why?

Most AI agent harnesses hardcode one context window, one tool schema, and one subagent limit — causing small local models to crash/OOM on 6 GB laptops while artificially throttling 1M-context cloud models.

`llm-tier-router` computes a safe, adaptive runtime policy from **two independent axes**:

- **Axis 1 — Model Tier (`compact` | `balanced` | `frontier`):** controls reasoning rules (`tool_schema_mode`, `tool_validation_retries`, `can_spawn_subagents`, `subagent_max_steps`).
- **Axis 2 — Hardware Tier (`cpu_low` | `edge_gpu` | `pro_gpu` | `cloud`):** controls resource limits (`context_window`, `keep_recent_turns`, `obs_char_cap`, `max_concurrent_subagents`, `embedding_runtime`).

## Install

```bash
pip install llm-tier-router
```

*(Local dev install: `pip install -e ".[dev]"`)*

## Quickstart

```python
from llm_tier_router import resolve_runtime_policy

# Local 3B model on a 6 GB laptop GPU
p1 = resolve_runtime_policy("llama3.2:3b", vram_gb=6.0, ram_gb=16.0)
# -> model_tier='compact', hw_tier='edge_gpu', ctx=4096, tool_schema_mode='compact', subagents=0

# Local 14B model on a 24 GB workstation GPU
p2 = resolve_runtime_policy("qwen3:14b", vram_gb=24.0, ram_gb=64.0)
# -> model_tier='balanced', hw_tier='pro_gpu', ctx=32768, tool_schema_mode='full', subagents=3

# Frontier cloud model with 1M context
p3 = resolve_runtime_policy("cloud:gemini:gemini-2.5-flash", provider_max_ctx=1_000_000)
# -> model_tier='frontier', hw_tier='cloud', ctx=1_000_000, keep_recent_turns=48, subagents=5

# Auto-detect your current machine
auto = resolve_runtime_policy("qwen3:8b")
print(auto.as_dict())
```

## Run Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT © 2027 Sanyam Asopa
