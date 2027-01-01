import json
import unittest

from llm_tier_router import (
    HardwareProfile,
    detect_hardware,
    infer_model_params_b,
    resolve_runtime_policy,
)


class TestLlmTierRouter(unittest.TestCase):
    def test_infer_model_params_b(self) -> None:
        self.assertEqual(infer_model_params_b("llama3.2:1b"), 1.0)
        self.assertEqual(infer_model_params_b("qwen2.5-coder:3b"), 3.0)
        self.assertEqual(infer_model_params_b("qwen3:14b"), 14.0)
        self.assertEqual(infer_model_params_b("deepseek-r1:32b"), 32.0)
        self.assertEqual(infer_model_params_b("mixtral:8x7b"), 56.0)
        self.assertIsNone(infer_model_params_b("cloud:gemini:gemini-2.5-flash"))
        self.assertIsNone(infer_model_params_b("custom-alias"))

    def test_compact_on_edge_gpu(self) -> None:
        pol = resolve_runtime_policy("llama3.2:3b", vram_gb=6.0, ram_gb=16.0)
        self.assertEqual(pol.model_tier, "compact")
        self.assertEqual(pol.hw_tier, "edge_gpu")
        self.assertEqual(pol.context_window, 4096)
        self.assertEqual(pol.tool_schema_mode, "compact")
        self.assertEqual(pol.tool_validation_retries, 0)
        self.assertFalse(pol.can_spawn_subagents)
        self.assertEqual(pol.max_concurrent_subagents, 0)
        self.assertEqual(pol.embedding_runtime, "pytorch")

    def test_balanced_on_low_ram_cpu(self) -> None:
        pol = resolve_runtime_policy("mistral:7b", vram_gb=0.0, ram_gb=8.0, has_gpu=False)
        self.assertEqual(pol.model_tier, "balanced")
        self.assertEqual(pol.hw_tier, "cpu_low")
        self.assertEqual(pol.context_window, 4096)
        self.assertEqual(pol.tool_schema_mode, "full")
        self.assertTrue(pol.can_spawn_subagents)
        self.assertEqual(pol.max_concurrent_subagents, 1)
        self.assertEqual(pol.embedding_runtime, "onnx_int8")

    def test_balanced_on_pro_gpu(self) -> None:
        pol = resolve_runtime_policy("qwen3:14b", vram_gb=24.0, ram_gb=64.0)
        self.assertEqual(pol.model_tier, "balanced")
        self.assertEqual(pol.hw_tier, "pro_gpu")
        self.assertEqual(pol.context_window, 32768)
        self.assertEqual(pol.max_concurrent_subagents, 3)
        self.assertEqual(pol.subagent_max_steps, 12)

    def test_frontier_on_cloud_and_provider_cap(self) -> None:
        pol = resolve_runtime_policy("cloud:gemini:gemini-2.5-flash", provider_max_ctx=1_000_000)
        self.assertTrue(pol.is_cloud)
        self.assertEqual(pol.model_tier, "frontier")
        self.assertEqual(pol.hw_tier, "cloud")
        self.assertEqual(pol.context_window, 1_000_000)
        self.assertEqual(pol.tool_validation_retries, 2)
        self.assertEqual(pol.max_concurrent_subagents, 5)
        self.assertEqual(pol.subagent_max_steps, 20)
        self.assertEqual(pol.keep_recent_turns, 48)
        self.assertEqual(pol.obs_char_cap, 60_000)

    def test_explicit_hardware_profile_and_json_roundtrip(self) -> None:
        hw = HardwareProfile(has_gpu=True, vram_total_gb=12.0, ram_total_gb=32.0, cpu_count=16, gpu_name="RTX 4070")
        pol = resolve_runtime_policy("deepseek-r1:32b", hardware=hw)
        self.assertEqual(pol.model_tier, "frontier")
        self.assertEqual(pol.hw_tier, "edge_gpu")
        self.assertEqual(pol.context_window, 16384)
        self.assertEqual(pol.max_concurrent_subagents, 1)
        raw = json.dumps(pol.as_dict())
        self.assertIn("RTX 4070", json.dumps(hw.as_dict()))
        self.assertIn("deepseek-r1:32b", raw)

    def test_detect_hardware_smoke(self) -> None:
        hw = detect_hardware()
        self.assertGreater(hw.ram_total_gb, 0.0)
        self.assertGreaterEqual(hw.cpu_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
