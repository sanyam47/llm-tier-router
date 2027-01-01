import io
import json
import subprocess
import unittest
from unittest.mock import patch

from llm_tier_router import (
    HardwareProfile,
    clear_hardware_cache,
    clear_ollama_cache,
    detect_hardware,
    estimate_model_memory_gb,
    infer_model_params_b,
    infer_quantization,
    resolve_runtime_policy,
)


class TestLlmTierRouter(unittest.TestCase):
    def setUp(self) -> None:
        clear_hardware_cache()
        clear_ollama_cache()

    def test_infer_model_params_b(self) -> None:
        self.assertEqual(infer_model_params_b("llama3.2:1b"), 1.0)
        self.assertEqual(infer_model_params_b("smollm2:500m"), 0.5)
        self.assertEqual(infer_model_params_b("qwen2.5-coder:3b"), 3.0)
        self.assertEqual(infer_model_params_b("qwen3:14b"), 14.0)
        self.assertEqual(infer_model_params_b("deepseek-r1:32b"), 32.0)
        self.assertEqual(infer_model_params_b("mixtral:8x7b"), 56.0)
        self.assertIsNone(infer_model_params_b("cloud:gemini:gemini-2.5-flash"))
        self.assertIsNone(infer_model_params_b("custom-alias"))
        self.assertIsNone(infer_model_params_b("my-model-1m"))
        self.assertIsNone(infer_model_params_b("my-model-2m"))

    def test_infer_quantization(self) -> None:
        self.assertEqual(infer_quantization("llama3:8b-q4_K_M"), "q4")
        self.assertEqual(infer_quantization("qwen3:14b-q8_0"), "q8")
        self.assertEqual(infer_quantization("llama3:8b-fp16"), "fp16")
        self.assertEqual(infer_quantization("gemma:2b-bf16"), "bf16")
        self.assertEqual(infer_quantization("custom", quantization_level="Q5_K_S"), "q5")
        self.assertEqual(infer_quantization("qwen3:8b"), "unknown")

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
        self.assertFalse(pol.memory_clamped)
        self.assertFalse(pol.offload_required)

    def test_balanced_on_low_ram_cpu(self) -> None:
        pol = resolve_runtime_policy("mistral:7b", vram_gb=0.0, ram_gb=8.0, has_gpu=False)
        self.assertEqual(pol.model_tier, "balanced")
        self.assertEqual(pol.hw_tier, "cpu_low")
        self.assertEqual(pol.tool_schema_mode, "full")
        self.assertTrue(pol.can_spawn_subagents)
        self.assertEqual(pol.max_concurrent_subagents, 1)
        self.assertEqual(pol.embedding_runtime, "onnx_int8")
        # 7B on 6GB usable RAM (8 * 0.75) clamps context window safely
        self.assertLessEqual(pol.context_window, 4096)

    def test_balanced_on_pro_gpu(self) -> None:
        pol = resolve_runtime_policy("qwen3:14b", vram_gb=24.0, ram_gb=64.0)
        self.assertEqual(pol.model_tier, "balanced")
        self.assertEqual(pol.hw_tier, "pro_gpu")
        self.assertEqual(pol.context_window, 32768)
        self.assertEqual(pol.max_concurrent_subagents, 3)
        self.assertEqual(pol.subagent_max_steps, 12)
        self.assertFalse(pol.memory_clamped)
        self.assertGreater(pol.kv_cache_gb, 0.0)

    def test_quantization_and_free_vram_clamp(self) -> None:
        # Q4 3B fits easily in 6 GB free VRAM
        q4 = resolve_runtime_policy("llama3.2:3b-q4_K_M", vram_gb=6.0, vram_free_gb=5.0, ram_gb=16.0)
        # FP16 3B (~6.24 GB weights) exceeds 5 GB free VRAM -> requires offload
        fp16 = resolve_runtime_policy("llama3.2:3b-fp16", vram_gb=6.0, vram_free_gb=5.0, ram_gb=16.0)
        self.assertFalse(q4.offload_required)
        self.assertTrue(fp16.offload_required)
        self.assertTrue(fp16.memory_clamped)
        self.assertGreater(fp16.estimated_vram_gb, q4.estimated_vram_gb)

        # Low free VRAM (2.5 GB) on 6 GB card forces tight context clamping
        low_free = resolve_runtime_policy("llama3.2:3b-q4_K_M", vram_gb=6.0, vram_free_gb=2.5, ram_gb=16.0)
        self.assertTrue(low_free.memory_clamped)
        self.assertTrue(low_free.offload_required)
        self.assertLessEqual(low_free.context_window, 2048)

    def test_kv_cache_scales_with_context_window(self) -> None:
        small = estimate_model_memory_gb(8.0, "q4", 4096)
        large = estimate_model_memory_gb(8.0, "q4", 32768)
        self.assertAlmostEqual(small["weights_gb"], large["weights_gb"], places=2)
        self.assertGreater(large["kv_cache_gb"], small["kv_cache_gb"] * 5)
        self.assertGreater(large["total_gb"], small["total_gb"])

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

    def test_extensible_cloud_hints(self) -> None:
        # Built-in modern hint
        self.assertTrue(resolve_runtime_policy("mistral-large-latest").is_cloud)
        self.assertTrue(resolve_runtime_policy("grok-3-mini").is_cloud)
        # Custom caller-supplied prefix / hint
        self.assertFalse(resolve_runtime_policy("corp-router-v1").is_cloud)
        self.assertTrue(
            resolve_runtime_policy("corp-router-v1", extra_cloud_prefixes=("corp-",)).is_cloud
        )
        self.assertTrue(
            resolve_runtime_policy("my-acme-pro", extra_cloud_hints=("acme-pro",)).is_cloud
        )

    def test_explicit_hardware_profile_offload_and_json_roundtrip(self) -> None:
        hw = HardwareProfile(
            has_gpu=True,
            vram_total_gb=12.0,
            ram_total_gb=32.0,
            cpu_count=16,
            gpu_name="RTX 4070",
            gpu_vendor="nvidia",
            gpu_count=1,
        )
        pol = resolve_runtime_policy("deepseek-r1:32b", hardware=hw)
        self.assertEqual(pol.model_tier, "frontier")
        self.assertEqual(pol.hw_tier, "edge_gpu")
        # 32B Q4 (~22.4 GB) does not fit wholly in 12 GB VRAM -> honest clamp & offload flag
        self.assertTrue(pol.memory_clamped)
        self.assertTrue(pol.offload_required)
        self.assertLess(pol.context_window, 16384)
        self.assertEqual(pol.max_concurrent_subagents, 1)
        raw = json.dumps(pol.as_dict())
        self.assertIn("RTX 4070", json.dumps(hw.as_dict()))
        self.assertIn("deepseek-r1:32b", raw)

    def test_multi_gpu_nvidia_detection(self) -> None:
        fake_stdout = (
            "Tesla T4, 15360, 14800\n"
            "Tesla T4, 15360, 14900\n"
        )
        with patch(
            "llm_tier_router.router.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, stdout=fake_stdout, stderr=""),
        ):
            hw = detect_hardware(force_refresh=True)
        self.assertTrue(hw.has_gpu)
        self.assertEqual(hw.gpu_vendor, "nvidia")
        self.assertEqual(hw.gpu_count, 2)
        self.assertEqual(hw.vram_total_gb, 30.0)
        self.assertAlmostEqual(hw.vram_free_gb or 0.0, 29.0, places=1)
        self.assertEqual(len(hw.gpus), 2)
        self.assertIn("2x", hw.gpu_name or "")

    def test_amd_rocm_detection(self) -> None:
        rocm_json = json.dumps(
            {
                "card0": {
                    "Card series": "Radeon RX 7900 XTX",
                    "VRAM Total Memory (B)": str(24 * 1024 ** 3),
                    "VRAM Total Used Memory (B)": str(4 * 1024 ** 3),
                }
            }
        )

        def fake_run(cmd, **_kwargs):
            if cmd[0] == "nvidia-smi":
                raise FileNotFoundError("no nvidia-smi")
            if cmd[0] == "rocm-smi":
                return subprocess.CompletedProcess(cmd, 0, stdout=rocm_json, stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

        with patch("llm_tier_router.router.subprocess.run", side_effect=fake_run):
            hw = detect_hardware(force_refresh=True)
        self.assertTrue(hw.has_gpu)
        self.assertEqual(hw.gpu_vendor, "amd")
        self.assertEqual(hw.vram_total_gb, 24.0)
        self.assertEqual(hw.vram_free_gb, 20.0)
        self.assertEqual(hw.detection_source, "rocm-smi")

    def test_apple_silicon_detection_with_wired_limit(self) -> None:
        def fake_run(cmd, **_kwargs):
            if cmd[0] in ("nvidia-smi", "rocm-smi"):
                raise FileNotFoundError("not installed")
            if cmd == ["sysctl", "-n", "hw.memsize"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=str(32 * 1024 ** 3), stderr="")
            if cmd == ["sysctl", "-n", "machdep.cpu.brand_string"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="Apple M3 Max", stderr="")
            if cmd == ["sysctl", "-n", "iogpu.wired_limit_mb"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="24576", stderr="")
            if cmd == ["vm_stat"]:
                vm = (
                    "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                    "Pages free: 500000.\n"
                    "Pages inactive: 400000.\n"
                    "Pages speculative: 100000.\n"
                    "Pages purgeable: 50000.\n"
                )
                return subprocess.CompletedProcess(cmd, 0, stdout=vm, stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

        with (
            patch("llm_tier_router.router.platform.system", return_value="Darwin"),
            patch("llm_tier_router.router.platform.machine", return_value="arm64"),
            patch("llm_tier_router.router._detect_ram_gb", return_value=(32.0, 16.0)),
            patch("llm_tier_router.router.subprocess.run", side_effect=fake_run),
        ):
            hw = detect_hardware(force_refresh=True)
        self.assertTrue(hw.has_gpu)
        self.assertEqual(hw.gpu_vendor, "apple")
        self.assertTrue(hw.is_unified_memory)
        self.assertEqual(hw.vram_total_gb, 24.0)
        # Available RAM is 16 GB -> free budget capped at 16 * 0.85 = 13.6 GB
        self.assertEqual(hw.vram_free_gb, 13.6)
        self.assertIn("Apple M3 Max", hw.gpu_name or "")

    def test_hardware_ttl_cache(self) -> None:
        fake_stdout = "RTX 4090, 24576, 20480\n"
        with (
            patch("llm_tier_router.router._detect_ram_gb", return_value=(32.0, 24.0)),
            patch(
                "llm_tier_router.router.subprocess.run",
                return_value=subprocess.CompletedProcess([], 0, stdout=fake_stdout, stderr=""),
            ) as mock_run,
        ):
            hw1 = detect_hardware(cache_ttl_s=60.0)
            hw2 = detect_hardware(cache_ttl_s=60.0)
            self.assertEqual(hw1, hw2)
            self.assertEqual(mock_run.call_count, 1)

    def test_opt_in_ollama_metadata_probe(self) -> None:
        payload = json.dumps(
            {
                "details": {"parameter_size": "14.8B", "quantization_level": "Q4_K_M"},
                "model_info": {"qwen2.context_length": 32768},
            }
        ).encode("utf-8")

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        with patch("llm_tier_router.router.urllib.request.urlopen", return_value=_FakeResp(payload)) as mock_url:
            pol = resolve_runtime_policy(
                "my-coding-bot",
                vram_gb=24.0,
                ram_gb=32.0,
                ollama_url="http://127.0.0.1:11434",
            )
            # Second call hits cache
            resolve_runtime_policy(
                "my-coding-bot",
                vram_gb=24.0,
                ram_gb=32.0,
                ollama_url="http://127.0.0.1:11434",
            )
        self.assertEqual(mock_url.call_count, 1)
        self.assertEqual(pol.param_billions, 14.8)
        self.assertEqual(pol.quantization, "q4")
        self.assertEqual(pol.model_tier, "balanced")
        self.assertEqual(pol.context_window, 32768)

    def test_detect_hardware_smoke(self) -> None:
        hw = detect_hardware(force_refresh=True)
        self.assertGreater(hw.ram_total_gb, 0.0)
        self.assertGreaterEqual(hw.cpu_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
