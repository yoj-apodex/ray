import os
import unittest
from unittest.mock import patch

from ray.dashboard.modules.job.job_manager import _cpu_placement


class CPUPlacementTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(
            os.environ,
            {
                "APODEX_MIXED_CPU_DEFAULT": "x86_64",
                "RAY_RUNTIME_ENV_HOOK": "apodex_ray_gpu.hook.mixed_runtime_env_hook",
            },
        )
        env.start()
        self.addCleanup(env.stop)

    def test_legacy_and_explicit(self):
        for default in ("x86_64", "arm64"):
            os.environ["APODEX_MIXED_CPU_DEFAULT"] = default
            for requested in (None, "x86_64", "arm64"):
                args = {"cpu.arch": requested} if requested else {}
                old = {"env_vars": {"APODEX_TASK_NODE_GROUP": "cpu"}}
                meta, runtime, selector = _cpu_placement(args, old, None)
                arch = requested or default
                self.assertEqual(meta["cpu.arch"], arch)
                self.assertEqual(runtime["env_vars"]["APODEX_CPU_ARCH"], arch)
                group = "cpu" if arch == "x86_64" else "cpu-arm"
                self.assertEqual(runtime["env_vars"]["APODEX_TASK_NODE_GROUP"], group)
                self.assertEqual(old["env_vars"], {"APODEX_TASK_NODE_GROUP": "cpu"})
                self.assertEqual(selector, {"ray.io/node-group": "!cpu-arm"})

    def test_gpu_placement_is_independent(self):
        for env in ({}, {"APODEX_TASK_NODE_GROUP": "gpu-rtxpro4500"}):
            _, runtime, _ = _cpu_placement(None, {"env_vars": env}, None)
            self.assertEqual(runtime["env_vars"], {**env, "APODEX_CPU_ARCH": "x86_64"})

    def test_single_pool(self):
        del os.environ["APODEX_MIXED_CPU_DEFAULT"]
        original = (None, None, None)
        self.assertEqual(_cpu_placement(*original), original)
        with self.assertRaises(ValueError):
            _cpu_placement({"cpu.arch": "arm64"}, None, None)

    def test_driver_and_conflicts(self):
        self.assertEqual(
            _cpu_placement(None, None, None, cpu_driver=True)[2],
            {"ray.io/node-group": "cpu"},
        )
        key = "ray.io/node-group"
        for group in ("headgroup", "gpu-rtxpro4500", "cpu", "!cpu-arm"):
            selector = {key: group}
            self.assertEqual(_cpu_placement(None, None, selector)[2], selector)
        self.assertEqual(_cpu_placement(None, None, None)[2], {key: "!cpu-arm"})
        for meta, env, selector in [
            ({"cpu.arch": "unknown"}, {}, None),
            ({}, {"APODEX_WORKER_ARCH": "arm64"}, None),
            ({}, {"RAY_RUNTIME_ENV_HOOK": "old"}, None),
            ({}, {"APODEX_DAFT_NODE_GROUP": "cpu-arm"}, None),
            (
                {"cpu.arch": "arm64"},
                {"VIRTUAL_ENV": "/x86", "APODEX_CLUSTER": "cpu1"},
                None,
            ),
            ({}, {}, {"ray.io/node-group": "cpu-arm"}),
            ({}, {}, {"ray.io/node-group": "in(cpu,cpu-arm)"}),
        ]:
            with self.assertRaises(ValueError):
                _cpu_placement(meta, {"env_vars": env}, selector, cpu_driver=True)
        del os.environ["RAY_RUNTIME_ENV_HOOK"]
        with self.assertRaises(ValueError):
            _cpu_placement(None, None, None)
