"""Ray Client-specific CPU placement regressions. No running cluster needed."""

import json
import os
import unittest
from concurrent.futures import Future
from unittest.mock import Mock, patch

from ray.job_config import JobConfig
from ray.util.client.server.proxier import (
    SpecificServer,
    _match_running_client_server,
    _validate_client_placement,
)
from ray.util.client.server.server import _client_placement


class ClientPlacementTest(unittest.TestCase):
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

    def test_single_pool_retains_client_initialization(self):
        del os.environ["APODEX_MIXED_CPU_DEFAULT"]
        cfg = JobConfig(_client_job=True)
        kwargs = {"_skip_env_hook": True}
        _client_placement(cfg, kwargs)
        self.assertTrue(cfg._client_job)
        self.assertEqual(kwargs, {"_skip_env_hook": True})

    def test_mixed_uses_uploaded_uri_and_preserves_worker_setup(self):
        runtime = {
            "working_dir": "gcs://_ray_pkg_12345.zip",
            "py_executable": "/env/bin/python",
            "worker_process_setup_hook": "init.setup",
            "env_vars": {"TEST": "1"},
        }
        cfg = JobConfig(runtime_env=runtime, _client_job=True)
        kwargs = {"runtime_env": {"working_dir": "/client"}, "_skip_env_hook": True}
        _validate_client_placement(cfg, json.dumps(kwargs))
        _client_placement(cfg, kwargs)
        self.assertFalse(cfg._client_job)
        self.assertFalse(kwargs["_skip_env_hook"])
        for key, value in runtime.items():
            self.assertEqual(kwargs["runtime_env"][key], value)

    def test_legacy_kwargs_only(self):
        cfg = JobConfig(_client_job=True)
        kwargs = {"runtime_env": {"env_vars": {"OLD": "1"}}, "_skip_env_hook": True}
        _client_placement(cfg, kwargs)
        self.assertEqual(kwargs["runtime_env"]["env_vars"], {"OLD": "1"})
        self.assertFalse(kwargs["_skip_env_hook"])

    def test_local_client_path_is_not_uploaded_from_the_server(self):
        cfg = JobConfig(_client_job=True)
        with self.assertRaises(ValueError):
            _client_placement(cfg, {"runtime_env": {"working_dir": "/client-only"}})

    def test_both_sources_are_checked_before_server_start(self):
        for key in (
            "APODEX_MIXED_CPU_DEFAULT",
            "APODEX_CPU_ARCH",
            "APODEX_CPU_CAPS",
            "APODEX_CPUS_PER_WORKER",
            "APODEX_WORKER_ARCH",
            "RAY_RUNTIME_ENV_HOOK",
            "RAY_JOB_CONFIG_JSON_ENV_VAR",
            "RAY_ENABLE_UV_RUN_RUNTIME_ENV",
            "__RAY_WORKER_PROCESS_SETUP_HOOK_ENV_VAR",
        ):
            runtime = {"env_vars": {key: "arm64"}}
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    _validate_client_placement(JobConfig(runtime_env=runtime), "{}")
                with self.assertRaises(ValueError):
                    _validate_client_placement(
                        JobConfig(), json.dumps({"runtime_env": runtime})
                    )

    def test_missing_placement_hook_fails_closed(self):
        del os.environ["RAY_RUNTIME_ENV_HOOK"]
        with self.assertRaises(RuntimeError):
            _client_placement(JobConfig(), {})

    def test_failed_reservation_can_be_reclaimed(self):
        server = SpecificServer(23001, Future(), Mock())
        self.assertIsNone(server.poll())
        server.set_result(None)
        self.assertIsNotNone(server.poll())
        with self.assertRaises(RuntimeError):
            server.wait_ready()
        running = SpecificServer(23002, Future(), Mock())
        proc = Mock()
        proc.process.poll.return_value = None
        running.set_result(proc)
        running.set_result(None)
        self.assertIsNone(running.poll())

    def test_server_entrypoints(self):
        self.assertTrue(
            _match_running_client_server(["python", "-m", "ray.util.client.server"])
        )
        self.assertTrue(
            _match_running_client_server(
                ["python", "/site/ray/util/client/server/server.py"]
            )
        )
        self.assertFalse(_match_running_client_server(["python", "/other/server.py"]))
