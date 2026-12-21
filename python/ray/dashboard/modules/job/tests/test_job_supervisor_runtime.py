"""Supervisor and worker interpreter isolation without starting a Ray cluster."""

import asyncio
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

from ray.dashboard.modules.job import job_supervisor
from ray.dashboard.modules.job.common import JobInfo, JobStatus
from ray.dashboard.modules.job.job_manager import JobManager
from ray.dashboard.modules.job.job_supervisor import JobSupervisor


@unittest.skipIf(sys.platform == "win32", "POSIX executable launcher")
class SupervisorRuntimeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = JobManager.__new__(JobManager)
        self.manager._log_client = Mock()
        self.manager._log_client.get_log_file_path.return_value = "/tmp/driver.log"

    def test_plain_jobs_keep_the_original_hook(self):
        env = {"worker_process_setup_hook": "setup.install"}
        actor = self.manager._get_supervisor_runtime_env(env, "test")
        self.assertNotIn("py_executable", actor)
        self.assertEqual(actor["worker_process_setup_hook"], "setup.install")
        self.assertEqual(env, {"worker_process_setup_hook": "setup.install"})

    def test_launcher_preserves_shell_setup_and_worker_arguments(self):
        with tempfile.TemporaryDirectory() as root:
            tool = Path(root) / "Bob's Python"
            tool.write_text(
                "#!/bin/sh\nexport T115_LAUNCHER=yes\nexec "
                + shlex.quote(sys.executable)
                + ' "$@"\n'
            )
            tool.chmod(0o700)
            launcher = shlex.quote(str(tool))
            actor = self.manager._get_supervisor_runtime_env(
                {"py_executable": launcher}, "test"
            )
            arg = "literal $HOME with spaces and ' quotes"
            code = (
                "import json,os,sys; "
                "print(json.dumps([sys.executable,os.environ['T115_LAUNCHER'],sys.argv[1]]))"
            )
            cmd = actor["py_executable"] + " " + shlex.join(["-c", code, arg])
            output = subprocess.check_output(
                ["/bin/bash", "-c", "exec " + cmd], text=True, timeout=15
            )
            self.assertEqual(json.loads(output), [sys.executable, "yes", arg])

    def test_legacy_unquoted_launcher_receives_a_script(self):
        with tempfile.TemporaryDirectory() as root:
            tool = Path(root) / "start.sh"
            tool.write_text(
                'case "$1" in /*.py) ;; *) exit 31 ;; esac\n'
                + shlex.quote(sys.executable)
                + " $@\n"
            )
            worker = Path(root) / "worker.py"
            worker.write_text("import sys; print(sys.executable, sys.argv[1])")
            actor = self.manager._get_supervisor_runtime_env(
                {"py_executable": shlex.join(["bash", str(tool)])}, "test"
            )
            cmd = actor["py_executable"] + " " + shlex.join([str(worker), "original"])
            output = subprocess.check_output(
                ["/bin/bash", "-c", "exec " + cmd], text=True, timeout=15
            )
            self.assertEqual(output.strip(), f"{sys.executable} original")

    async def test_driver_keeps_user_launcher_and_setup_hook(self):
        for reserved in (True, False):
            for generation in (None, "a" * 32):
                options = {
                    "py_executable": "/example/python",
                    "worker_process_setup_hook": "my_env.install",
                    "env_vars": {"KEEP": "value"},
                }
                actor_env = self.manager._get_supervisor_runtime_env(
                    options,
                    "test",
                    resources_specified=reserved,
                    execution_id=generation,
                )
                self.assertNotIn("worker_process_setup_hook", actor_env)
                self.assertNotEqual(
                    actor_env["py_executable"], options["py_executable"]
                )
                supervisor = JobSupervisor.__new__(JobSupervisor)
                supervisor._job_id = "test"
                supervisor._execution_id = generation
                supervisor._submission_start_time = 123
                supervisor._job_info_client = AsyncMock()
                supervisor._job_info_client.get_info.return_value = JobInfo(
                    status=JobStatus.PENDING,
                    entrypoint="true",
                    runtime_env=options,
                    start_time=123,
                    execution_id=generation,
                )
                signal = Mock()

                async def check_driver():
                    driver = supervisor._get_driver_runtime_env(reserved)
                    self.assertEqual(driver["py_executable"], "/example/python")
                    self.assertEqual(
                        driver["worker_process_setup_hook"], "my_env.install"
                    )
                    self.assertEqual(driver["env_vars"]["KEEP"], "value")
                    self.assertEqual(options["env_vars"], {"KEEP": "value"})
                    raise asyncio.CancelledError

                signal.wait.remote = check_driver
                with (
                    patch.object(job_supervisor.ray, "get_runtime_context") as rt,
                    patch.object(job_supervisor.ray.actor, "exit_actor") as exit_actor,
                ):
                    rt.return_value.runtime_env = actor_env
                    with self.assertRaises(asyncio.CancelledError):
                        await supervisor.run(_start_signal_actor=signal)
                    exit_actor.assert_called_once()
