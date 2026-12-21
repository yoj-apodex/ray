"""Execution fencing regressions. Requires neither a running cluster nor credentials."""

import asyncio
import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from ray.core.generated import gcs_service_pb2
from ray.dashboard.modules.job import job_agent, job_head, job_manager, job_supervisor
from ray.dashboard.modules.job.common import (
    JOB_EXECUTION_METADATA_KEY,
    JOB_ID_METADATA_KEY,
    JobInfo,
    JobInfoStorageClient,
    JobStatus,
    job_log_filename,
    supervisor_name,
    validate_log_id,
    write_execution_ids,
)
from ray.dashboard.modules.job.job_manager import JobManager
from ray.dashboard.modules.job.utils import (
    find_job_by_ids,
    find_jobs_by_job_ids,
    get_driver_jobs,
    submission_details,
)

A, B = "a" * 32, "b" * 32


def record(execution_id, status=JobStatus.PENDING):
    return JobInfo(
        entrypoint="echo hello",
        status=status,
        execution_id=execution_id,
        start_time=100,
    )


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.raw = json.dumps(record(A).to_json(), indent=2).encode()
        self.gcs = Mock()
        self.gcs.async_internal_kv_get = AsyncMock(return_value=self.raw)
        self.client = JobInfoStorageClient(self.gcs)
        self.put = AsyncMock(
            return_value=SimpleNamespace(status=SimpleNamespace(code=0), updated=True)
        )
        self.delete = AsyncMock(
            return_value=SimpleNamespace(status=SimpleNamespace(code=0), deleted_num=1)
        )
        self.client._kv_stub = SimpleNamespace(
            InternalKVComparePut=self.put, InternalKVCompareDelete=self.delete
        )
        for name in ("InternalKVComparePutRequest", "InternalKVCompareDeleteRequest"):
            request = patch.object(gcs_service_pb2, name, SimpleNamespace, create=True)
            request.start()
            self.addCleanup(request.stop)

    def pending_manager(self):
        manager = JobManager.__new__(JobManager)
        manager._job_info_client = self.client
        manager._recover_running_jobs_event = asyncio.Event()
        manager._recover_running_jobs_event.set()
        manager._get_job_driver_logger = Mock()
        manager._supervisor_actor_cls = Mock()
        manager._timeout_check_timer = Mock()
        manager._timeout_check_timer.time.return_value = 1e12
        manager._get_actor_for_job = Mock(return_value=None)
        manager.JOB_MONITOR_LOOP_PERIOD_S = 0
        manager.monitored_jobs = set()
        manager._gcs_client = self.gcs
        return manager

    async def test_create_reply_lost_reconciles_only_original_pending(self):
        manager = self.pending_manager()
        stored = None
        work = []

        async def create(key, value, *args, **kwargs):
            nonlocal stored
            stored = value
            raise TimeoutError("committed, response lost")

        async def transition(req, timeout):
            nonlocal stored
            self.assertEqual(req.expected, stored)
            stored = req.value
            raise TimeoutError("terminal response lost")

        self.gcs.async_internal_kv_put = AsyncMock(side_effect=create)
        self.gcs.async_internal_kv_get.side_effect = lambda *a, **k: stored
        self.put.side_effect = transition
        with (
            patch.object(job_manager, "write_execution_ids", return_value=True),
            patch.object(job_manager, "run_background_task", work.append),
            self.assertRaises(TimeoutError),
        ):
            await manager.submit_job(submission_id="id", entrypoint="true")
        self.assertEqual(len(work), 1)
        with self.assertLogs(job_manager.logger, level="ERROR"):
            await work[0]
        self.assertEqual(json.loads(stored)["status"], "FAILED")
        self.put.assert_awaited_once()
        manager._supervisor_actor_cls.options.assert_not_called()
        manager._get_job_driver_logger.assert_not_called()

    async def test_create_unknown_or_changed_record_is_not_claimed(self):
        manager = self.pending_manager()
        for current in (None, record(B), record(A, JobStatus.RUNNING)):
            self.gcs.async_internal_kv_get.return_value = (
                json.dumps(current.to_json()).encode() if current else None
            )
            await manager._reconcile_unconfirmed_create("id", record(A))
        self.gcs.async_internal_kv_get.side_effect = [
            self.raw,
            json.dumps(record(B).to_json()).encode(),
        ]
        await manager._reconcile_unconfirmed_create("id", record(A))
        self.put.assert_not_called()
        self.gcs.async_internal_kv_get.side_effect = [
            TimeoutError(),
            self.raw,
            self.raw,
        ]
        with self.assertLogs(job_manager.logger, level="ERROR"):
            await manager._reconcile_unconfirmed_create("id", record(A))
        self.put.assert_awaited_once()

    async def test_legacy_create_only_expires_an_orphan_after_timeout(self):
        manager = self.pending_manager()
        self.gcs.async_internal_kv_get.return_value = json.dumps(
            record(None).to_json()
        ).encode()
        with patch.object(job_manager.asyncio, "sleep", AsyncMock()) as wait:
            manager._get_actor_for_job.return_value = Mock()
            await manager._reconcile_unconfirmed_create("id", record(None))
            wait.assert_awaited_once()
            self.put.assert_not_called()
            manager._get_actor_for_job.return_value = None
            await manager._reconcile_unconfirmed_create("id", record(None))
        self.put.assert_awaited_once()

    async def test_replayed_create_acknowledges_only_our_execution(self):
        manager = self.pending_manager()
        manager._get_job_driver_logger.side_effect = OSError("test startup failure")
        self.gcs.async_internal_kv_put = AsyncMock(return_value=0)
        self.gcs.async_internal_kv_get.side_effect = (
            lambda *a, **k: self.gcs.async_internal_kv_put.await_args.args[1]
        )
        with (
            patch.object(job_manager, "write_execution_ids", return_value=True),
            self.assertLogs(job_manager.logger, level="WARNING"),
        ):
            await manager.submit_job(submission_id="id", entrypoint="true")
        manager._get_job_driver_logger.assert_called_once()
        self.put.assert_awaited_once()

    async def test_legacy_unavailable_store_is_not_three_missing_records(self):
        manager = self.pending_manager()
        current = json.dumps(record(None).to_json()).encode()
        self.gcs.async_internal_kv_get.side_effect = [TimeoutError()] * 4 + [
            current,
            current,
        ]
        with (
            patch.object(job_manager.asyncio, "sleep", AsyncMock()) as wait,
            self.assertLogs(job_manager.logger, level="ERROR"),
        ):
            await manager._reconcile_unconfirmed_create("id", record(None))
        self.put.assert_awaited_once()
        self.assertGreaterEqual(wait.await_count, 5)

    async def test_recovered_execution_pins_supervisor_before_unknown_timeout(self):
        manager = self.pending_manager()
        actor = Mock()
        manager._get_actor_for_job.return_value = actor
        manager._retire_unstarted_actor = AsyncMock()
        self.gcs.async_internal_kv_get.side_effect = [
            self.raw,
            self.raw,
            json.dumps(record(B).to_json()).encode(),
        ]
        self.put.side_effect = TimeoutError()
        with self.assertLogs(job_manager.logger, level="ERROR"):
            await manager._monitor_job("id", execution_id=A)
        manager._get_actor_for_job.assert_called_once_with("id", A)
        manager._retire_unstarted_actor.assert_awaited_once_with(actor, "id", A)

    async def test_duplicate_create_does_not_start_recovery(self):
        manager = self.pending_manager()
        self.gcs.async_internal_kv_put = AsyncMock(return_value=0)
        with (
            patch.object(job_manager, "run_background_task") as background,
            self.assertRaisesRegex(ValueError, "already exists"),
        ):
            await manager.submit_job(submission_id="id", entrypoint="true")
        background.assert_not_called()
        manager._get_job_driver_logger.assert_not_called()
        self.put.assert_not_called()

    async def test_logger_failure_cannot_leave_created_job_pending(self):
        manager = self.pending_manager()
        manager._get_job_driver_logger.side_effect = OSError("log unavailable")
        self.gcs.async_internal_kv_put = AsyncMock(return_value=1)
        self.gcs.async_internal_kv_get.side_effect = (
            lambda *a, **k: self.gcs.async_internal_kv_put.await_args.args[1]
        )
        with self.assertLogs(job_manager.logger, level="WARNING"):
            await manager.submit_job(submission_id="id", entrypoint="true")
        self.assertEqual(
            json.loads(self.put.await_args.args[0].value)["status"], "FAILED"
        )
        manager._supervisor_actor_cls.options.assert_not_called()

    async def test_rejected_run_keeps_original_handle_across_lost_failure_reply(self):
        for versioned in (False, True):
            manager = self.pending_manager()
            manager._gcs_address = "gcs"
            manager._cluster_id_hex = "cluster"
            manager._logs_dir = "/tmp"
            manager._get_scheduling_strategy = AsyncMock(return_value="DEFAULT")
            manager._get_supervisor_runtime_env = Mock(return_value={})
            manager.event_logger = None
            actor = (
                manager._supervisor_actor_cls.options.return_value.remote.return_value
            )
            actor.run.remote.side_effect = RuntimeError("run not delivered")
            work = []
            stored = None

            async def create(key, value, *args, **kwargs):
                nonlocal stored
                stored = value
                return 1

            async def fail(req, timeout):
                nonlocal stored
                self.assertEqual(req.expected, stored)
                stored = req.value
                raise TimeoutError("lost FAILED reply")

            self.gcs.async_internal_kv_put = AsyncMock(side_effect=create)
            self.gcs.async_internal_kv_get.side_effect = lambda *a, **k: stored
            self.put.side_effect = fail
            with (
                patch.object(
                    job_manager, "write_execution_ids", return_value=versioned
                ),
                patch.object(job_manager, "run_background_task", work.append),
                patch.object(job_manager, "close_logger_file_descriptor"),
                self.assertRaises(TimeoutError),
            ):
                await manager.submit_job(submission_id="id", entrypoint="true")
            self.assertEqual(len(work), 1)
            with patch.object(job_manager.ray, "kill") as kill:
                await asyncio.wait_for(work[0], 2)
                kill.assert_called_once_with(actor, no_restart=True)
            manager._get_actor_for_job.assert_not_called()
            actor.ping.options.assert_not_called()

    async def test_only_unstarted_pinned_actor_retired_after_lost_timeout_and_reuse(
        self,
    ):
        from ray.core.generated.gcs_pb2 import ActorTableData

        manager = self.pending_manager()
        actor = Mock()
        actor_id = actor._actor_id
        actor_id.binary.return_value = b"pinned"
        replacement = json.dumps(record(B, JobStatus.RUNNING).to_json()).encode()
        for state, restarted, expected in [
            (ActorTableData.ALIVE, 0, False),
            (ActorTableData.PENDING_CREATION, 1, False),
            (ActorTableData.PENDING_CREATION, 0, True),
        ]:
            self.gcs.async_internal_kv_get.side_effect = [
                self.raw,
                self.raw,
                replacement,
            ]
            self.put.side_effect = TimeoutError()
            data = ActorTableData(
                actor_id=b"pinned",
                state=state,
                num_restarts=restarted,
                name=supervisor_name("id", A),
                ray_namespace=job_manager.SUPERVISOR_ACTOR_RAY_NAMESPACE,
            )
            self.gcs.async_get_all_actor_info = AsyncMock(return_value={actor_id: data})
            with (
                self.assertLogs(job_manager.logger, level="ERROR"),
                patch.object(job_manager.ray, "kill") as kill,
            ):
                await manager._monitor_job("id", actor, execution_id=A)
            if expected:
                kill.assert_called_once_with(actor, no_restart=True)
            else:
                kill.assert_not_called()
            manager._get_actor_for_job.assert_not_called()
        self.gcs.async_internal_kv_get.side_effect = [self.raw, self.raw, replacement]
        self.put.side_effect = None
        self.put.return_value.updated = False
        with patch.object(job_manager.ray, "kill") as kill:
            await manager._monitor_job("id", actor, execution_id=A)
            kill.assert_not_called()

    def test_reader_first_rollout(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(write_execution_ids())
            os.environ["RAY_HISTORY_WRITE_EXECUTION_ID"] = "1"
            self.assertTrue(write_execution_ids())
        legacy = record(None).to_json()
        self.assertNotIn("execution_id", legacy)
        self.assertEqual(JobInfo.from_json(legacy), record(None))
        self.assertEqual(JobInfo.from_json(record(A).to_json()), record(A))

    async def test_status_cas_uses_raw_record_and_never_recreates(self):
        self.assertTrue(
            await self.client.put_status("id", JobStatus.RUNNING, execution_id=A)
        )
        request = self.put.await_args.args[0]
        self.assertEqual(request.expected, self.raw)
        self.assertEqual(request.key, self.gcs.async_internal_kv_get.await_args.args[0])
        self.assertEqual(request.namespace, b"job")
        updated = JobInfo.from_json(json.loads(request.value))
        self.assertEqual(updated.execution_id, A)
        self.assertEqual(updated.status, JobStatus.RUNNING)
        # GCS rejects a write that read A before deletion and races B's insertion.
        self.put.return_value.updated = False
        self.assertFalse(
            await self.client.put_status("id", JobStatus.FAILED, execution_id=A)
        )
        self.put.reset_mock()
        for stale in (None, B):
            self.assertFalse(
                await self.client.put_status("id", JobStatus.FAILED, execution_id=stale)
            )
        for current in (
            None,
            record(A, JobStatus.RUNNING),
            record(A, JobStatus.SUCCEEDED),
        ):
            self.gcs.async_internal_kv_get.return_value = (
                json.dumps(current.to_json()).encode() if current else None
            )
            self.assertFalse(
                await self.client.put_status(
                    "id",
                    JobStatus.FAILED,
                    execution_id=A,
                    expected_status=JobStatus.PENDING,
                )
            )
        self.put.assert_not_called()
        with self.assertRaises(ValueError):
            await self.client.put_info("id", record(B), overwrite=True)
        self.gcs.async_internal_kv_put.assert_not_called()

    async def test_legacy_delete_cannot_bypass_comparison(self):
        self.gcs.async_internal_kv_get.return_value = json.dumps(
            record(A, JobStatus.SUCCEEDED).to_json()
        ).encode()
        with self.assertRaisesRegex(RuntimeError, "conditional"):
            await self.client.delete_info("id")
        self.delete.assert_not_called()
        raw = json.dumps(record(None, JobStatus.SUCCEEDED).to_json(), indent=1).encode()
        self.gcs.async_internal_kv_get.return_value = raw
        self.delete.return_value.deleted_num = 0
        self.assertFalse(await self.client.delete_info("id"))
        self.assertEqual(self.delete.await_args.args[0].expected, raw)
        self.gcs.async_internal_kv_del.assert_not_called()

    async def test_legacy_monitor_and_cas_guard_timestamp(self):
        current = record(None, JobStatus.RUNNING)
        self.gcs.async_internal_kv_get.return_value = json.dumps(
            current.to_json()
        ).encode()
        manager = JobManager.__new__(JobManager)
        manager.JOB_MONITOR_LOOP_PERIOD_S = 0
        manager._job_info_client = self.client
        manager.monitored_jobs = {("id", 100)}
        manager._get_actor_for_job = Mock()
        with patch.object(job_manager.ray, "kill") as kill:
            await manager._monitor_job("id", start_time=99)
            kill.assert_not_called()
        manager._get_actor_for_job.assert_not_called()
        self.assertEqual(manager.monitored_jobs, {("id", 100)})
        for timestamp in (None, 99):
            self.assertFalse(
                await self.client.put_status(
                    "id", JobStatus.FAILED, expected_start_time=timestamp
                )
            )
        self.put.assert_not_called()
        self.assertTrue(
            await self.client.put_status(
                "id", JobStatus.SUCCEEDED, expected_start_time=100
            )
        )

    async def test_monitor_loses_ownership_while_ping_is_in_flight(self):
        manager = JobManager.__new__(JobManager)
        manager.JOB_MONITOR_LOOP_PERIOD_S = 0
        manager._job_info_client = self.client
        manager.monitored_jobs = {("id", B)}
        self.gcs.async_internal_kv_get.side_effect = [
            json.dumps(record(A, JobStatus.RUNNING).to_json()).encode(),
            json.dumps(record(B).to_json()).encode(),
        ]
        actor = Mock()
        actor.ping.options.return_value.remote.side_effect = RuntimeError("A died")
        with patch.object(job_manager.ray, "kill") as kill:
            await manager._monitor_job("id", actor, execution_id=A)
            kill.assert_not_called()
        self.assertEqual(manager.monitored_jobs, {("id", B)})
        actor.ping.options.return_value.remote.assert_called_once()
        self.put.assert_not_called()
        self.assertNotEqual(supervisor_name("id", A), supervisor_name("id", B))

    async def test_replaced_supervisor_does_not_start_driver(self):
        supervisor = job_supervisor.JobSupervisor.__new__(job_supervisor.JobSupervisor)
        supervisor._execution_id = A
        supervisor._job_id = "id"
        supervisor._job_info_client = self.client
        supervisor._exec_entrypoint = Mock()
        self.gcs.async_internal_kv_get.return_value = json.dumps(
            record(B).to_json()
        ).encode()
        supervisor._submission_start_time = 99
        with patch.object(job_supervisor.ray.actor, "exit_actor") as exit_actor:
            await supervisor.run()
            exit_actor.assert_called_once()
            supervisor._execution_id = None
            self.gcs.async_internal_kv_get.return_value = json.dumps(
                record(None).to_json()
            ).encode()
            await supervisor.run()
            self.assertEqual(exit_actor.call_count, 2)
        supervisor._exec_entrypoint.assert_not_called()
        self.put.assert_not_called()

    async def test_start_reply_lost_retires_actor_without_launching_driver(self):
        supervisor = job_supervisor.JobSupervisor.__new__(job_supervisor.JobSupervisor)
        supervisor._execution_id = A
        supervisor._submission_start_time = 100
        supervisor._job_id = "id"
        supervisor._job_info_client = self.client
        supervisor._logger = Mock()
        supervisor._exec_entrypoint = Mock()
        stored = self.raw

        async def apply(req, timeout):
            nonlocal stored
            self.assertEqual(req.expected, stored)
            stored = req.value
            if json.loads(stored)["status"] == "RUNNING":
                raise TimeoutError("response lost")
            return self.put.return_value

        self.put.side_effect = apply
        self.gcs.async_internal_kv_get.side_effect = lambda *a, **k: stored
        node = SimpleNamespace(
            node_ip_address="127.0.0.1", dashboard_agent_listen_port=8080
        )
        with (
            patch.object(
                job_supervisor.ray._private.worker,
                "global_worker",
                SimpleNamespace(node=node),
            ),
            patch.object(job_supervisor.ray, "get_runtime_context") as runtime,
            patch.object(job_supervisor.ray.actor, "exit_actor") as exit_actor,
        ):
            runtime.return_value.get_node_id.return_value = "node"
            await supervisor.run()
            exit_actor.assert_called_once()
        self.assertEqual(json.loads(stored)["status"], "FAILED")
        supervisor._exec_entrypoint.assert_not_called()

    async def test_recovery_pins_legacy_actor_before_timeout(self):
        for lost_ack in (False, True):
            with self.subTest(lost_ack=lost_ack):
                manager = JobManager.__new__(JobManager)
                manager.JOB_MONITOR_LOOP_PERIOD_S = 0
                manager._job_info_client = self.client
                manager._timeout_check_timer = Mock()
                manager._timeout_check_timer.time.return_value = 1e12
                manager.monitored_jobs = set()
                actor = Mock()
                manager._get_actor_for_job = Mock(return_value=actor)
                self.gcs.async_internal_kv_get.return_value = json.dumps(
                    record(None).to_json()
                ).encode()

                async def apply(req, timeout):
                    manager._get_actor_for_job.assert_called_once_with("id")
                    self.gcs.async_internal_kv_get.return_value = req.value
                    if lost_ack:
                        raise TimeoutError("ack lost")
                    return self.put.return_value

                self.put.side_effect = apply
                with (
                    self.assertLogs(job_manager.logger, level="ERROR"),
                    patch.object(job_manager.ray, "kill") as kill,
                ):
                    await asyncio.wait_for(
                        manager._monitor_job("id", start_time=100), 2
                    )
                    kill.assert_called_once_with(actor, no_restart=True)
                manager._get_actor_for_job.assert_called_once_with("id")
                actor.ping.options.assert_not_called()

    async def test_recovery_rechecks_legacy_record_after_actor_lookup(self):
        manager = JobManager.__new__(JobManager)
        manager.JOB_MONITOR_LOOP_PERIOD_S = 0
        manager._job_info_client = self.client
        manager._timeout_check_timer = Mock()
        manager._timeout_check_timer.time.return_value = 1e12
        manager._get_actor_for_job = Mock()
        replacement = record(None)
        replacement.start_time += 1
        self.gcs.async_internal_kv_get.side_effect = [
            json.dumps(r.to_json()).encode() for r in (record(None), replacement)
        ]
        with patch.object(job_manager.ray, "kill") as kill:
            await manager._monitor_job_internal("id", start_time=100)
            kill.assert_not_called()
        manager._get_actor_for_job.assert_called_once_with("id")
        self.put.assert_not_called()

    async def test_pending_timeout_reply_lost_retires_queued_actor(self):
        manager = JobManager.__new__(JobManager)
        manager.JOB_MONITOR_LOOP_PERIOD_S = 0
        manager._job_info_client = self.client
        manager._timeout_check_timer = Mock()
        manager._timeout_check_timer.time.return_value = 1e12
        manager.monitored_jobs = set()
        actor = Mock()

        async def apply(req, timeout):
            self.gcs.async_internal_kv_get.return_value = req.value
            raise TimeoutError("ack lost")

        self.put.side_effect = apply
        with (
            self.assertLogs(job_manager.logger, level="ERROR"),
            patch.object(job_manager.ray, "kill") as kill,
            patch.object(job_manager.ray, "wait", return_value=([], [])),
        ):
            await asyncio.wait_for(manager._monitor_job("id", actor, execution_id=A), 2)
            kill.assert_called_once_with(actor, no_restart=True)
        self.put.assert_awaited_once()
        actor.ping.options.assert_not_called()

    async def test_monitor_rechecks_ownership_on_storage_error(self):
        manager = JobManager.__new__(JobManager)
        manager.JOB_MONITOR_LOOP_PERIOD_S = 0
        manager._job_info_client = self.client
        manager.monitored_jobs = set()
        manager._get_actor_for_job = Mock(return_value=None)
        running = json.dumps(record(A, JobStatus.RUNNING).to_json()).encode()
        self.gcs.async_internal_kv_get.side_effect = [
            TimeoutError(),
            running,
            running,
            json.dumps(record(B).to_json()).encode(),
        ]
        self.put.side_effect = TimeoutError()
        with self.assertLogs(job_manager.logger, level="ERROR"):
            await manager._monitor_job("id", execution_id=A)
        self.put.assert_awaited_once()
        self.assertEqual(self.put.await_args.args[0].expected, running)
        self.assertEqual(self.gcs.async_internal_kv_get.await_count, 4)

    async def test_driver_evidence_and_queries(self):
        with (
            patch.object(job_supervisor, "GcsClient"),
            patch.object(job_supervisor.JobSupervisor, "_configure_logger"),
        ):
            supervisor = job_supervisor.JobSupervisor(
                "id",
                "cmd",
                {JOB_ID_METADATA_KEY: "different", JOB_EXECUTION_METADATA_KEY: B},
                "gcs",
                "cluster",
                execution_id=A,
            )
        self.assertEqual(supervisor._metadata[JOB_ID_METADATA_KEY], "id")
        self.assertEqual(supervisor._metadata[JOB_EXECUTION_METADATA_KEY], A)
        entry = SimpleNamespace(
            config=SimpleNamespace(ray_namespace="user", metadata=supervisor._metadata),
            job_id=b"\x02",
            driver_address=SimpleNamespace(ip_address="127.0.0.1"),
            driver_pid=3,
        )
        self.gcs.async_get_all_job_info = AsyncMock(return_value={1: entry})
        _, drivers = await get_driver_jobs(self.gcs)
        for info in (record(A), record(B), record(B, JobStatus.RUNNING)):
            self.gcs.async_internal_kv_get.return_value = json.dumps(
                info.to_json()
            ).encode()
            details = submission_details("id", info, drivers)
            self.assertIsNone(details.driver_execution_id)
            self.assertIsNone(details.job_id)
            self.assertIsNone(await find_job_by_ids(self.gcs, self.client, "02"))
            self.assertEqual(
                await find_jobs_by_job_ids(self.gcs, self.client, ["02"]), {}
            )
        self.gcs.async_internal_kv_get.return_value = json.dumps(
            record(A, JobStatus.RUNNING).to_json()
        ).encode()
        self.assertEqual(
            (await find_job_by_ids(self.gcs, self.client, "02")).driver_execution_id, A
        )
        self.assertEqual(
            (await find_jobs_by_job_ids(self.gcs, self.client, ["02"]))["02"].job_id,
            "02",
        )

    def test_setup_logs_are_isolated(self):
        manager = JobManager.__new__(JobManager)
        manager._log_client = Mock()
        with tempfile.TemporaryDirectory() as tmp:

            def path(job_id, execution):
                return Path(tmp, job_log_filename(job_id, execution))

            manager._log_client.get_log_file_path.side_effect = path
            for execution in (A, B):
                logger = manager._get_job_driver_logger("id", execution)
                logger.info(execution)
                job_manager.close_logger_file_descriptor(logger)
            self.assertIn(A, path("id", A).read_text())
            self.assertNotIn(B, path("id", A).read_text())
            self.assertIn(B, path("id", B).read_text())
            self.assertNotIn(A, path("id", B).read_text())
            reserved = path("id", B).name[len("job-driver-") : -4]
            with self.assertRaises(ValueError):
                validate_log_id(reserved)
            self.assertEqual(job_log_filename("id", None), "job-driver-id.log")


class ConditionalStopTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"RAY_HISTORY_CLUSTER_UID": "cluster"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.body = {"cluster_uid": "cluster", "submission_id": "id", "execution_id": A}
        self.head = job_head.JobHead.__new__(job_head.JobHead)
        self.head._job_info_client = Mock()
        self.head._job_info_client.get_info = AsyncMock(return_value=record(A))
        self.client = job_head.JobAgentSubmissionClient.__new__(
            job_head.JobAgentSubmissionClient
        )
        self.client._session = Mock()
        self.client._get_headers = Mock(return_value={})
        self.head.get_target_agent = AsyncMock(return_value=self.client)

    async def stop(self, **changes):
        req = SimpleNamespace(json=AsyncMock(return_value=dict(self.body, **changes)))
        return await self.head.conditional_stop(req)

    async def test_driver_alias_collision_never_dispatches(self):
        key = "01000000"
        req = SimpleNamespace(match_info={"job_or_submission_id": key}, headers={})
        head = SimpleNamespace(
            gcs_client=Mock(),
            _job_info_client=self.head._job_info_client,
            _stop_submission=AsyncMock(),
            get_target_agent=AsyncMock(),
        )
        other = submission_details("other", record(B, JobStatus.RUNNING), {})
        with patch.object(job_head, "find_job_by_ids", AsyncMock(return_value=other)):
            for method in (
                "stop_job",
                "delete_job",
                "get_job_logs",
                "tail_job_logs",
                "get_job_info",
            ):
                response = await getattr(job_head.JobHead, method)(head, req)
                self.assertEqual(response.status, 409)
            head._stop_submission.assert_not_called()
            head.get_target_agent.assert_not_called()
            head._job_info_client.get_info.return_value = None
            await job_head.JobHead.stop_job(head, req)
            head._stop_submission.assert_awaited_once_with("other", B)
            req.headers = {"X-Ray-Require-Legacy": "1"}
            self.assertEqual((await job_head.JobHead.stop_job(head, req)).status, 409)
        same = submission_details(key, record(A, JobStatus.RUNNING), {})
        req.headers = {}
        with patch.object(job_head, "find_job_by_ids", AsyncMock(return_value=same)):
            await job_head.JobHead.stop_job(head, req)
        head._stop_submission.assert_awaited_with(key, A)

    async def test_agent_does_not_resolve_forwarded_submission_as_driver(self):
        manager = Mock()
        manager.get_job_info = AsyncMock(return_value=record(None, JobStatus.RUNNING))
        manager.stop_job.return_value = True
        agent = SimpleNamespace(get_job_manager=lambda: manager)
        key = "01000000"
        req = SimpleNamespace(match_info={"job_or_submission_id": key}, query={})
        response = await inspect.unwrap(job_agent.JobAgent.stop_job)(agent, req)
        self.assertEqual(response.status, 200)
        manager.get_job_info.assert_awaited_once_with(key)
        manager.stop_job.assert_called_once_with(key, None)
        manager.get_job_info.return_value = None
        for route in (job_agent.JobAgent.delete_job, job_agent.JobAgent.get_job_logs):
            self.assertEqual((await inspect.unwrap(route)(agent, req)).status, 404)
        manager.delete_job.assert_not_called()
        manager.get_job_logs.assert_not_called()

    async def test_mismatch_or_missing_identity_never_dispatches(self):
        for changes, status in [
            (dict(cluster_uid="other"), 409),
            (dict(execution_id=B), 409),
            (dict(execution_id=None), 400),
            (dict(submission_id=""), 400),
            (dict(extra="field"), 400),
        ]:
            self.assertEqual((await self.stop(**changes)).status, status)
        self.head._job_info_client.get_info.return_value = record(
            A, JobStatus.SUCCEEDED
        )
        self.assertEqual(json.loads((await self.stop()).text), {"stopped": False})
        os.environ.pop("RAY_HISTORY_CLUSTER_UID")
        self.assertEqual((await self.stop()).status, 503)
        self.head.get_target_agent.assert_not_called()

    async def test_old_agent_or_replaced_job_never_falls_back(self):
        os.environ.pop("RAY_HISTORY_WRITE_EXECUTION_ID", None)
        for status in (404, 409, 200):
            response = SimpleNamespace(
                status=status, json=AsyncMock(return_value={"stopped": True})
            )
            post = self.client._session.post
            post.reset_mock()
            post.return_value = AsyncMock()
            post.return_value.__aenter__.return_value = response
            self.client._agent_address = "http://agent"
            result = await self.stop()
            self.assertEqual(result.status, 200 if status == 200 else 409)
            if status == 200:
                self.assertEqual(json.loads(result.text), {"stopped": True})
            post.assert_called_once_with(
                "http://agent/api/job_agent/submissions/conditional-stop",
                json={"submission_id": "id", "execution_id": A},
                headers={},
                allow_redirects=False,
            )

    async def test_legacy_history_stop_refuses_versioned_job(self):
        req = SimpleNamespace(
            match_info={"job_or_submission_id": "id"},
            headers={"X-Ray-Require-Legacy": "1"},
        )
        job = submission_details("id", record(A), {})
        head = SimpleNamespace(gcs_client=Mock(), _job_info_client=Mock())
        with patch.object(job_head, "find_job_by_ids", AsyncMock(return_value=job)):
            self.assertEqual((await job_head.JobHead.stop_job(head, req)).status, 409)

    async def test_agent_rechecks_exact_submission_and_signals_only_matching_actor(
        self,
    ):
        manager = Mock()
        manager.get_job_info = AsyncMock()
        manager.stop_job.return_value = True
        agent = SimpleNamespace(get_job_manager=lambda: manager)
        route = job_agent.JobAgent.conditional_stop
        self.assertEqual(
            route.__route_path__, "/api/job_agent/submissions/conditional-stop"
        )
        stop = inspect.unwrap(route)
        req = SimpleNamespace(json=AsyncMock())
        req.json.return_value = {"submission_id": "id"}
        self.assertEqual((await stop(agent, req)).status, 400)
        req.json.return_value = {"submission_id": "id", "execution_id": A}
        for info in (None, record(None), record(B)):
            manager.get_job_info.return_value = info
            self.assertEqual((await stop(agent, req)).status, 409)
        manager.get_job_info.return_value = record(A, JobStatus.STOPPED)
        self.assertEqual(json.loads((await stop(agent, req)).text), {"stopped": False})
        manager.stop_job.assert_not_called()
        manager.get_job_info.return_value = record(A, JobStatus.RUNNING)
        self.assertEqual(json.loads((await stop(agent, req)).text), {"stopped": True})
        manager.get_job_info.assert_awaited_with("id")
        manager.stop_job.assert_called_once_with("id", A)


if __name__ == "__main__":
    unittest.main()
