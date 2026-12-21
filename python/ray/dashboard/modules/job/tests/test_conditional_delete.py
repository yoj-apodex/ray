import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from ray.dashboard.modules.job import conditional_delete as api
from ray.dashboard.modules.job.common import JobInfo, JobStatus


class ConditionalDeleteTest(unittest.TestCase):
    def setUp(self):
        self.body = dict(
            cluster_uid="cluster",
            submission_id="id",
            execution_id="a" * 32,
            status="SUCCEEDED",
            start_time=10,
            end_time=20,
        )
        self.raw = json.dumps(
            JobInfo(
                entrypoint="cmd",
                status=JobStatus.SUCCEEDED,
                execution_id="a" * 32,
                start_time=10,
                end_time=20,
            ).to_json(),
            indent=2,
        ).encode()
        self.get = AsyncMock(return_value=self.raw)
        self.head = SimpleNamespace(
            gcs_client=SimpleNamespace(async_internal_kv_get=self.get),
            aiogrpc_gcs_channel=object(),
        )
        self.rpc = AsyncMock(
            return_value=SimpleNamespace(status=SimpleNamespace(code=0), deleted_num=1)
        )

    def call(self, uid="cluster", **changes):
        with patch.object(
            api.gcs_service_pb2_grpc, "InternalKVGcsServiceStub",
            return_value=SimpleNamespace(InternalKVCompareDelete=self.rpc),
        ), patch.object(
            api.gcs_service_pb2, "InternalKVCompareDeleteRequest",
            SimpleNamespace, create=True,
        ):
            return asyncio.run(api.delete_if_current(dict(self.body, **changes), uid, self.head))

    def test_no_unsafe_inputs(self):
        self.assertEqual(self.call(None), 503)
        self.assertEqual(self.call("different"), 409)
        for change in [
            dict(execution_id=None), dict(submission_id="../"),
            dict(status="RUNNING"), dict(start_time=True),
            dict(end_time=9), dict(extra="unknown"),
        ]:
            self.assertEqual(self.call(**change), 400)
        self.get.assert_not_called()

    def test_stale_or_legacy(self):
        for change in [
            dict(execution_id="b" * 32), dict(start_time=11),
            dict(end_time=21), dict(status="FAILED"),
        ]:
            self.assertEqual(self.call(**change), 409)
        self.get.return_value = b"{}"
        self.assertEqual(self.call(), 409)
        self.get.return_value = None
        self.assertEqual(self.call(), 409)
        self.rpc.assert_not_called()

    def test_compare_and_delete(self):
        self.assertEqual(self.call(), 200)
        request = self.rpc.await_args.args[0]
        self.assertEqual(request.expected, self.raw)
        self.assertEqual(request.key, self.get.await_args.args[0])
        self.assertEqual(request.namespace, b"job")
        self.rpc.return_value.deleted_num = 0
        self.assertEqual(self.call(), 409)
        self.rpc.return_value.status.code = 1
        self.assertEqual(self.call(), 503)
        self.rpc.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self.call()


if __name__ == "__main__":
    unittest.main()
