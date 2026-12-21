"""Compare the exact terminal record at the GCS storage boundary."""

import json
import re

from ray._private.ray_constants import KV_NAMESPACE_JOB
from ray.core.generated import gcs_service_pb2, gcs_service_pb2_grpc
from ray.dashboard.modules.job.common import JobInfoStorageClient

_MATCH = ("execution_id", "status", "start_time", "end_time")


def valid(body):
    if not isinstance(body, dict) or set(body) != {
        "cluster_uid", "submission_id", *_MATCH
    }:
        return False
    return (
        isinstance(body["submission_id"], str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", body["submission_id"])
        and isinstance(body["execution_id"], str)
        and re.fullmatch(r"[0-9a-f]{32}", body["execution_id"])
        and body["status"] in ("SUCCEEDED", "FAILED", "STOPPED")
        and type(body["start_time"]) is int
        and type(body["end_time"]) is int
        and 0 < body["start_time"] <= body["end_time"]
    )


async def delete_if_current(body, cluster_uid, head):
    if not cluster_uid:
        return 503
    if not valid(body):
        return 400
    if body["cluster_uid"] != cluster_uid:
        return 409
    key = JobInfoStorageClient.JOB_DATA_KEY.format(job_id=body["submission_id"]).encode()
    raw = await head.gcs_client.async_internal_kv_get(
        key, namespace=KV_NAMESPACE_JOB, timeout=5
    )
    if not raw:
        return 409
    record = json.loads(raw)
    if not isinstance(record, dict) or any(
        type(record.get(k)) is not type(body[k]) or record[k] != body[k]
        for k in _MATCH
    ):
        return 409

    # Never retry via InternalKVDel, including on old or unreachable GCS servers.
    stub = gcs_service_pb2_grpc.InternalKVGcsServiceStub(head.aiogrpc_gcs_channel)
    reply = await stub.InternalKVCompareDelete(
        gcs_service_pb2.InternalKVCompareDeleteRequest(
            key=key, namespace=KV_NAMESPACE_JOB, expected=raw
        ),
        timeout=5,
    )
    if reply.status.code:
        return 503
    return 200 if reply.deleted_num == 1 else 409
