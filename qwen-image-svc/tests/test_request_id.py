"""每个请求一个 request_id：响应体、响应头和日志用同一个值。"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import main

DASHSCOPE = "/api/v1/services/aigc/multimodal-generation/generation"


class _FakePool:
    def ready_snapshot(self):
        return {}

    def queue_depth(self, op):
        return 0

    def close(self):
        pass


class _FakeJobs:
    def __init__(self, job):
        self.job = job

    def submit(self, task):
        return self.job

    def wait(self, job):
        return self.job

    def close(self):
        pass


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "AUTH_TOKEN", "test-token")
    monkeypatch.setattr(main, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(main, "WorkerPool", _FakePool)
    with TestClient(main.app, raise_server_exceptions=False) as test_client:
        yield test_client


def _auth():
    return {"Authorization": "Bearer test-token"}


def test_dashscope_error_request_id_matches_header_and_log(client, caplog):
    caplog.set_level(logging.INFO, logger="qwen_image_svc")
    response = client.post(DASHSCOPE, json={"model": "nope"}, headers=_auth())

    assert response.status_code in {400, 422}
    request_id = response.headers["x-request-id"]
    assert response.json()["request_id"] == request_id
    assert f"request_id={request_id}" in caplog.text
    assert f"status={response.status_code}" in caplog.text


def test_dashscope_success_uses_request_id_not_job_id(client, caplog):
    caplog.set_level(logging.INFO, logger="qwen_image_svc")
    job = SimpleNamespace(
        job_id="job-should-not-be-request-id",
        status="succeeded",
        blobs=["a" * 64],
        seeds=[1],
        elapsed_ms=1,
        error=None,
    )
    client.app.state.jobs = _FakeJobs(job)

    response = client.post(
        DASHSCOPE,
        json={
            "model": "Qwen-Image-2512",
            "input": {
                "messages": [
                    {"role": "user", "content": [{"text": "a cat"}]},
                ]
            },
        },
        headers=_auth(),
    )

    assert response.status_code == 200, response.text
    request_id = response.headers["x-request-id"]
    assert response.json()["request_id"] == request_id
    assert request_id != job.job_id
    assert f"request_id={request_id}" in caplog.text


def test_unhandled_error_logs_traceback_with_request_id(client, caplog):
    caplog.set_level(logging.ERROR, logger="qwen_image_svc")

    @main.app.get("/__boom")
    def boom():
        raise RuntimeError("CUDA error: unspecified launch failure")

    response = client.get("/__boom")
    assert response.status_code == 500
    request_id = response.headers["x-request-id"]
    assert f"request_id={request_id}" in caplog.text
    assert "CUDA error: unspecified launch failure" in caplog.text
    assert "Traceback" in caplog.text


def test_two_requests_get_different_request_ids(client):
    first = client.get("/healthz")
    second = client.get("/healthz")
    assert first.headers["x-request-id"] != second.headers["x-request-id"]
