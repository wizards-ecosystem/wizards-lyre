import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from server import jobs, storage
from tests.test_acestep_worker_adapter import _RESET_STATE, _install_fake_acestep
from worker import acestep_worker


def _profile(client, endpoint="/v1/capabilities"):
    return next(p for p in client.get(endpoint).json()["profiles"] if p["id"] == "iterate")


def _post(client, url, body=None):
    result = client.post(url, json=body) if body is not None else client.post(url)
    assert result.is_success, result.text
    return result.json()


def _run(job_id):
    claimed = jobs.claim_next_queued_job()
    assert claimed and claimed["id"] == job_id
    jobs.run_claimed_job(claimed)


@pytest.mark.parametrize("endpoint", ["/api/capabilities", "/v1/capabilities"])
def test_completed_mock_does_not_validate_other_engines(api_client, monkeypatch, endpoint):
    pid = _post(api_client, "/api/projects", {"title": "Synthetic"})["id"]
    jid = _post(api_client, f"/v1/projects/{pid}/jobs", {"action": "generate"})["id"]
    _run(jid)
    assert _profile(api_client, endpoint)["validated"]
    for other in ["acestep", "remote"]:
        monkeypatch.setenv("LYRE_WORKER", other)
        assert not _profile(api_client, endpoint)["validated"], other


def test_cancelled_local_call_and_regeneration_have_separate_evidence(api_client, monkeypatch):
    monkeypatch.setenv("LYRE_WORKER", "acestep")
    monkeypatch.setitem(sys.modules, "torch", None)
    log = []
    _install_fake_acestep(monkeypatch, log)
    for key, value in _RESET_STATE.items():
        monkeypatch.setitem(acestep_worker._STATE, key, value)
    entered, release = threading.Event(), threading.Event()
    ai = sys.modules["acestep.inference"]
    original = ai.generate_music

    def delayed(**kwargs):
        entered.set()
        assert release.wait(5)
        return original(**kwargs)

    monkeypatch.setattr(ai, "generate_music", delayed)
    pid = _post(api_client, "/api/projects", {"title": "Synthetic"})["id"]
    jid = _post(api_client, f"/v1/projects/{pid}/jobs", {"action": "generate", "seed": 427})["id"]
    with ThreadPoolExecutor(max_workers=1) as executor:
        run = executor.submit(_run, jid)
        try:
            assert entered.wait(5), jobs.get_job(jid)
            decision = _post(api_client, f"/v1/jobs/{jid}/cancel")
            assert decision["status"] == "running"
        finally:
            release.set()
        run.result(timeout=5)
    assert jobs.get_job(jid)["status"] == "cancelled"
    assert storage.list_takes(pid) == []
    assert not _profile(api_client)["validated"]
    retry = _post(api_client, f"/v1/jobs/{jid}/retry")
    assert retry["id"] != jid
    assert jobs.get_job(retry["id"])["retry_of"] == jid
    _run(retry["id"])
    completed = jobs.get_job(retry["id"])
    assert completed["status"] == "done", completed
    kept = storage.get_take(pid, completed["take_id"])
    assert kept["provenance"]["model"]["backend"] == "acestep"
    assert len([ev for ev in log if ev[0] == "generate_music"]) == 2
    assert _profile(api_client)["validated"]
    monkeypatch.setenv("LYRE_WORKER", "mock")
    assert not _profile(api_client)["validated"]


def test_reclaim_does_not_credit_the_backend_that_only_finalized(api_client, monkeypatch):
    pid = _post(api_client, "/api/projects", {"title": "Recovered synthetic"})["id"]
    jid = _post(api_client, f"/v1/projects/{pid}/jobs", {"action": "generate"})["id"]
    with closing(jobs._connect()) as conn:
        conn.executescript(
            "CREATE TRIGGER stop_first BEFORE UPDATE OF status ON jobs "
            "WHEN NEW.status='done' BEGIN SELECT RAISE(ABORT,'fixture'); END;"
        )
    _run(jid)
    assert len(storage.list_takes(pid)) == 1 and jobs.get_job(jid)["status"] == "running"
    with closing(jobs._connect()) as conn:
        conn.executescript("DROP TRIGGER stop_first;")
    monkeypatch.setenv("LYRE_WORKER", "acestep")
    assert jobs.reclaim_stale_jobs(stale_after=-1) == [jid]
    _run(jid)
    assert jobs.get_job(jid)["status"] == "done" and len(storage.list_takes(pid)) == 1
    assert not _profile(api_client)["validated"]
    monkeypatch.setenv("LYRE_WORKER", "mock")
    assert _profile(api_client)["validated"]


def test_upgrade_keeps_unattributed_jobs_without_certifying_any_backend(api_client, monkeypatch):
    pid = _post(api_client, "/api/projects", {"title": "Synthetic legacy"})["id"]
    jid = _post(api_client, f"/v1/projects/{pid}/jobs", {"action": "generate"})["id"]
    _run(jid)
    original = jobs.get_job(jid)
    with closing(jobs._connect()) as conn:
        conn.execute("ALTER TABLE jobs DROP COLUMN render_backend")
        conn.commit()
    jobs.init_db()
    assert jobs.get_job(jid) == original and len(storage.list_takes(pid)) == 1
    for backend in ["mock", "acestep", "remote"]:
        monkeypatch.setenv("LYRE_WORKER", backend)
        assert not _profile(api_client)["validated"]
