from unittest.mock import patch

from server import jobs, storage
from server.jobs import queue
from worker import mock_worker


def test_worker_claims_retry_with_its_original_brief_and_seed(api_client):
    project = api_client.post("/api/projects", json={"title": "First claim"}).json()["id"]
    project_url = f"/api/projects/{project}"
    plan_url = f"{project_url}/plan"
    plan = api_client.get(project_url).json()["plan"]
    assert api_client.put(plan_url, json={**plan, "query": "rain on slate"}).is_success
    job = api_client.post(f"{project_url}/jobs", json={"action": "generate"}).json()["id"]
    with patch.object(mock_worker, "_write_silent_wav", side_effect=RuntimeError("no audio")):
        jobs.run_claimed_job(jobs.claim_next_queued_job())
    original = jobs.read_job(job)
    assert original["status"] == "error" and original["resolved"] is not None
    assert api_client.put(plan_url, json={**plan, "query": "bells at noon"}).is_success

    get_job = queue.get_job
    claimed = []

    def claim_before_response(job_id):
        if job_id != job and not claimed:
            claimed.append(jobs.claim_next_queued_job())
        return get_job(job_id)

    with patch.object(queue, "get_job", claim_before_response):
        response = api_client.post(f"/api/jobs/{job}/retry")
    assert response.is_success, response.text
    (retry,) = claimed
    assert retry["id"] == response.json()["id"]
    assert retry["payload"]["creation"] == original["payload"]["creation"]
    assert retry["resolved"] == original["resolved"]

    with patch.object(mock_worker, "_mock_planner", side_effect=AssertionError("replanned")):
        jobs.run_claimed_job(retry)
    done = jobs.get_job(retry["id"])
    assert done["status"] == "done", done["error"]
    take = storage.get_take(project, done["take_id"])
    assert take["seed"] == original["resolved"]["seed"]
    assert (
        take["provenance"]["brief"]["content_hash"]
        == (original["resolved"]["brief"]["content_hash"])
    )
