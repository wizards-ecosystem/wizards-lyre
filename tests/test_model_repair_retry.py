import importlib

import pytest

from server import jobs, storage
from worker.acestep_worker import loading, settings


@pytest.mark.parametrize("prefix", ["/api", "/v1"])
def test_repair_model_then_retry_frozen_request(api_client, monkeypatch, tmp_path, prefix):
    checkpoints = tmp_path / "checkpoints"
    monkeypatch.setattr(settings, "CHECKPOINTS_ROOT", checkpoints)
    for name in (
        settings.DIT_CHECKPOINTS["quality"],
        settings.DEFAULT_LM,
        "vae",
        "Qwen3-Embedding-0.6B",
    ):
        path = checkpoints / name
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text("{}")
        (path / "model.safetensors").write_bytes(b"fixture")
    config = checkpoints / settings.DIT_CHECKPOINTS["quality"] / "config.json"
    config.write_text('{"unfinished":')

    project = api_client.post("/api/projects", json={"title": "Repair"}).json()["id"]
    project_url = f"/api/projects/{project}"
    plan = api_client.get(project_url).json()["plan"]

    def set_caption(caption):
        assert api_client.put(
            project_url + "/plan", json={**plan, "caption": caption, "caption_rewrite": False}
        ).is_success

    def quality():
        response = api_client.get(prefix + "/capabilities")
        assert response.is_success, response.text
        return next(p for p in response.json()["profiles"] if p["id"] == "quality")

    set_caption("Water over slate")
    with monkeypatch.context() as local:
        local.setenv("LYRE_WORKER", "acestep")
        jobs.publish_worker_capability("quality", True, None)
        report = quality()
        assert (report["supported"], report["files"], report["validated"]) == (
            False,
            "incomplete",
            False,
        )
        assert "./scripts/lyre models" in report["reason"]
        submitted = api_client.post(
            project_url + "/jobs",
            json={"action": "generate", "dit_profile": "quality", "seed": 431},
        )
        assert submitted.is_success, submitted.text
        source = submitted.json()["id"]
        local.setattr(
            importlib.import_module("worker.acestep_worker.run"),
            "_import_acestep",
            lambda: (None,) * 7,
        )
        local.setattr(
            loading, "_import_acestep", lambda: pytest.fail("attempted to load an invalid model")
        )
        claimed = jobs.claim_next_queued_job()
        assert claimed["id"] == source
        jobs.run_claimed_job(claimed)
        failed = jobs.get_job(source)
        assert failed["status"] == "error" and "model files incomplete" in failed["error"]
        set_caption("Different draft")
        config.write_text("{}")
        report = quality()
        assert (report["supported"], report["files"], report["validated"]) == (
            True,
            "present",
            False,
        )

    retry = api_client.post(
        prefix + f"/jobs/{source}/retry", headers={"Idempotency-Key": "synthetic-repair"}
    )
    assert retry.is_success, retry.text
    claimed = jobs.claim_next_queued_job()
    assert claimed["id"] == retry.json()["id"] and claimed["retry_of"] == source
    jobs.run_claimed_job(claimed)
    done = jobs.get_job(claimed["id"])
    assert done["status"] == "done", done["error"]
    take = storage.get_take(project, done["take_id"])
    assert take["caption"] == "Water over slate" and take["seed"] == 431
