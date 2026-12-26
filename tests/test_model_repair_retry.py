import hashlib
import importlib
import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from server import jobs, storage
from server.app import app
from worker import mock_worker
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
        # Imports expose the expected interface; no model may be constructed before preflight.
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


def test_repair_retry_and_export_a_kept_take(lyre_env, monkeypatch):
    checkpoints = lyre_env / "checkpoints"
    monkeypatch.setattr(settings, "CHECKPOINTS_ROOT", checkpoints)
    names = (settings.DIT_CHECKPOINTS["quality"], *settings.SHARED_CHECKPOINTS)
    for name in names:
        directory = checkpoints / name
        directory.mkdir(parents=True)
        (directory / "config.json").write_text("{}", encoding="utf-8")
        (directory / "model.safetensors").write_bytes(b"fixture")

    def run_queued():
        claimed = jobs.claim_next_queued_job()
        assert claimed is not None
        jobs.run_claimed_job(claimed)
        return jobs.get_job(claimed["id"])

    def write_failure(_path):
        raise RuntimeError("synthetic interruption before audio was written")

    with TestClient(app) as client:
        project = client.post("/api/projects", json={"title": "Recovery set"}).json()["id"]
        api_project = f"/api/projects/{project}"
        v1_project = f"/v1/projects/{project}"
        plan = client.get(api_project).json()["plan"]
        req = {"action": "generate", "dit_profile": "quality"}
        assert client.put(api_project + "/plan", json={**plan, "query": "rain on slate"}).is_success
        original = client.post(api_project + "/jobs", json=req)
        assert original.is_success, original.text
        original_id = original.json()["id"]
        with monkeypatch.context() as interrupted:
            interrupted.setattr(mock_worker, "_write_silent_wav", write_failure)
            failed = run_queued()
        assert (failed["id"], failed["status"]) == (original_id, "error")
        frozen = jobs.read_job(original_id)["resolved"]
        assert frozen is not None and frozen["seed"] != -1
        assert client.put(api_project + "/plan", json={**plan, "query": "bells at noon"}).is_success

    config = checkpoints / names[0] / "config.json"
    config.write_text('{"incomplete":', encoding="utf-8")
    with TestClient(app) as client:
        with monkeypatch.context() as inspect_local:
            inspect_local.setenv("LYRE_WORKER", "acestep")
            jobs.publish_worker_capability("quality", True, None)

            def quality():
                report = client.get("/v1/capabilities")
                assert report.is_success, report.text
                return next(item for item in report.json()["profiles"] if item["id"] == "quality")

            broken = quality()
            assert broken["files"] == "incomplete" and not broken["supported"]
            assert "./scripts/lyre models" in broken["reason"]
            config.write_text("{}", encoding="utf-8")
            ready = quality()
            assert ready["files"] == "present" and ready["supported"] and not ready["validated"]

        with monkeypatch.context() as retry_without_planner:

            def cannot_replan(_request):
                pytest.fail("retry must reuse the frozen brief")

            retry_without_planner.setattr(mock_worker, "_mock_planner", cannot_replan)
            response = client.post(
                f"/v1/jobs/{original_id}/retry", headers={"Idempotency-Key": "recovery"}
            )
            assert response.status_code == 202, response.text
            retried = run_queued()
        assert (retried["id"], retried["status"]) == (response.json()["id"], "done")
        output = client.get(f"/v1/jobs/{retried['id']}").json()
        assert output["retry_of"] == original_id and output["seed"] == frozen["seed"]
        take_id = output["take_id"]
        kept = client.post(v1_project + "/active_take", json={"take_id": take_id})
        assert kept.is_success and kept.json()["active_take_id"] == take_id

        stems = []
        for track in ("drums", "bass"):
            request = client.post(
                api_project + "/jobs",
                json={"action": "extract", "source_take_id": take_id, "track_name": track},
            )
            assert request.is_success, request.text
            stem = run_queued()
            assert stem["id"] == request.json()["id"] and stem["status"] == "done"
            stems.append(stem["take_id"])
        incomplete_stem = storage.take_dir(project, stems[1])
        (incomplete_stem / "mix.wav").write_bytes(b"")
        (incomplete_stem / "mix.mp3").unlink(missing_ok=True)
        (storage.take_dir(project, take_id) / "lyrics.lrc").touch()

        manifest_response = client.get(v1_project + "/export/manifest")
        assert manifest_response.is_success, manifest_response.text
        manifest = manifest_response.json()
        archived = client.get(manifest["export_url"])
        assert archived.is_success, archived.text
        with zipfile.ZipFile(io.BytesIO(archived.content)) as archive:
            manifest_in_zip = json.loads(archive.read("manifest.json"))
            assert manifest["take"] == manifest_in_zip["take"]
            assert manifest["take"]["id"] == take_id
            assert manifest["take"]["seed"] == frozen["seed"]
            assert manifest["take"]["brief"]["content_hash"] == frozen["brief"]["content_hash"]
            assert json.loads(archive.read("plan.json"))["query"] == "bells at noon"
            assert {entry["take_id"] for entry in manifest["files"] if entry["role"] == "stem"} == {
                stems[0]
            }
            assert any(entry["role"] == "lrc" for entry in manifest["unavailable"])
            assert any(
                entry.get("take_id") == stems[1] and "empty" in entry["reason"]
                for entry in manifest["unavailable"]
            )
            assert set(archive.namelist()) == {
                "manifest.json",
                "project.json",
                "plan.json",
                "mix.wav",
                f"{stems[0]}-extract-drums.wav",
            }
            for entry in manifest["files"]:
                data = archive.read(entry["path"])
                assert len(data) == entry["bytes"]
                assert "sha256:" + hashlib.sha256(data).hexdigest() == entry["sha256"]
