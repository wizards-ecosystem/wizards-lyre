"""POST /api/projects/{id}/active_take: lets the UI walk parent_take_id and
restore an earlier take as active without deleting history (SPEC.md sec 12
Phase 5, sec 7.3). No GPU, no CUDA, no ACE-Step -- uses the mocked worker.

Mirrors tests/test_cover_flow.py's fixture/harness setup.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from helpers import wait_for_job

from server import storage


def _generate_take(client: TestClient, project_id: str) -> str:
    resp = client.post(
        f"/api/projects/{project_id}/jobs",
        json={"action": "generate", "dit_profile": "iterate", "seed": -1},
    )
    assert resp.status_code == 200
    job = wait_for_job(client, resp.json()["id"])
    assert job["status"] == "done"
    assert job["take_id"]
    return job["take_id"]


def test_set_active_take_restores_an_earlier_take(client: TestClient) -> None:
    project = client.post("/api/projects", json={"title": "Restore Test"}).json()
    project_id = project["id"]
    client.put(
        f"/api/projects/{project_id}/plan",
        json={**storage.default_plan(), "caption": "synthwave"},
    )

    first_take_id = _generate_take(client, project_id)
    second_take_id = _generate_take(client, project_id)
    assert first_take_id != second_take_id

    # SPEC.md sec 16.5: the first take becomes active, and a later
    # generation never replaces the kept take on its own.
    resp = client.get(f"/api/projects/{project_id}")
    assert resp.status_code == 200
    assert resp.json()["project"]["active_take_id"] == first_take_id
    resp = client.post(f"/api/projects/{project_id}/active_take", json={"take_id": second_take_id})
    assert resp.json()["active_take_id"] == second_take_id

    # Walk parent_take_id back: restore the first take as active without
    # deleting either take's history.
    resp = client.post(
        f"/api/projects/{project_id}/active_take",
        json={"take_id": first_take_id},
    )
    assert resp.status_code == 200
    assert resp.json()["active_take_id"] == first_take_id

    resp = client.get(f"/api/projects/{project_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["project"]["active_take_id"] == first_take_id
    # Neither take was deleted.
    assert {t["id"] for t in body["takes"]} == {first_take_id, second_take_id}


def test_set_active_take_404s_on_nonexistent_take(client: TestClient) -> None:
    project = client.post("/api/projects", json={"title": "Restore 404 Test"}).json()
    project_id = project["id"]

    resp = client.post(
        f"/api/projects/{project_id}/active_take",
        json={"take_id": "does-not-exist"},
    )
    assert resp.status_code == 404


def test_set_active_take_rejects_a_failed_take(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An active take must be playable (SPEC.md sec 7.3 `error`) -- a take
    whose generation failed should be rejected with 400, not silently made
    active."""
    project = client.post("/api/projects", json={"title": "Restore Error Test"}).json()
    project_id = project["id"]
    client.put(
        f"/api/projects/{project_id}/plan",
        json={**storage.default_plan(), "caption": "synthwave"},
    )

    import worker.mock_worker as mock_worker_module

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated generation failure")

    monkeypatch.setattr(mock_worker_module, "run_job", _boom)

    resp = client.post(
        f"/api/projects/{project_id}/jobs",
        json={"action": "generate", "dit_profile": "iterate", "seed": -1},
    )
    job = wait_for_job(client, resp.json()["id"])
    assert job["status"] == "error"
    failed_take_id = job["take_id"]
    assert failed_take_id

    resp = client.post(
        f"/api/projects/{project_id}/active_take",
        json={"take_id": failed_take_id},
    )
    assert resp.status_code == 400


@pytest.mark.parametrize("api", ["/api", "/v1"])
@pytest.mark.parametrize("empty_wav", [False, True])
def test_broken_mix_cannot_replace_kept_take(client: TestClient, api: str, empty_wav: bool) -> None:
    project = client.post("/api/projects", json={"title": "Keep playable take"}).json()["id"]
    kept = _generate_take(client, project)
    other = _generate_take(client, project)
    directory = storage.take_dir(project, other)
    wav = directory / "mix.wav"
    if empty_wav:
        wav.write_bytes(b"")
    else:
        wav.unlink()
    (directory / "mix.mp3").unlink(missing_ok=True)
    select = f"{api}/projects/{project}/active_take"

    assert client.post(select, json={"take_id": other}).status_code == 400
    assert storage.load_project(project)["active_take_id"] == kept
    manifest = client.get(f"/v1/projects/{project}/export/manifest").json()
    assert manifest["take"]["id"] == kept
    assert storage.get_take(project, other)["id"] == other

    (directory / "mix.mp3").write_bytes(b"synthetic nonempty fallback")
    accepted = client.post(select, json={"take_id": other})
    assert accepted.status_code == 200
    assert accepted.json()["active_take_id"] == other


@pytest.mark.parametrize("fallback", [False, True])
def test_new_job_only_replaces_an_unplayable_active_mix(client: TestClient, fallback: bool) -> None:
    project = client.post("/api/projects", json={"title": "Recover kept mix"}).json()["id"]
    first = _generate_take(client, project)
    directory = storage.take_dir(project, first)
    (directory / "mix.wav").write_bytes(b"")
    mp3 = directory / "mix.mp3"
    if fallback:
        mp3.write_bytes(b"synthetic available mix")
    else:
        mp3.unlink(missing_ok=True)

    second = _generate_take(client, project)
    expected = first if fallback else second
    assert storage.load_project(project)["active_take_id"] == expected
    manifest = client.get(f"/v1/projects/{project}/export/manifest")
    assert manifest.status_code == 200
    assert manifest.json()["take"]["id"] == expected
