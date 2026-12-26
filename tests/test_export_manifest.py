"""SPEC.md sec 16.6: the export ZIP's manifest agrees with the archive and
with the take it delivers, and says what is missing instead of omitting it.
"""

from __future__ import annotations

import hashlib
import io
import json
import wave
import zipfile
from urllib.parse import parse_qs, urlsplit

from fastapi.testclient import TestClient

from server import storage
from tests.helpers import wait_for_job


def _project_with_take(client: TestClient, title: str = "Export") -> tuple[str, str]:
    project_id = client.post("/api/projects", json={"title": title}).json()["id"]
    job = client.post(f"/api/projects/{project_id}/jobs", json={"action": "generate"}).json()
    done = wait_for_job(client, job["id"])
    assert done["status"] == "done", done.get("error")
    return project_id, done["take_id"]


def _archive(client: TestClient, url: str) -> zipfile.ZipFile:
    resp = client.get(url)
    assert resp.status_code == 200, resp.text
    return zipfile.ZipFile(io.BytesIO(resp.content))


def test_every_member_is_hashed_and_matches_the_archive(client: TestClient) -> None:
    project_id, take_id = _project_with_take(client)
    zf = _archive(client, f"/v1/projects/{project_id}/export")
    manifest = json.loads(zf.read("manifest.json"))
    assert manifest["schema"] == "lyre.export-manifest/1"
    assert manifest["project"]["id"] == project_id
    assert manifest["take"]["id"] == take_id
    assert manifest["take"]["provenance_complete"] is True

    listed = {entry["path"]: entry for entry in manifest["files"]}
    assert set(listed) | {"manifest.json"} == set(zf.namelist())
    for path, entry in listed.items():
        data = zf.read(path)
        assert entry["bytes"] == len(data), path
        assert entry["sha256"] == "sha256:" + hashlib.sha256(data).hexdigest(), path
    mix = listed["mix.wav"]
    assert mix["role"] == "mix"
    assert (mix["sample_rate"], mix["channels"], mix["duration_sec"]) == (8000, 1, 0.5)
    # The manifest's take hash is the take's own recorded hash.
    take = storage.get_take(project_id, take_id)
    assert mix["sha256"] == take["provenance"]["files"]["mix.wav"]["sha256"]
    assert manifest["take"]["actual"]["seed"] == take["seed"]
    assert "can have changed since the take was rendered" in manifest["notes"]["plan"]
    assert "not a backup" in manifest["notes"]["scope"]


def test_missing_optional_files_are_named_not_hidden(client: TestClient) -> None:
    project_id, _take = _project_with_take(client)
    manifest = client.get(f"/v1/projects/{project_id}/export/manifest").json()
    roles = {(entry["role"], entry["reason"]) for entry in manifest["unavailable"]}
    assert ("lrc", "ACE-Step produced no lyric timestamps for this take") in roles
    assert ("stem", "no extract or lego takes") in roles

    without = client.get(f"/v1/projects/{project_id}/export/manifest?include_stems=false").json()
    assert {"role": "stem", "reason": "not requested"} in without["unavailable"]
    assert parse_qs(urlsplit(without["export_url"]).query)["include_stems"] == ["false"]


def test_an_explicit_take_is_exported_instead_of_the_active_one(client: TestClient) -> None:
    project_id, first = _project_with_take(client)
    job = client.post(f"/api/projects/{project_id}/jobs", json={"action": "generate"}).json()
    second = wait_for_job(client, job["id"])["take_id"]
    assert storage.load_project(project_id)["active_take_id"] == first

    zf = _archive(client, f"/api/projects/{project_id}/export?take_id={second}")
    manifest = json.loads(zf.read("manifest.json"))
    assert manifest["take"]["id"] == second
    expected = storage.take_audio_path(project_id, second).read_bytes()
    assert zf.read("mix.wav") == expected


def test_manifest_download_stays_on_the_advertised_take(client: TestClient, monkeypatch) -> None:
    import worker.mock_worker as mock_worker

    samples = iter((b"\x01\x00", b"\x02\x00"))

    def write_distinct_wav(path):
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 8_000, 0, "NONE", "not compressed"))
            audio.writeframes(next(samples) * 4_000)
        return 0.5

    monkeypatch.setattr(mock_worker, "_write_silent_wav", write_distinct_wav)
    project_id, first = _project_with_take(client)
    api = f"/api/projects/{project_id}"
    endpoint = f"/v1/projects/{project_id}/export"
    queued = client.post(f"{api}/jobs", json={"action": "generate"})
    assert queued.is_success, queued.text
    done = wait_for_job(client, queued.json()["id"])
    assert done["status"] == "done", done.get("error")
    second = done["take_id"]

    report = client.get(f"{endpoint}/manifest?include_stems=false")
    assert report.is_success, report.text
    manifest = report.json()
    assert manifest["take"]["id"] == first
    first_hash = next(file["sha256"] for file in manifest["files"] if file["role"] == "mix")
    first_archive = _archive(client, manifest["export_url"])
    first_bytes = first_archive.read("mix.wav")

    switched = client.post(f"{api}/active_take", json={"take_id": second})
    assert switched.is_success, switched.text
    current = _archive(client, f"{endpoint}?include_stems=false")
    assert json.loads(current.read("manifest.json"))["take"]["id"] == second
    assert current.read("mix.wav") != first_bytes
    repeated = _archive(client, manifest["export_url"])
    repeated_manifest = json.loads(repeated.read("manifest.json"))
    assert repeated_manifest["take"]["id"] == first
    assert repeated.read("mix.wav") == first_bytes
    assert "sha256:" + hashlib.sha256(first_bytes).hexdigest() == first_hash
    assert {"role": "stem", "reason": "not requested"} in repeated_manifest["unavailable"]

    explicit = client.get(f"{endpoint}/manifest?include_stems=false&take_id={first}").json()
    assert explicit["export_url"] == manifest["export_url"]


def test_a_kept_take_without_audio_is_an_error_not_a_silent_gap(client: TestClient) -> None:
    project_id, take_id = _project_with_take(client)
    storage.take_audio_path(project_id, take_id).unlink()
    (storage.take_dir(project_id, take_id) / "mix.mp3").unlink(missing_ok=True)
    resp = client.get(f"/v1/projects/{project_id}/export")
    assert resp.status_code == 400
    assert resp.json()["error"]["param"] == "take_id"

    unknown = client.get(f"/v1/projects/{project_id}/export?take_id=nope")
    assert unknown.status_code == 400
    api_unknown = client.get(f"/api/projects/{project_id}/export?take_id=nope")
    assert api_unknown.status_code == 400
    assert "take not found" in api_unknown.json()["detail"]


def test_a_failed_take_cannot_be_exported(client: TestClient, monkeypatch) -> None:
    import worker.mock_worker as mock_worker_module

    project_id, _good = _project_with_take(client)

    def boom(**_kwargs):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(mock_worker_module, "run_job", boom)
    job = client.post(f"/api/projects/{project_id}/jobs", json={"action": "generate"}).json()
    failed = wait_for_job(client, job["id"])
    resp = client.get(f"/v1/projects/{project_id}/export?take_id={failed['take_id']}")
    assert resp.status_code == 400
    assert "failed" in resp.json()["error"]["message"]


def test_a_legacy_take_is_exported_with_unknown_provenance(client: TestClient) -> None:
    project_id, take_id = _project_with_take(client)
    meta_path = storage.take_dir(project_id, take_id) / "meta.json"
    legacy = json.loads(meta_path.read_text(encoding="utf-8"))
    legacy.pop("provenance")
    legacy.pop("job_id")
    meta_path.write_text(json.dumps(legacy), encoding="utf-8")

    manifest = json.loads(
        _archive(client, f"/v1/projects/{project_id}/export").read("manifest.json")
    )
    take = manifest["take"]
    assert take["id"] == take_id
    assert take["provenance_complete"] is False
    assert take["brief"] is None and take["actual"] is None and take["requested"] is None
    # The audio facts are still read from the file itself.
    mix = next(entry for entry in manifest["files"] if entry["role"] == "mix")
    assert mix["sample_rate"] == 8000


def test_stems_are_listed_with_their_take(client: TestClient, monkeypatch) -> None:
    from unittest.mock import Mock

    from server.generation import artifacts

    project_id, source = _project_with_take(client)
    job = client.post(
        f"/api/projects/{project_id}/jobs",
        json={"action": "extract", "source_take_id": source, "track_name": "../../drums"},
    ).json()
    stem_take = wait_for_job(client, job["id"])["take_id"]
    hash_file = Mock(wraps=artifacts.sha256_file)
    monkeypatch.setattr(artifacts, "sha256_file", hash_file)
    endpoint = f"/v1/projects/{project_id}/export"
    assert client.get(endpoint + "/manifest").is_success
    assert sorted(call.args[0].parent.name for call in hash_file.call_args_list) == sorted(
        (source, stem_take)
    )
    hash_file.reset_mock()
    zf = _archive(client, endpoint)
    assert sorted(call.args[0].parent.name for call in hash_file.call_args_list) == sorted(
        (source, stem_take)
    )
    manifest = json.loads(zf.read("manifest.json"))
    stems = [entry for entry in manifest["files"] if entry["role"] == "stem"]
    assert [stem["take_id"] for stem in stems] == [stem_take]
    assert stems[0]["path"] == f"{stem_take}-extract-drums.wav"
    assert stems[0]["path"] in zf.namelist()


def test_export_leaves_incomplete_optional_artifacts_out(client: TestClient) -> None:
    project_id, source = _project_with_take(client)

    def extract(track: str) -> str:
        created = client.post(
            f"/api/projects/{project_id}/jobs",
            json={"action": "extract", "source_take_id": source, "track_name": track},
        )
        assert created.is_success, created.text
        done = wait_for_job(client, created.json()["id"])
        assert done["status"] == "done", done["error"]
        return done["take_id"]

    intact, empty, missing = (extract(track) for track in ("drums", "vocals", "bass"))
    for take_id in (empty, missing):
        directory = storage.take_dir(project_id, take_id)
        for audio in directory.glob("mix.*"):
            audio.unlink()
    (storage.take_dir(project_id, empty) / "mix.wav").touch()
    lrc = storage.take_dir(project_id, source) / "lyrics.lrc"
    lrc.touch()

    endpoint = f"/v1/projects/{project_id}/export"
    manifests = [
        client.get(endpoint + "/manifest").json(),
        json.loads(_archive(client, endpoint).read("manifest.json")),
        json.loads(
            _archive(client, f"/api/projects/{project_id}/export").read("manifest.json")
        ),
    ]
    for manifest in manifests:
        assert any(
            file["role"] == "mix" and file["take_id"] == source for file in manifest["files"]
        )
        assert [file["take_id"] for file in manifest["files"] if file["role"] == "stem"] == [intact]
        assert not any(file["role"] == "lrc" for file in manifest["files"])
        unavailable = manifest["unavailable"]
        assert any(item["role"] == "lrc" and "empty" in item["reason"] for item in unavailable)
        by_take = {
            item["take_id"]: item["reason"] for item in unavailable if item["role"] == "stem"
        }
        assert "empty" in by_take[empty]
        assert "no audio file" in by_take[missing]
    zip_names = _archive(client, endpoint).namelist()
    assert not any(name.startswith((empty, missing)) or name == "lyrics.lrc" for name in zip_names)
    assert f"{intact}-extract-drums.wav" in zip_names

    lrc.write_text("[00:00.00]A line\n", encoding="utf-8")
    assert _archive(client, endpoint).read("lyrics.lrc") == lrc.read_bytes()

    for audio in storage.take_dir(project_id, intact).glob("mix.*"):
        audio.unlink()
    unavailable = client.get(endpoint + "/manifest").json()["unavailable"]
    assert {item["take_id"] for item in unavailable if item["role"] == "stem"} == {
        intact, empty, missing,
    }


def test_delivery_uses_remaining_mix_when_preferred_file_is_empty(client: TestClient) -> None:
    project, take = _project_with_take(client)
    directory = storage.take_dir(project, take)
    (directory / "mix.wav").write_bytes(b"")
    lrc = directory / "lyrics.lrc"
    lrc.write_bytes(b"")
    lrc_url = f"/api/projects/{project}/takes/{take}/lrc"
    assert client.get(lrc_url).status_code == 404
    lrc.write_bytes(b"[00:00]rain")
    assert client.get(lrc_url).content == lrc.read_bytes()
    mp3 = b"synthetic mp3 bytes"
    (directory / "mix.mp3").write_bytes(mp3)
    base = f"/v1/artifacts/{project}/{take}"
    assert client.head(f"{base}/mix.wav").status_code == 404
    assert int(client.head(f"{base}/mix.mp3").headers["content-length"]) == len(mp3)
    assert client.get(f"{base}/mix.mp3").content == mp3
    audio_url = f"/api/projects/{project}/takes/{take}/audio"
    audio = client.get(audio_url)
    assert audio.headers["content-type"] == "audio/mpeg"
    assert audio.content == mp3
    manifest_url = f"/v1/projects/{project}/export/manifest"
    report = client.get(manifest_url)
    assert report.status_code == 200, report.text
    files = [entry for entry in report.json()["files"] if entry["role"] == "mix"]
    assert [(entry["path"], entry["bytes"]) for entry in files] == [("mix.mp3", len(mp3))]
    assert any(item["role"] == "mix.wav" for item in report.json()["unavailable"])
    archive = _archive(client, f"/v1/projects/{project}/export")
    assert archive.read("mix.mp3") == mp3
    assert "mix.wav" not in archive.namelist()

    (directory / "mix.mp3").write_bytes(b"")
    assert client.get(audio_url).status_code == 404
    assert client.get(manifest_url).status_code == 400


def test_worker_cannot_publish_lyrics_without_downloadable_audio(client, monkeypatch):
    from worker import mock_worker

    generate = mock_worker.run_job

    def lyrics_only(**kwargs):
        meta, plan, _ = generate(**kwargs)
        directory = kwargs["take_dir"]
        (directory / "mix.wav").write_bytes(b"")
        (directory / "mix.mp3").unlink(missing_ok=True)
        return meta, plan, "[00:00]rain"

    monkeypatch.setattr(mock_worker, "run_job", lyrics_only)
    project = client.post("/api/projects", json={"title": "Empty render"}).json()["id"]
    base = f"/api/projects/{project}"
    job = client.post(f"{base}/jobs", json={"action": "generate"}).json()
    done = wait_for_job(client, job["id"])
    assert done["status"] == "error"
    assert "no audio" in str(done["error"]).lower()
    assert client.get(base).json()["project"]["active_take_id"] is None
    assert not client.get(f"/v1/jobs/{job['id']}").json()["artifacts"]


def test_failed_kept_take_with_leftover_audio_is_never_delivered(client: TestClient) -> None:
    project, kept = _project_with_take(client)
    meta_path = storage.take_dir(project, kept) / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["error"] = "synthetic stale selection"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    for suffix in ("export", "export/manifest"):
        url = f"/v1/projects/{project}/{suffix}"
        for params in ({}, {"take_id": kept}):
            response = client.get(url, params=params)
            assert response.status_code == 400
            assert response.json()["error"]["param"] == "take_id"
    assert storage.load_project(project)["active_take_id"] == kept


def test_failed_stem_is_excluded_even_if_error_message_is_empty(client: TestClient) -> None:
    project, kept = _project_with_take(client)
    stale, directory = storage.allocate_take_dir(project)
    (directory / "mix.wav").write_bytes(storage.take_audio_path(project, kept).read_bytes())
    storage.write_take_meta(project, stale, {"id": stale, "task_type": "extract", "error": ""})
    base = f"/v1/projects/{project}/export"
    report = client.get(base + "/manifest").json()
    assert not any(row["take_id"] == stale for row in report["files"])
    with _archive(client, report["export_url"]) as archive:
        assert not any(name.startswith(stale + "-") for name in archive.namelist())
