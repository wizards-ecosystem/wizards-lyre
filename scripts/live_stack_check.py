"""End-to-end check against the live stack: HTTP server + worker + real GPU.

Unlike `scripts/smoke-gpu.py`, which calls `worker.acestep_worker.run_job`
directly, this drives the actual HTTP API against a running server and a
running worker. That is the only way to exercise what the two processes do
*together* -- the SQLite queue, the heartbeat lease, the base-model swap, plan
persistence, and the file layout on disk -- which is exactly the surface no
unit test can cover, because `pytest` deliberately never loads a GPU
(SPEC.md sec 11).

Nothing here imports torch or acestep. It is an HTTP client and a WAV reader,
so it is safe to run, lint, and type-check anywhere; only the *server* it
talks to needs the GPU.

Usage (from the repository root, with both processes already running):

    ./scripts/lyre server            # terminal 1
    ./scripts/lyre worker            # terminal 2
    ./scripts/lyre live-check        # terminal 3

    ./scripts/lyre live-check --stages generate,cover     # a subset
    ./scripts/lyre live-check --include-lora              # adds ~1 hour
    ./scripts/lyre live-check --keep                      # keep the project

Exit code is 0 only if every selected stage passed.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import io
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# A generated take must actually contain sound. A run that silently produces
# digital silence is the failure mode a "did the job say done?" check misses
# entirely, and it is exactly what a broken checkpoint or a misrouted VAE
# decode looks like from the outside.
MIN_RMS = 0.001
# worker/mock_worker.py writes a half-second of silence at 8 kHz. Real
# ACE-Step output is 44.1/48 kHz and seconds long, so a take matching this is
# the mock backend rather than a broken GPU -- worth saying explicitly.
MOCK_SAMPLE_RATE = 8000
MOCK_MAX_DURATION_SEC = 1.0
# ACE-Step does not hit a requested duration exactly; it lands within a frame
# or so of it. Wide enough not to be flaky, tight enough that a profile
# ignoring `duration` entirely still fails.
DURATION_TOLERANCE_SEC = 6.0
# Real generation is slow, and a studio_ops swap unloads and reloads a
# checkpoint first.
JOB_TIMEOUT_SEC = 15 * 60
PROFILE_TIMEOUT_SEC = 45 * 60
LORA_TRAIN_TIMEOUT_SEC = 3 * 60 * 60
POLL_INTERVAL_SEC = 2.0


class CheckFailed(Exception):
    """A stage assertion failed. Carries a message meant for a human."""


@dataclass
class Stage:
    name: str
    detail: str
    ok: bool = False
    skipped: bool = False
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)
    error: str | None = None


# --------------------------------------------------------------------------
# HTTP


class Api:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")

    def _request(self, method: str, path: str, body: dict | None = None, raw: bool = False):
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                payload = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise CheckFailed(f"{method} {path} -> HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise CheckFailed(
                f"{method} {path} -> cannot reach the server at {self.base} ({exc.reason}). "
                "Is `./scripts/lyre server` running?"
            ) from exc
        return payload if raw else (json.loads(payload) if payload else None)

    def get(self, path: str):
        return self._request("GET", path)

    def get_bytes(self, path: str) -> bytes:
        return self._request("GET", path, raw=True)

    def post(self, path: str, body: dict | None = None):
        return self._request("POST", path, body)

    def post_detailed(self, path: str, body: dict) -> tuple[int, dict[str, str], dict]:
        """POST JSON and return the status, lower-cased headers, and body.

        `urlopen` treats every 2xx as success, including the 202 from
        `POST /v1/songs`. Callers that need the status or `Location` use this.
        """
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            self.base + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                payload = json.loads(resp.read())
                headers = {key.lower(): value for key, value in resp.headers.items()}
                return int(resp.status), headers, payload
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise CheckFailed(f"POST {path} -> HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise CheckFailed(
                f"POST {path} -> cannot reach the server at {self.base} ({exc.reason}). "
                "Is `./scripts/lyre server` running?"
            ) from exc

    def put(self, path: str, body: dict):
        return self._request("PUT", path, body)

    def patch(self, path: str, body: dict):
        return self._request("PATCH", path, body)

    def delete(self, path: str) -> None:
        self._request("DELETE", path)

    def upload(self, path: str, filename: str, content: bytes) -> dict:
        boundary = uuid.uuid4().hex
        body = b"".join(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode(),
                b"Content-Type: audio/wav\r\n\r\n",
                content,
                f"\r\n--{boundary}--\r\n".encode(),
            ]
        )
        req = urllib.request.Request(
            self.base + path,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read())


# --------------------------------------------------------------------------
# Audio inspection -- stdlib only, so this script stays importable anywhere


def wav_stats(data: bytes) -> tuple[float, float, int]:
    """(duration_sec, peak-normalized RMS, sample_rate) for a PCM WAV payload."""
    with wave.open(io.BytesIO(data), "rb") as handle:
        channels = handle.getnchannels()
        frames = handle.getnframes()
        rate = handle.getframerate()
        width = handle.getsampwidth()
        raw = handle.readframes(frames)

    frame_bytes = width * channels
    if len(raw) != frames * frame_bytes:
        raise CheckFailed("the WAV data is truncated; its declared duration cannot be trusted")
    if not frames:
        return 0.0, 0.0, rate
    samples: Iterator[int]
    if width == 1:
        samples = (byte - 128 for byte in raw)
    elif width == 3:
        samples = (
            int.from_bytes(raw[i : i + 3], "little", signed=True)
            for i in range(0, len(raw), 3)
        )
    elif width in (2, 4):
        unpacked = array.array("h" if width == 2 else "i")
        unpacked.frombytes(raw)
        if sys.byteorder != "little":
            unpacked.byteswap()
        samples = iter(unpacked)
    else:
        raise CheckFailed(f"cannot measure loudness for {8 * width}-bit WAV samples")
    sample_count = frames * channels
    total = sum(float(sample) * sample for sample in samples)
    return frames / rate, math.sqrt(total / sample_count) / (1 << (8 * width - 1)), rate


def silent_wav(seconds: float = 8.0, rate: int = 44100) -> bytes:
    """A valid WAV to feed the upload/ingest stage, so that stage tests the
    upload path rather than depending on a file the operator has lying about."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


# --------------------------------------------------------------------------
# Shared helpers


class Run:
    """State threaded through the stages: the client, the project under test,
    and the takes produced so far."""

    def __init__(
        self, api: Api, project_id: str, projects_dir: Path | None, allow_mock: bool = False
    ) -> None:
        self.api = api
        self.project_id = project_id
        self.projects_dir = projects_dir
        self.allow_mock = allow_mock
        self.takes: dict[str, dict] = {}  # label -> take meta

    def project_path(self) -> Path | None:
        """This project's directory, or None when the server's storage is not
        readable from here -- it may be another machine, or a different
        LYRE_PROJECTS_DIR. Stages degrade to API-only checks rather than
        failing on something that is not the server's fault."""
        if self.projects_dir is None:
            return None
        path = self.projects_dir / self.project_id
        return path if path.exists() else None

    def wait_for_job(
        self, job_id: str, timeout: float = JOB_TIMEOUT_SEC, *, allow_cancelled: bool = False
    ) -> dict:
        deadline = time.monotonic() + timeout
        last = ""
        while time.monotonic() < deadline:
            job = self.api.get(f"/api/jobs/{job_id}")
            if job["status"] in ("done", "error", "cancelled"):
                if job["status"] == "error":
                    raise CheckFailed(f"job {job['action']} failed: {job['error']}")
                if job["status"] == "cancelled" and not allow_cancelled:
                    raise CheckFailed(f"job {job['action']} was cancelled unexpectedly")
                return job
            status = f"{job['action']}:{job['status']}:{job.get('stage') or '-'}"
            if status != last:
                print(f"      {status} ...", flush=True)
                last = status
            time.sleep(POLL_INTERVAL_SEC)
        raise CheckFailed(
            f"job {job_id} still {job['status']} after {timeout / 60:.0f} min. "
            "Check the worker's terminal -- a stuck job usually means it crashed or is "
            "waiting on a model download."
        )

    def enqueue(self, body: dict, *, timeout: float | None = None) -> dict:
        job = self.api.post(f"/api/projects/{self.project_id}/jobs", body)
        if timeout is None:
            timeout = LORA_TRAIN_TIMEOUT_SEC if body["action"] == "train_lora" else JOB_TIMEOUT_SEC
        finished = self.wait_for_job(job["id"], timeout)
        return finished

    def take(self, take_id: str) -> dict:
        for meta in self.api.get(f"/api/projects/{self.project_id}/takes"):
            if meta["id"] == take_id:
                return meta
        raise CheckFailed(f"take {take_id} is missing from the take list after its job finished")

    def audio(self, take_id: str) -> bytes:
        return self.api.get_bytes(f"/api/projects/{self.project_id}/takes/{take_id}/audio")

    def check_audio(self, take_id: str, expected_sec: float | None, notes: list[str]) -> None:
        data = self.audio(take_id)
        duration, rms, rate = wav_stats(data)
        notes.append(f"{len(data) / 1e6:.1f} MB, {duration:.1f}s, {rate} Hz, rms {rms:.4f}")

        looks_mocked = rate == MOCK_SAMPLE_RATE and duration <= MOCK_MAX_DURATION_SEC
        if looks_mocked and not self.allow_mock:
            raise CheckFailed(
                f"this take is {duration:.1f}s of silence at {rate} Hz, which is what "
                "worker/mock_worker.py writes -- the worker is running the mocked backend. "
                "Every audio, duration, and model-swap assertion here would be meaningless. "
                "Restart the worker without LYRE_WORKER=mock, or pass --allow-mock to check "
                "this script itself."
            )
        if self.allow_mock:
            notes.append("audio assertions skipped (--allow-mock)")
            return
        if rms == 0.0:
            raise CheckFailed(
                f"take {take_id[:8]} is digital silence. The job reported success, so this is a "
                "generation or VAE-decode problem, not a queue problem."
            )
        if not math.isfinite(rms) or rms < MIN_RMS:
            raise CheckFailed(f"take {take_id[:8]} is effectively silent (rms {rms:.5f})")
        if expected_sec is not None and abs(duration - expected_sec) > DURATION_TOLERANCE_SEC:
            raise CheckFailed(
                f"take {take_id[:8]} is {duration:.1f}s but {expected_sec:.0f}s was requested "
                f"(tolerance {DURATION_TOLERANCE_SEC:.0f}s)"
            )

    def loaded_profile(self) -> str | None:
        return self.api.get("/api/health").get("dit_loaded")


# --------------------------------------------------------------------------
# Stages
#
# Each returns notes for the report and raises CheckFailed with an actionable
# message on failure. They run in order and later stages reuse earlier takes,
# so `--stages` selects a prefix-consistent subset rather than arbitrary ones.


def stage_preflight(run: Run, notes: list[str]) -> None:
    """The stack is up and the worker has actually reported in.

    Whether it is the real backend or the mock is settled by the first take's
    audio, not here: `/api/health` does not name the backend once a worker has
    published a status, so the fingerprint in `Run.check_audio` is the reliable
    signal."""
    health = run.api.get("/api/health")
    notes.append(f"gpu: {health['gpu']}")
    if "not reported yet" in (health.get("gpu") or ""):
        raise CheckFailed(
            "no worker has ever checked in. Start `./scripts/lyre worker` in another terminal."
        )
    if str(health.get("gpu", "")).startswith("unavailable:"):
        raise CheckFailed(
            f"the worker is not ready: {health['gpu']}. Its terminal will say why -- usually "
            "missing weights (`./scripts/lyre models`) or no CUDA device."
        )
    notes.append(f"dit_loaded: {health.get('dit_loaded')}")


def stage_simple_generate(run: Run, notes: list[str]) -> None:
    """Simple mode: a natural-language query, and ACE-Step's 5Hz LM fills the
    plan (SPEC.md sec 7.2). The filled plan must be persisted, not just used."""
    run.api.put(
        f"/api/projects/{run.project_id}/plan",
        {"query": "slow melancholy piano, felt hammers, room tone"},
    )
    job = run.enqueue({"action": "generate", "seed": -1})
    take = run.take(job["take_id"])
    run.takes["simple"] = take

    if take["seed"] in (-1, None):
        raise CheckFailed("seed -1 must be replaced by the seed actually used (SPEC.md sec 7.3)")
    if take["task_type"] != "text2music":
        raise CheckFailed(f"expected task_type text2music, got {take['task_type']}")

    plan = run.api.get(f"/api/projects/{run.project_id}")["plan"]
    if not (plan.get("caption") or "").strip():
        raise CheckFailed(
            "the LM did not fill (or the server did not persist) a caption for a simple-mode "
            "generate. The plan patch is what makes simple mode reusable."
        )
    notes.append(f"seed {take['seed']}, caption {plan['caption'][:60]!r}")

    # Duration is NOT asserted against a requested value here: in simple mode
    # the LM chooses it along with bpm and key (SPEC.md sec 7.2, use_cot_metas).
    # What must hold is that its choice is recorded consistently -- the plan on
    # disk, the take's metadata, and the audio itself all have to agree, or the
    # UI shows one number while the file is another.
    # SPEC.md sec 16.4: the take's duration_sec is the measured file length;
    # what was asked for is in provenance. The draft holds the planned value.
    actual = (take.get("provenance") or {}).get("actual") or {}
    if plan.get("duration_sec") != actual.get("duration_sec"):
        raise CheckFailed(
            f"the planner chose a duration but plan.json says {plan.get('duration_sec')} while "
            f"the take rendered with {actual.get('duration_sec')} -- the filled plan was not "
            "persisted consistently"
        )
    for meta_field in ("bpm", "keyscale"):
        if not plan.get(meta_field):
            raise CheckFailed(
                f"simple mode left {meta_field} unfilled; the LM is supposed to set it"
            )
    notes.append(
        f"LM chose {plan['duration_sec']}s, {plan['bpm']} bpm, {plan['keyscale']}; "
        "plan and take agree"
    )
    if take.get("score") is not None:
        notes.append(f"quality score {take['score']}")
    if take.get("has_lrc"):
        lrc = run.api.get_bytes(f"/api/projects/{run.project_id}/takes/{take['id']}/lrc")
        notes.append(f"lrc {len(lrc)} bytes")
    run.check_audio(take["id"], actual.get("duration_sec"), notes)


def stage_custom_generate(run: Run, notes: list[str]) -> None:
    """Custom mode with an explicit plan and a fixed seed. Running it twice
    with the same seed must produce the same seed in both takes -- a cheap
    check that seeding is wired through rather than ignored."""
    plan = {
        "caption": "sparse ambient drone, tape hiss, no drums",
        "lyrics": "[Instrumental]",
        "instrumental": True,
        "bpm": 70,
        "keyscale": "A Minor",
        "timesignature": "4/4",
        "vocal_language": "en",
        "duration_sec": 20,
        "caption_rewrite": False,
        "sections": [],
        "negative": [],
        "query": "",
    }
    run.api.put(f"/api/projects/{run.project_id}/plan", plan)

    first = run.take(run.enqueue({"action": "generate", "seed": 4242})["take_id"])
    # Unlike simple mode, a human-authored plan is authoritative: bpm, key and
    # duration are all set, so use_cot_metas is off and the requested duration
    # has to come back.
    if first["seed"] != 4242:
        raise CheckFailed(f"explicit seed 4242 was not recorded (got {first['seed']})")
    if first["caption"] != plan["caption"]:
        raise CheckFailed(
            "caption_rewrite was false, but the caption changed -- the LM rewrote a caption the "
            "user locked (SPEC.md sec 7.2)"
        )
    run.takes["custom"] = first
    notes.append(f"seed {first['seed']} honored, caption preserved")
    run.check_audio(first["id"], 20, notes)


def stage_reproducible(run: Run, notes: list[str]) -> None:
    """The same seed and the same plan must produce the same audio.

    This is the only check that can catch a seed being *recorded* without being
    *used*. Lyre shipped exactly that bug: the adapter set
    `GenerationParams.seed` and `use_random_seed=False`, but upstream resolves
    the seed from `GenerationConfig.seeds` alone and drew a fresh random one
    when that was None -- so every take faithfully reported a seed that had had
    no effect on it, and "regenerate with this seed" quietly returned something
    different every time.

    Asserting on returned metadata cannot see that. Comparing the bytes can.
    """
    plan = {
        "caption": "sparse ambient drone, tape hiss, no drums",
        "lyrics": "[Instrumental]",
        "instrumental": True,
        "bpm": 70,
        "keyscale": "A Minor",
        "timesignature": "4/4",
        "vocal_language": "en",
        "duration_sec": 15,
        "caption_rewrite": False,
        "sections": [],
        "negative": [],
        "query": "",
    }
    run.api.put(f"/api/projects/{run.project_id}/plan", plan)

    digests = []
    for _ in range(2):
        take = run.take(run.enqueue({"action": "generate", "seed": 99991})["take_id"])
        if take["seed"] != 99991:
            raise CheckFailed(f"pinned seed 99991 was not recorded (got {take['seed']})")
        digests.append(hashlib.sha256(run.audio(take["id"])).hexdigest())

    if digests[0] != digests[1]:
        raise CheckFailed(
            "two generations with seed 99991 and an identical plan produced different audio. "
            "The seed is being recorded but not applied, so nothing in the studio is "
            "reproducible (SPEC.md sec 7.3)."
        )
    notes.append(f"two runs at seed 99991 are byte-identical ({digests[0][:16]})")


def stage_optional_profiles(run: Run, notes: list[str]) -> None:
    """Exercise both user-selectable non-default generation profiles.

    `iterate` is already proven by the preceding generation stages, while
    `studio_ops` has its own structural-editing stage. This closes the release
    guide's remaining hardware gap: 50-step `polish` and 4B `quality`, whose
    successful load on the 16 GB target also proves ACE-Step's CPU-offload API
    is available and wired through Lyre.
    """
    run.api.put(
        f"/api/projects/{run.project_id}/plan",
        {
            "caption": "warm chamber strings, intimate room, no percussion",
            "lyrics": "[Instrumental]",
            "instrumental": True,
            "bpm": 76,
            "keyscale": "D Minor",
            "timesignature": "4/4",
            "vocal_language": "en",
            "duration_sec": 15,
            "caption_rewrite": False,
            "sections": [],
            "negative": [],
            "query": "",
        },
    )
    for profile in ("polish", "quality"):
        job = run.enqueue(
            {"action": "generate", "dit_profile": profile, "seed": 6160},
            timeout=PROFILE_TIMEOUT_SEC,
        )
        take = run.take(job["take_id"])
        if take.get("dit_profile") != profile:
            raise CheckFailed(
                f"requested profile {profile!r}, but the take records {take.get('dit_profile')!r}"
            )
        run.check_audio(take["id"], 15, notes)
        notes.append(f"{profile} loaded and generated audible audio")


def _locked_plan(**fields: object) -> dict:
    """A plan whose given fields are the user's own (SPEC.md sec 16.3)."""
    origins = {name: "user" for name in fields if name in TRACKED_FIELDS}
    return {**fields, "field_origins": origins}


TRACKED_FIELDS = (
    "caption",
    "lyrics",
    "vocal_language",
    "bpm",
    "keyscale",
    "timesignature",
    "duration_sec",
)


def stage_creation_contract(run: Run, notes: list[str]) -> None:
    """SPEC.md sec 16.3 on real weights: an idea is planned, and the fields the
    user locked survive planning and reach the renderer."""
    run.api.put(
        f"/api/projects/{run.project_id}/plan",
        {
            "query": "a brisk folk tune on fiddle and guitar",
            "instrumental": True,
            "caption_rewrite": False,
            **_locked_plan(bpm=132, keyscale="E minor", timesignature="3/4", duration_sec=20),
        },
    )
    job = run.enqueue({"action": "generate", "creation_mode": "from_idea", "seed": 7311})
    take = run.take(job["take_id"])
    run.takes["contract"] = take
    provenance = take.get("provenance") or {}
    actual, origins = provenance.get("actual") or {}, provenance.get("actual_origins") or {}
    expected = {"bpm": 132, "keyscale": "E minor", "timesignature": "3/4", "duration_sec": 20}
    for name, value in expected.items():
        if actual.get(name) != value or origins.get(name) != "user":
            raise CheckFailed(
                f"locked {name}={value!r} came back as {actual.get(name)!r} "
                f"(origin {origins.get(name)!r}); the planner overrode an explicit field"
            )
    brief = provenance.get("brief") or {}
    if not (brief.get("planner") or {}).get("name"):
        raise CheckFailed("from_idea rendered without running the planner")
    if (brief.get("origins") or {}).get("caption") != "planner":
        raise CheckFailed("the planner did not write the caption for a from_idea render")
    notes.append(f"planner {brief['planner']['name']}; locks kept: {expected}")
    notes.append(f"caption {actual.get('caption', '')[:60]!r}")
    run.check_audio(take["id"], 20, notes)


def stage_supplied_lyrics(run: Run, notes: list[str]) -> None:
    """User lyrics with an idea: the planner writes the caption and metas
    around them, and the sung words are rendered exactly as written."""
    lyrics = "[Verse]\nlanterns on the water\nwe are walking home\n[Chorus]\nhome, home"
    run.api.put(
        f"/api/projects/{run.project_id}/plan",
        {
            "query": "a gentle harbour song",
            "instrumental": False,
            "vocal_language": "en",
            "caption_rewrite": False,
            **_locked_plan(lyrics=lyrics, duration_sec=30),
        },
    )
    take = run.take(run.enqueue({"action": "generate", "seed": 2468})["take_id"])
    provenance = take.get("provenance") or {}
    if take.get("lyrics") != lyrics:
        raise CheckFailed(f"supplied lyrics were changed: {take.get('lyrics')!r}")
    planner = ((provenance.get("brief") or {}).get("planner") or {}).get("name")
    if planner != "format_sample":
        raise CheckFailed(f"expected the format_sample planner around user lyrics, got {planner}")
    notes.append("lyrics rendered verbatim; caption and metas planned around them")
    run.check_audio(take["id"], 30, notes)


def stage_cancel(run: Run, notes: list[str]) -> None:
    """SPEC.md sec 15.5/16.5: a queued cancel never renders; a running cancel
    lets the current call finish and keeps no take. Prior takes stay."""
    before = {take["id"] for take in run.api.get(f"/api/projects/{run.project_id}/takes")}
    active_before = run.api.get(f"/api/projects/{run.project_id}")["project"]["active_take_id"]
    run.api.put(
        f"/api/projects/{run.project_id}/plan",
        {"caption": "cancel me", "instrumental": True, "duration_sec": 30, "query": ""},
    )
    first = run.api.post(f"/api/projects/{run.project_id}/jobs", {"action": "generate"})
    second = run.api.post(f"/api/projects/{run.project_id}/jobs", {"action": "generate"})
    run.api.post(f"/api/jobs/{second['id']}/cancel", {})
    deadline = time.monotonic() + JOB_TIMEOUT_SEC
    mid_render = True
    while time.monotonic() < deadline:
        job = run.api.get(f"/api/jobs/{first['id']}")
        if job["status"] == "running" and job.get("stage") == "rendering":
            break
        if job["status"] in ("done", "error", "cancelled"):
            if not run.allow_mock:
                raise CheckFailed(
                    f"the job finished ({job['status']}) before it could be cancelled"
                )
            # The mock renders instantly; only the queued cancel is checkable.
            mid_render = False
            if job.get("take_id"):
                before.add(job["take_id"])
            notes.append("mid-render cancel not observable on the mock backend")
            break
        time.sleep(0.5)
    if mid_render:
        run.api.post(f"/api/jobs/{first['id']}/cancel", {})
        running = run.wait_for_job(first["id"], allow_cancelled=True)
        if running["status"] != "cancelled":
            raise CheckFailed(f"the mid-render cancel left the job {running['status']}")
    queued = run.wait_for_job(second["id"], allow_cancelled=True)
    if queued["status"] != "cancelled":
        raise CheckFailed(f"the queued cancel left the job {queued['status']}")
    after = {take["id"] for take in run.api.get(f"/api/projects/{run.project_id}/takes")}
    if after != before:
        raise CheckFailed(f"a cancelled job left takes behind: {sorted(after - before)}")
    if run.api.get(f"/api/projects/{run.project_id}")["project"]["active_take_id"] != active_before:
        raise CheckFailed("cancelling changed the active take")
    notes.append("queued and mid-render cancels both ended cancelled with no take")


def stage_download_and_manifest(run: Run, notes: list[str]) -> None:
    """The kept take's full-resolution file, its provenance hash, and the
    export manifest all agree (SPEC.md sec 16.6)."""
    take = run.takes.get("contract") or run.takes.get("custom") or run.takes["simple"]
    run.api.post(f"/api/projects/{run.project_id}/active_take", {"take_id": take["id"]})
    take = run.take(take["id"])
    files = (take.get("provenance") or {}).get("files") or {}
    if "mix.wav" not in files:
        raise CheckFailed(f"the take recorded no mix.wav: {sorted(files)}")
    data = run.audio(take["id"])
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    if digest != files["mix.wav"]["sha256"]:
        raise CheckFailed("the downloaded audio does not match the take's recorded sha256")
    duration, _rms, rate = wav_stats(data)
    if not run.allow_mock and rate < 44100:
        raise CheckFailed(f"the download is {rate} Hz; expected the full-resolution archive")
    manifest = run.api.get(f"/v1/projects/{run.project_id}/export/manifest")
    mix = next((entry for entry in manifest["files"] if entry["role"] == "mix"), None)
    if mix is None or mix["sha256"] != digest:
        raise CheckFailed("the export manifest's mix does not match the kept take's audio")
    payload = run.api.get_bytes(manifest["export_url"])
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        inside = json.loads(archive.read("manifest.json"))
        if "sha256:" + hashlib.sha256(archive.read(mix["path"])).hexdigest() != digest:
            raise CheckFailed("the archived mix differs from the take's audio")
        if inside["take"]["id"] != take["id"]:
            raise CheckFailed("the archive's manifest names a different take")
    notes.append(
        f"{rate} Hz, {files['mix.wav']['channels']} ch, {duration:.1f}s; take, download, "
        "manifest, and archive agree"
    )


def stage_cover(run: Run, notes: list[str]) -> None:
    """Cover from an existing take. The result must be a NEW take whose
    parent_take_id points at the source -- takes are immutable (SPEC.md 7.3)."""
    source = run.takes.get("custom") or run.takes["simple"]
    take = run.take(
        run.enqueue(
            {"action": "cover", "source_take_id": source["id"], "audio_cover_strength": 0.6}
        )["take_id"]
    )
    if take["id"] == source["id"]:
        raise CheckFailed("cover overwrote its source take instead of creating a new one")
    if take["parent_take_id"] != source["id"]:
        raise CheckFailed(
            f"cover's parent_take_id is {take['parent_take_id']}, expected {source['id']}"
        )
    if take["task_type"] != "cover":
        raise CheckFailed(f"expected task_type cover, got {take['task_type']}")
    run.takes["cover"] = take
    notes.append(f"parent chain ok, seed {take['seed']}")
    run.check_audio(take["id"], None, notes)


def stage_repaint(run: Run, notes: list[str]) -> None:
    """Repaint a region. The recorded interval must match what was asked for,
    which is what the waveform drag-selection depends on."""
    source = run.takes.get("custom") or run.takes["simple"]
    take = run.take(
        run.enqueue(
            {
                "action": "repaint",
                "source_take_id": source["id"],
                "repainting_start": 4.0,
                "repainting_end": 12.0,
            }
        )["take_id"]
    )
    repaint = take.get("repaint") or {}
    if repaint.get("start") != 4.0 or repaint.get("end") != 12.0:
        raise CheckFailed(f"repaint interval was not recorded as asked: {repaint}")
    if take["parent_take_id"] != source["id"]:
        raise CheckFailed("repaint did not chain to its source take")
    run.takes["repaint"] = take
    notes.append(f"interval {repaint['start']}-{repaint['end']}s recorded")
    run.check_audio(take["id"], None, notes)


def stage_upload(run: Run, notes: list[str]) -> None:
    """Drag-drop ingest (SPEC.md sec 12 Phase 6): a local WAV becomes a
    cover source, path-jailed under the project."""
    result = run.api.upload(
        f"/api/projects/{run.project_id}/uploads", "ingest.wav", silent_wav(8.0)
    )
    upload_path = result["upload_path"]
    if not upload_path.startswith("uploads/"):
        raise CheckFailed(f"upload landed outside uploads/: {upload_path}")
    notes.append(f"stored at {upload_path}")
    on_disk = run.project_path()
    if on_disk is None:
        notes.append("skipped the on-disk check: --projects-dir not readable from here")
    elif not (on_disk / upload_path).exists():
        raise CheckFailed(f"upload was accepted but {on_disk / upload_path} does not exist")

    take = run.take(
        run.enqueue({"action": "cover", "upload_path": upload_path, "audio_cover_strength": 0.7})[
            "take_id"
        ]
    )
    if take["parent_take_id"] is not None:
        raise CheckFailed("a cover from an uploaded file has no parent take, but one was recorded")
    run.takes["upload_cover"] = take
    notes.append("cover from upload ok")
    run.check_audio(take["id"], None, notes)


def stage_studio_ops(run: Run, notes: list[str]) -> None:
    """extract / lego / complete on the base checkpoint.

    This is the stage no mocked test can stand in for: it forces the worker to
    unload the current DiT and load another (SPEC.md sec 4.3, one GPU
    occupant), which is where VRAM pressure and load ordering actually bite.
    The check watches `dit_loaded` flip to studio_ops and back.
    """
    source = run.takes.get("custom") or run.takes["simple"]
    before = run.loaded_profile()
    notes.append(f"loaded before swap: {before}")

    extract = run.take(
        run.enqueue(
            {
                "action": "extract",
                "source_take_id": source["id"],
                "dit_profile": "studio_ops",
                "track_name": "vocals",
            }
        )["take_id"]
    )
    after = run.loaded_profile()
    if after != "studio_ops":
        raise CheckFailed(
            f"after an extract job the worker reports dit_loaded={after!r}, expected "
            "'studio_ops'. The base-model swap did not happen, so the UI's 'loading base "
            "model' state is reporting something untrue."
        )
    if extract.get("track_name") != "vocals":
        raise CheckFailed(f"extract did not record track_name (got {extract.get('track_name')})")
    run.takes["extract"] = extract
    notes.append(f"swap to studio_ops confirmed; extract take {extract['id'][:8]}")
    run.check_audio(extract["id"], None, notes)

    lego = run.take(
        run.enqueue(
            {
                "action": "lego",
                "source_take_id": source["id"],
                "dit_profile": "studio_ops",
                "track_name": "drums",
            }
        )["take_id"]
    )
    run.takes["lego"] = lego
    run.check_audio(lego["id"], None, notes)

    complete = run.take(
        run.enqueue(
            {
                "action": "complete",
                "source_take_id": source["id"],
                "dit_profile": "studio_ops",
                "track_name": "strings",
            }
        )["take_id"]
    )
    run.takes["complete"] = complete
    run.check_audio(complete["id"], None, notes)
    notes.append("extract / lego / complete all produced audio")

    # And the swap must be reversible: an ordinary generate has to bring the
    # iterate checkpoint back, or every subsequent job runs on the wrong model.
    run.enqueue({"action": "generate", "dit_profile": "iterate", "seed": -1})
    back = run.loaded_profile()
    if back != "iterate":
        raise CheckFailed(
            f"after swapping back the worker reports dit_loaded={back!r}, expected 'iterate'. "
            "The swap is one-way, so studio_ops would silently serve every later job."
        )
    notes.append("swapped back to iterate")


def stage_studio_ops_guard(run: Run, notes: list[str]) -> None:
    """The server must refuse extract/lego/complete on a non-studio_ops profile
    rather than quietly running them on the wrong checkpoint (SPEC.md sec 8.1)."""
    source = run.takes.get("custom") or run.takes["simple"]
    try:
        run.api.post(
            f"/api/projects/{run.project_id}/jobs",
            {
                "action": "extract",
                "source_take_id": source["id"],
                "dit_profile": "iterate",
                "track_name": "vocals",
            },
        )
    except CheckFailed as exc:
        if "studio_ops" not in str(exc):
            raise CheckFailed(
                f"extract was rejected, but not for the expected reason: {exc}"
            ) from exc
        notes.append("extract on 'iterate' correctly rejected")
        return
    raise CheckFailed("extract was accepted on the 'iterate' profile; it must require studio_ops")


def stage_annotations_and_active(run: Run, notes: list[str]) -> None:
    """Favorites, notes, and the active take -- the metadata the library and
    export depend on, exercised against the real files on disk."""
    take = run.takes.get("custom") or run.takes["simple"]
    run.api.patch(
        f"/api/projects/{run.project_id}/takes/{take['id']}",
        {"favorite": True, "notes": "live-stack check"},
    )
    run.api.post(f"/api/projects/{run.project_id}/active_take", {"take_id": take["id"]})

    detail = run.api.get(f"/api/projects/{run.project_id}")
    stored = next(t for t in detail["takes"] if t["id"] == take["id"])
    if not stored["favorite"] or stored["notes"] != "live-stack check":
        raise CheckFailed("take annotations did not round-trip through meta.json")
    if detail["project"]["active_take_id"] != take["id"]:
        raise CheckFailed("active_take_id was not persisted")

    project_path = run.project_path()
    if project_path is None:
        notes.append("favorite/notes/active_take round-tripped through the API")
        notes.append("skipped the meta.json check: --projects-dir not readable from here")
        return
    meta_path = project_path / "takes" / take["id"] / "meta.json"
    if not meta_path.exists():
        raise CheckFailed(f"{meta_path} is missing; the API and the disk layout disagree")
    on_disk = json.loads(meta_path.read_text())
    if on_disk.get("notes") != "live-stack check":
        raise CheckFailed("the API reported the note but meta.json on disk does not carry it")
    notes.append("favorite/notes/active_take round-tripped to meta.json")


def stage_export(run: Run, notes: list[str]) -> None:
    """The export zip is what a user drops into a DAW, so its contents are a
    contract (SPEC.md sec 9.2)."""
    payload = run.api.get_bytes(f"/api/projects/{run.project_id}/export?include_stems=true")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        bad = archive.testzip()
        if bad is not None:
            raise CheckFailed(f"the export archive is corrupt at member {bad}")
        for required in ("project.json", "plan.json"):
            if required not in names:
                raise CheckFailed(f"export is missing {required}; got {names}")
        if not any(n.startswith("mix.") for n in names):
            raise CheckFailed(f"export has no active mix; got {names}")
        for name in names:
            if name.startswith("/") or ".." in Path(name).parts:
                raise CheckFailed(f"export member escapes the archive root: {name!r}")
        mix = next(n for n in names if n.startswith("mix."))
        if mix.endswith(".wav") and not run.allow_mock:
            _duration, rms, _rate = wav_stats(archive.read(mix))
            if rms == 0.0:
                raise CheckFailed("the exported mix is silent")
    notes.append(f"{len(payload) / 1e6:.1f} MB, {len(names)} members: {', '.join(sorted(names))}")


def stage_path_jail(run: Run, notes: list[str]) -> None:
    """The jail is enforced against the running server, not just in unit tests
    (SPEC.md sec 11)."""
    for bad_path in ("../../../etc/passwd", "/etc/passwd", "uploads/../../escape.wav"):
        try:
            run.api.post(
                f"/api/projects/{run.project_id}/jobs",
                {"action": "cover", "upload_path": bad_path},
            )
        except CheckFailed:
            continue
        raise CheckFailed(f"upload_path {bad_path!r} was accepted; the path jail is not holding")
    notes.append("traversal attempts rejected")


def stage_one_shot_song(run: Run, notes: list[str]) -> None:
    """SPEC.md sec 15 phase 9: `POST /v1/songs` is a generation entry point.

    One instrumental of about 10 seconds. The handler must queue a job (202
    and `Location`), the worker must persist a filled plan on that new
    project, and the mix fetched from the job's artifact URL must be audible.
    This project is separate from the studio project the other stages share,
    and it is deleted when the stage passes.
    """
    prompt = "soft piano in an empty room, no vocals"
    status, headers, queued = run.api.post_detailed(
        "/v1/songs",
        {
            "prompt": prompt,
            "instrumental": True,
            "duration_sec": 10,
            "seed": -1,
            "title": "Live one-shot",
        },
    )
    if status != 202:
        raise CheckFailed(f"POST /v1/songs returned HTTP {status}, expected 202")
    location = headers.get("location")
    if location != f"/v1/jobs/{queued['id']}":
        raise CheckFailed(f"Location was {location!r}, expected /v1/jobs/{queued['id']}")
    if queued.get("action") != "generate":
        raise CheckFailed(f"one-shot job action was {queued.get('action')!r}, expected generate")
    project_id = queued["project_id"]
    notes.append(f"queued {queued['id'][:8]} on {project_id[:8]}")

    deadline = time.monotonic() + JOB_TIMEOUT_SEC
    job = queued
    while time.monotonic() < deadline:
        job = run.api.get(f"/v1/jobs/{queued['id']}")
        if job["status"] in ("done", "error", "cancelled"):
            break
        time.sleep(POLL_INTERVAL_SEC)
    else:
        raise CheckFailed(
            f"POST /v1/songs job {queued['id']} still {job['status']} after "
            f"{JOB_TIMEOUT_SEC / 60:.0f} min (project {project_id} kept)"
        )
    if job["status"] != "done":
        raise CheckFailed(
            f"one-shot song finished as {job['status']}: {job.get('error')} "
            f"(project {project_id} kept)"
        )

    detail = run.api.get(f"/v1/projects/{project_id}")
    plan = detail["plan"]
    if plan.get("query") != prompt:
        raise CheckFailed(f"the song plan query was {plan.get('query')!r}")
    if not (plan.get("caption") or "").strip():
        raise CheckFailed(
            "the one-shot song did not persist a filled caption. Simple mode should write the "
            "LM's plan back onto the project (SPEC.md sec 15.4)."
        )
    if not plan.get("instrumental"):
        raise CheckFailed("the one-shot song dropped instrumental: true")
    for meta_field in ("bpm", "keyscale"):
        if not plan.get(meta_field):
            raise CheckFailed(
                f"the one-shot song left {meta_field} unfilled; the LM is supposed to set it"
            )
    notes.append(f"filled caption {plan['caption'][:60]!r}")
    notes.append(f"lyrics {(plan.get('lyrics') or '')[:40]!r}")

    takes = run.api.get(f"/v1/projects/{project_id}/takes")["data"]
    take = next((item for item in takes if item["id"] == job["take_id"]), None)
    if take is None:
        raise CheckFailed(f"take {job['take_id']} is missing after the song job finished")
    plan_duration = plan.get("duration_sec")
    take_duration = ((take.get("provenance") or {}).get("actual") or {}).get("duration_sec")
    if not run.allow_mock and plan_duration != take_duration:
        raise CheckFailed(f"plan.json says {plan_duration} but the take rendered {take_duration}")

    wavs = [url for url in job.get("artifacts") or [] if str(url).endswith("/mix.wav")]
    if not wavs:
        raise CheckFailed("the finished song job listed no mix.wav artifact")
    data = run.api.get_bytes(wavs[0])
    duration, rms, rate = wav_stats(data)
    notes.append(f"{len(data) / 1e6:.1f} MB, {duration:.1f}s, {rate} Hz, rms {rms:.4f}")
    looks_mocked = rate == MOCK_SAMPLE_RATE and duration <= MOCK_MAX_DURATION_SEC
    if looks_mocked and not run.allow_mock:
        raise CheckFailed(
            "the one-shot take is the mock worker's silent WAV. Restart the worker without "
            "LYRE_WORKER=mock, or pass --allow-mock to check this script itself."
        )
    if run.allow_mock:
        notes.append("audio assertions skipped (--allow-mock)")
    else:
        if not math.isfinite(rms) or rms < MIN_RMS:
            raise CheckFailed(f"one-shot take is silent (rms {rms:.5f})")
        expected = take.get("duration_sec")
        numeric = isinstance(expected, (int, float)) and not isinstance(expected, bool)
        if numeric and abs(duration - float(expected)) > DURATION_TOLERANCE_SEC:
            raise CheckFailed(f"one-shot audio is {duration:.1f}s but the take says {expected}s")
        notes.append("audible audio from the artifact URL")

    run.api.delete(f"/v1/projects/{project_id}")
    notes.append("song project deleted")


def stage_lora(run: Run, notes: list[str]) -> None:
    """Train a style pack from this project's takes and generate with it.

    Opt-in: SPEC.md sec 4.4 sizes training at roughly an hour on a 3090-class
    GPU, and it holds the GPU exclusively for that whole time.
    """
    # Top up rather than refusing: this stage has to work when it is selected
    # on its own, and eight short instrumentals cost far less than a confusing
    # "run the other stages first".
    needed = 8
    playable = [
        take["id"]
        for take in run.api.get(f"/api/projects/{run.project_id}/takes")
        if not take.get("error")
    ]
    if len(playable) < needed:
        short_plan = {
            "caption": "short piano motif, dry room",
            "lyrics": "[Instrumental]",
            "instrumental": True,
            "bpm": 90,
            "keyscale": "C Major",
            "timesignature": "4/4",
            "vocal_language": "en",
            "duration_sec": 10,
            "caption_rewrite": False,
            "sections": [],
            "negative": [],
            "query": "",
        }
        run.api.put(f"/api/projects/{run.project_id}/plan", short_plan)
        notes.append(f"generating {needed - len(playable)} more takes to reach the minimum of 8")
        while len(playable) < needed:
            playable.append(run.enqueue({"action": "generate", "seed": -1})["take_id"])
    started = time.monotonic()
    job = run.enqueue(
        {"action": "train_lora", "name": "live-stack pack", "source_take_ids": playable[:8]}
    )
    lora_id = job.get("lora_id")
    if not lora_id:
        raise CheckFailed("training finished without recording a lora_id")
    notes.append(f"trained in {(time.monotonic() - started) / 60:.1f} min")

    packs = run.api.get(f"/api/projects/{run.project_id}/loras")
    pack = next((p for p in packs if p["id"] == lora_id), None)
    if pack is None:
        raise CheckFailed(f"lora {lora_id} is not in the project's pack list")
    if pack.get("error"):
        raise CheckFailed(f"the trained pack records an error: {pack['error']}")

    # On a 16 GB card the base model plus adapter can leave too little VRAM
    # for VAE decode, so ACE-Step correctly falls back to CPU. That final
    # decode can exceed the ordinary generation timeout and is still part of
    # this deliberately long-running LoRA gate.
    take = run.take(
        run.enqueue(
            {"action": "generate", "lora_id": lora_id, "seed": -1},
            timeout=LORA_TRAIN_TIMEOUT_SEC,
        )["take_id"]
    )
    if take.get("lora_id") != lora_id:
        raise CheckFailed("the generated take does not record the style pack that was applied")
    run.check_audio(take["id"], None, notes)
    notes.append(f"generated with pack {lora_id[:8]} applied")


# --------------------------------------------------------------------------
# Driver

STAGES: list[tuple[str, str, object]] = [
    ("preflight", "server up, worker reported in, GPU visible", stage_preflight),
    ("generate", "simple mode: LM fills and persists the plan", stage_simple_generate),
    (
        "custom",
        "custom mode: explicit plan, fixed seed, caption not rewritten",
        stage_custom_generate,
    ),
    (
        "reproducible",
        "the same seed and plan produce byte-identical audio",
        stage_reproducible,
    ),
    (
        "profiles",
        "polish and CPU-offloaded quality generate on target hardware",
        stage_optional_profiles,
    ),
    ("cover", "cover creates a new take chained to its source", stage_cover),
    ("repaint", "repaint records the requested region", stage_repaint),
    ("upload", "drag-drop ingest becomes a cover source", stage_upload),
    ("studio-ops", "extract / lego / complete swap the base checkpoint and back", stage_studio_ops),
    ("guard", "extract is refused on a non-studio_ops profile", stage_studio_ops_guard),
    ("annotations", "favorite / notes / active take reach meta.json", stage_annotations_and_active),
    ("export", "export zip contents and member safety", stage_export),
    ("jail", "path traversal is rejected by the running server", stage_path_jail),
    (
        "song",
        "one-shot POST /v1/songs instrumental, filled plan, audible audio",
        stage_one_shot_song,
    ),
    ("lora", "train a style pack and generate with it (~1 hour)", stage_lora),
]
# SPEC.md sec 16.8: the completion gate stages, run right after the custom
# generate so they can reuse its project.
_COMPLETION_STAGES = [
    ("contract", "from_idea keeps locked BPM, key, meter, duration", stage_creation_contract),
    ("lyrics", "supplied lyrics rendered verbatim around a planned brief", stage_supplied_lyrics),
    ("cancel", "queued and mid-render cancels keep no take", stage_cancel),
    (
        "download",
        "full-res download, provenance, manifest, and ZIP agree",
        stage_download_and_manifest,
    ),
]
_AT = next(i for i, (name, _, _) in enumerate(STAGES) if name == "custom") + 1
STAGES[_AT:_AT] = _COMPLETION_STAGES
DEFAULT_STAGES = [name for name, _, _ in STAGES if name != "lora"]


# SPEC.md sec 16.8 benchmark: the same inputs on the same machine, with
# profile changes placed so that model swaps are measured separately from
# warm repeats. Each case is (label, profile, plan). Every plan locks its
# duration so cases are comparable; the first case also runs the planner.
BENCHMARK_DURATION_SEC = 30
BENCHMARK_CASES: list[tuple[str, str, dict]] = [
    (
        "idea-song",
        "iterate",
        {
            "query": "a hopeful folk song about leaving home at dawn",
            "instrumental": False,
            "vocal_language": "en",
            "caption_rewrite": False,
            **_locked_plan(duration_sec=BENCHMARK_DURATION_SEC),
        },
    ),
    (
        "brief-instrumental",
        "iterate",
        {
            "query": "",
            "instrumental": True,
            "caption_rewrite": False,
            **_locked_plan(
                caption="ambient exploration music, evolving pads, sparse plucks, calm",
                bpm=70,
                keyscale="D minor",
                duration_sec=BENCHMARK_DURATION_SEC,
            ),
        },
    ),
]
# (case label, profile, repeats). The first iterate run after the worker's
# startup preload is warm for the DiT but cold for planning caches.
BENCHMARK_PLAN: list[tuple[str, str, int]] = [
    ("idea-song", "iterate", 2),
    ("brief-instrumental", "iterate", 2),
    ("brief-instrumental", "polish", 2),
    ("brief-instrumental", "iterate", 1),
    ("brief-instrumental", "quality", 2),
    ("brief-instrumental", "iterate", 1),
]


def _seconds_between(start: str | None, end: str | None) -> float | None:
    from datetime import datetime

    if not start or not end:
        return None
    return round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(), 3)


def _job_metrics(take: dict, observed_done: float, fetched: float, data: bytes) -> dict:
    provenance = take.get("provenance") or {}
    stamps = provenance.get("timestamps") or {}
    stages = stamps.get("stages") or {}
    runtime = provenance.get("runtime") or {}
    after_load = stages.get("planning") or stages.get("rendering")
    after_planning = stages.get("rendering")
    duration, _rms, rate = wav_stats(data)
    return {
        "queue_wait_sec": _seconds_between(stamps.get("submitted_at"), stamps.get("started_at")),
        "model_load_sec": _seconds_between(stages.get("loading_model"), after_load),
        "planning_sec": _seconds_between(stages.get("planning"), after_planning)
        if stages.get("planning")
        else None,
        "render_and_decode_sec": _seconds_between(
            stages.get("rendering"), stages.get("writing_take")
        ),
        "write_take_sec": _seconds_between(stages.get("writing_take"), stamps.get("committed_at")),
        "submit_to_commit_sec": _seconds_between(
            stamps.get("submitted_at"), stamps.get("committed_at")
        ),
        "done_to_audio_fetched_sec": round(fetched - observed_done, 3),
        "cuda_peak_allocated_gb": _gb(runtime.get("cuda_peak_allocated_bytes")),
        "cuda_peak_reserved_gb": _gb(runtime.get("cuda_peak_reserved_bytes")),
        "worker_peak_rss_gb": _gb(runtime.get("worker_peak_rss_bytes")),
        "output_sec": round(duration, 2),
        "sample_rate": rate,
        "bytes": len(data),
        "device": runtime.get("device"),
        "torch": runtime.get("torch_version"),
        "cuda": runtime.get("cuda_version"),
    }


def _gb(value: object) -> float | None:
    return round(float(value) / 1024**3, 2) if isinstance(value, (int, float)) else None


def run_benchmark(api: Api, out_dir: Path, allow_mock: bool) -> int:
    """Run BENCHMARK_PLAN once and write a JSON and a Markdown report."""
    project = api.post("/api/projects", {"title": f"Benchmark {time.strftime('%Y-%m-%d %H:%M')}"})
    run = Run(api, project["id"], None, allow_mock=allow_mock)
    cases = {label: (profile, plan) for label, profile, plan in BENCHMARK_CASES}
    rows: list[dict] = []
    previous_profile = api.get("/api/health").get("dit_loaded")
    for label, profile, repeats in BENCHMARK_PLAN:
        _default_profile, plan = cases[label]
        for repeat in range(repeats):
            api.put(f"/api/projects/{run.project_id}/plan", plan)
            body = {"action": "generate", "dit_profile": profile, "seed": 1000 + len(rows)}
            if plan.get("query"):
                body["creation_mode"] = "from_idea"
            started = time.monotonic()
            job = run.enqueue(body, timeout=PROFILE_TIMEOUT_SEC)
            observed_done = time.monotonic()
            take = run.take(job["take_id"])
            data = run.audio(take["id"])
            fetched = time.monotonic()
            row = {
                "case": label,
                "profile": profile,
                "repeat": repeat + 1,
                "swap": previous_profile != profile,
                "client_wall_sec": round(observed_done - started, 2),
                **_job_metrics(take, observed_done, fetched, data),
            }
            rows.append(row)
            previous_profile = profile
            print(
                f"  {label:<20} {profile:<8} #{repeat + 1} swap={row['swap']!s:<5} "
                f"load {row['model_load_sec']}s render {row['render_and_decode_sec']}s "
                f"write {row['write_take_sec']}s peak {row['cuda_peak_reserved_gb']} GB",
                flush=True,
            )
    health = api.get("/api/health")
    report = {
        "schema": "lyre.benchmark/1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "worker": health.get("gpu"),
        "project_id": run.project_id,
        "duration_sec": BENCHMARK_DURATION_SEC,
        "rows": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out_dir / f"benchmark-{stamp}.json").write_text(json.dumps(report, indent=2))
    columns = (
        "case",
        "profile",
        "repeat",
        "swap",
        "queue_wait_sec",
        "model_load_sec",
        "planning_sec",
        "render_and_decode_sec",
        "write_take_sec",
        "submit_to_commit_sec",
        "done_to_audio_fetched_sec",
        "cuda_peak_reserved_gb",
        "worker_peak_rss_gb",
        "output_sec",
        "sample_rate",
    )
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(name, "")) for name in columns) + " |")
    (out_dir / f"benchmark-{stamp}.md").write_text("\n".join(lines) + "\n")
    print(f"\n  wrote {out_dir}/benchmark-{stamp}.json and .md (project {run.project_id} kept)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="End-to-end check against a running Lyre server, worker, and GPU.",
        epilog="Start `./scripts/lyre server` and `./scripts/lyre worker` first.",
    )
    parser.add_argument(
        "--base-url",
        default=f"http://127.0.0.1:{os.environ.get('LYRE_PORT', '8421')}",
        help="the running server (default: 127.0.0.1 on $LYRE_PORT, else 8421)",
    )
    parser.add_argument(
        "--projects-dir",
        default=os.environ.get("LYRE_PROJECTS_DIR") or str(REPO_ROOT / "projects"),
        help=(
            "where the server stores projects, for the on-disk checks. Those are skipped "
            "with a note when it is not readable from here, e.g. a server on another machine."
        ),
    )
    parser.add_argument(
        "--allow-mock",
        action="store_true",
        help=(
            "run even when the worker is the mocked backend. Only useful for checking this "
            "script itself: the mock writes silent half-second WAVs, so every audio "
            "assertion is meaningless against it."
        ),
    )
    parser.add_argument(
        "--stages",
        default=",".join(DEFAULT_STAGES),
        help="comma-separated stage names (default: everything except lora)",
    )
    parser.add_argument(
        "--include-lora",
        action="store_true",
        help="also train a style pack and generate with it; adds roughly an hour",
    )
    parser.add_argument("--list", action="store_true", help="list the stages and exit")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help=(
            "instead of the stages, run the benchmark matrix (SPEC.md sec 16.8) and write "
            "a report under output/benchmarks/"
        ),
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="keep the project afterwards so its takes can be listened to",
    )
    args = parser.parse_args()

    if args.list:
        width = max(len(name) for name, _, _ in STAGES)
        for name, detail, _ in STAGES:
            default = "" if name in DEFAULT_STAGES else "   (opt-in)"
            print(f"  {name.ljust(width)}  {detail}{default}")
        return 0

    selected = [s.strip() for s in args.stages.split(",") if s.strip()]
    if args.include_lora and "lora" not in selected:
        selected.append("lora")
    unknown = [s for s in selected if s not in {name for name, _, _ in STAGES}]
    if unknown:
        print(f"unknown stage(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    projects_dir = Path(args.projects_dir)
    api = Api(args.base_url)
    if args.benchmark:
        print(f"Benchmark against {args.base_url}\n")
        return run_benchmark(api, REPO_ROOT / "output" / "benchmarks", args.allow_mock)
    print(f"Live stack check against {args.base_url}")
    print(f"Stages: {', '.join(selected)}\n")

    try:
        project = api.post(
            "/api/projects", {"title": f"Live stack check {time.strftime('%Y-%m-%d %H:%M')}"}
        )
    except CheckFailed as exc:
        print(f"FAILED before starting: {exc}", file=sys.stderr)
        return 2
    run = Run(
        api,
        project["id"],
        projects_dir if projects_dir.is_dir() else None,
        allow_mock=args.allow_mock,
    )
    print(f"Project {project['id']}\n")

    results: list[Stage] = []
    failed = False
    for name, detail, fn in STAGES:
        stage = Stage(name=name, detail=detail)
        if name not in selected:
            stage.skipped = True
            results.append(stage)
            continue
        if failed:
            # Later stages reuse earlier takes; running them after a failure
            # produces confusing cascades rather than more information.
            stage.skipped = True
            stage.notes.append("skipped after an earlier failure")
            results.append(stage)
            continue

        print(f"[{name}] {detail}")
        started = time.monotonic()
        try:
            fn(run, stage.notes)  # type: ignore[operator]
            stage.ok = True
        except CheckFailed as exc:
            stage.error = str(exc)
            failed = True
        except Exception as exc:
            # Report cleanly: this is a hands-on-the-machine script, and a raw
            # traceback buries which stage failed.
            stage.error = f"unexpected {type(exc).__name__}: {exc}"
            failed = True
        stage.seconds = time.monotonic() - started
        for note in stage.notes:
            print(f"      {note}")
        print(f"      {'PASS' if stage.ok else 'FAIL'} in {stage.seconds:.1f}s")
        if stage.error:
            print(f"      {stage.error}")
        print()
        results.append(stage)

    print("=" * 72)
    width = max(len(s.name) for s in results)
    for stage in results:
        mark = "skip" if stage.skipped else ("PASS" if stage.ok else "FAIL")
        timing = "" if stage.skipped else f"  {stage.seconds:6.1f}s"
        print(f"  {mark:>4}  {stage.name.ljust(width)}{timing}")
    total = sum(s.seconds for s in results)
    ran = [s for s in results if not s.skipped]
    print(f"\n  {sum(1 for s in ran if s.ok)}/{len(ran)} stages passed in {total / 60:.1f} min")

    if args.keep or failed:
        location = run.project_path() or f"project {run.project_id} (see ./scripts/lyre paths)"
        print(f"\n  Project kept for inspection: {location}")
        if failed:
            print("  (kept because a stage failed -- its takes are on disk to listen to)")
    else:
        api.delete(f"/api/projects/{run.project_id}")
        print("\n  Project deleted. Pass --keep to listen to the takes.")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
