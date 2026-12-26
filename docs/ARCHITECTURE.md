# Architecture

```
Browser (127.0.0.1:8421)
        |
        v
   web/          Vite + React + TypeScript SPA
        |        dev: Vite proxies /api -> FastAPI
        |        prod: FastAPI serves web/dist directly
        v
   server/       FastAPI. HTTP, project files, job rows.
        |        Never imports acestep. Never touches CUDA.
        |
        |  SQLite (projects/lyre.db)
        |  queued -> running -> done | error | cancelled
        v
   worker/       Separate OS process. Loads ACE-Step and CUDA.
                 Runs one job at a time under a GPU lease.
                 |
                 v
            projects/<id>/   project.json, plan.json, takes/, loras/
```

## Why three processes

The split keeps the studio responsive and crash-safe (SPEC.md section 5).

**The server never imports `acestep` or `torch`.** A generation can take
minutes and a native CUDA crash can take the whole process down. Keeping that
in a separate OS process means a GPU failure fails the *job* while the server
stays up and the UI reports the error. `server/jobs/worker_registry.py` is the only
module that can reach a worker backend, and it only does so from worker-side
code paths.

**They communicate through SQLite.** The queue is the IPC. The server inserts
`queued` rows and never runs anything; the worker claims,
executes, and updates them. This means either side can restart independently
without the other noticing, and a crashed worker leaves recoverable state on
disk rather than in memory.

**A claimed job carries a heartbeat lease.** `run_claimed_job` touches
`heartbeat_at` while it works. If the worker dies mid-job the heartbeat stops,
and the next `reclaim_stale_jobs` requeues the job. Past `MAX_ATTEMPTS`, it
marks it `error` rather than leaving it `running` forever.

**One GPU occupant.** A separate `worker_lease` row means two worker processes
cannot both load models. The worker publishes its readiness, loaded profile,
and per-profile capability into SQLite so `/api/health` can report real state
without the server ever asking CUDA anything.

## Package layout

| Path | Role |
|---|---|
| `server/app.py` | Route definitions and exception-to-HTTP mapping. Thin. |
| `server/config.py` | Paths and bind settings from `LYRE_*`. |
| `server/storage/` | Project/plan/take persistence and the path jail. |
| `server/jobs/` | The queue: schema, validation, enqueue/claim, execution, deletion. |
| `worker/run_worker.py` | The process entry point. Owns the lease and the poll loop. |
| `worker/acestep_worker/` | The real ACE-Step adapter. |
| `worker/mock_worker.py` | GPU-free stand-in. Writes silent WAVs. |
| `worker/remote_backend.py` | `LYRE_WORKER=remote`: renders on a Remote GPU host. |
| `worker/remote_host/` | The Remote GPU host itself; runs on the GPU machine, not here. |
| `server/remote_gpu/` | Remote GPU connection, HTTP client, and provisioners. |
| `web/src/` | The SPA. |

`server/storage`, `server/jobs`, and `worker/acestep_worker` are packages whose
`__init__.py` re-exports the module surface, so callers use `storage.<name>` as
if each were still one module. See the note in
[CONTRIBUTING.md](../CONTRIBUTING.md) about patching these in tests.

## The optional Remote GPU

With `LYRE_WORKER=remote`, the worker process stays exactly where it is: it
still claims jobs, holds the lease, heartbeats, and writes takes. Only the
render moves. `worker/remote_backend.py` sends the job to a host
(`worker/remote_host`, which wraps the same `acestep_worker`), polls until it is
done, downloads the audio, and acknowledges it. The connection is read fresh
before every job, and readiness on every heartbeat, so a GPU can be started or
replaced while both processes keep running.

The server's only part is status and control: it joins the provisioner's view
(does the pod exist?) with the host's `/health` (can ACE-Step take work?), and
starts or stops a rental when the user asks. It still never imports ACE-Step.
See [remote-gpu.md](remote-gpu.md).

## Data on disk

JSON is the source of truth for metadata; audio and weights are never in git.

```
projects/<project_id>/
  project.json          id, title, timestamps, dit_profile, active_take_id, favorite
  plan.json             caption, lyrics, metas, sections[], creation_mode,
                        field_origins, revision, brief
  takes/<take_id>/
    mix.wav             the archive copy
    mix.mp3             the playback copy
    meta.json           seed, task_type, parent_take_id, score, error, notes,
                        job_id, provenance (requested, brief, actual, files)
    lyrics.lrc          when ACE-Step supplied timestamps
  uploads/              drag-dropped source audio
  loras/<lora_id>/      trained style packs
projects/.staging/<project_id>/<take_id>/
                        a render in progress, never listed as a take
```

**What renders is frozen at enqueue.** A generate-shaped job stores its
creation input and submission record in the queue row
(`server/generation/brief.py` decides precedence for every surface). Before
the first DiT call the worker freezes the resolved brief and concrete seed in
the row, fenced by the claim's attempt token, so an automatic retry renders
exactly that (SPEC.md section 16.4).

**Commits are staged.** The worker renders into `projects/.staging/` with no
project lock held, so plan edits never wait for inference. It then takes the
project lock and one SQLite transaction, checks that its attempt still owns
the job, that the job was not cancelled, and that the project still exists,
renames the staged directory into `takes/`, and marks the job done. A take
already committed for the same job wins, so a crash cannot publish two
(SPEC.md section 16.5).

**Takes are immutable.** Cover, repaint, extract, lego, and complete all create
a *new* take with `parent_take_id` pointing at the source. Nothing overwrites
`mix.wav` in place, which is what makes the history walkable and A/B compare
meaningful. The only mutable fields on a take are the user's own annotations
(`favorite`, `notes`).

**Every metadata write is locked.** Both processes read-modify-write the same
`project.json` and `plan.json`, so all mutations go through a cross-process
lock file (`server/storage/locks.py`) and land via atomic
temp-file-plus-`os.replace`. A reader never sees a partial file.

## Where the constraints are enforced

- **Path jail:** `server/storage/paths.py`. Nothing outside `projects/` or
  `output/` is writable.
- **Loopback bind by default:** `server/config.py` keeps the constant
  `127.0.0.1`. `tests/test_spec_lock.py` fails the build on a public bind
  literal. `LYRE_BIND` is opt-in (SPEC.md section 15.2). Auth off serves the
  studio, `/api`, `/v1`, and `/mcp`. Auth on serves `/v1` and `/mcp` only.
  Agents and the studio share one queue.
- **No other engines:** `tests/test_spec_lock.py` scans this project's source for
  forbidden imports and vendor names.
- **No GPU in tests:** the default backend under `pytest` is
  `worker/mock_worker.py`, and nothing imports `acestep` or `torch` at module
  scope, so CI installs neither.
- **One GPU occupant:** `worker/run_worker.py` holds both an OS-level file
  lock and the SQLite lease before initializing anything, covered by
  `tests/test_worker_singleton.py`.
