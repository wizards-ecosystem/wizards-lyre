# Troubleshooting

Start with the readiness check; it catches missing tools, an incomplete local
install, an unbuilt UI, absent model profiles, GPU visibility, and FFmpeg:

```bash
./scripts/lyre doctor
```

For setup and disk requirements, see [Installation](INSTALLATION.md).

## Jobs sit at `queued` and never run

The server only *enqueues* jobs; a separate worker process runs them
(see [ARCHITECTURE.md](ARCHITECTURE.md)). Almost always, the worker is not
running.

```bash
curl -s http://127.0.0.1:8421/api/health
```

- `"worker backend: acestep (not reported yet -- is worker.run_worker running?)"`:
  no worker has ever checked in. Start one: `./scripts/lyre worker`.
- `"unavailable: worker heartbeat stale since ..."`: a worker ran and then
  died or hung. Check its terminal for a traceback and restart it.
- `"unavailable: ..."` with an ACE-Step message: the worker started but could
  not load models. See the next section.

Jobs left `running` by a crashed worker are requeued automatically when a
worker next starts, and marked `error` after three attempts rather than
retrying forever.

## A job says "Needs confirmation"

It was queued before the upgrade to the completion release and has no
snapshot of what to render. Lyre will not guess from the current plan. Choose
**Retry** in the job strip to resubmit it from the plan as it is now (a new
job), or **Cancel**. Agents use `POST /v1/jobs/{id}/retry`. See
[COMPLETION_MIGRATION.md](COMPLETION_MIGRATION.md).

## Generate is disabled with "Instrumental and lyrics conflict"

Instrumental asks for no vocals, but the plan has lyrics. Lyre does not
delete words for you: choose **Clear lyrics** or **Keep vocals**.

## A request is refused before anything renders

Lyre rejects values ACE-Step does not support before it uses the GPU, and
the error names the field: BPM 30-300, duration 10-600 seconds, a key such as
`C major` or `F#m`, a meter of `2`, `3`, `4`, `6`, `2/4`, `3/4`, `4/4`, or
`6/8`, and an ACE-Step language code. It also refuses when less than 512 MB is
free under `projects/`.

## The plan says "Changed elsewhere"

Another tab, an agent, or a finished planned render saved the plan after
this page last read it. Your edit is still on screen and in the browser's
local draft. **Replace saved plan with my draft** writes it over the newer
plan; **Discard my draft and load saved plan** drops it, and only once the
saved plan has loaded.

## "Save failed, retrying"

The server did not answer the last plan save. The text stays on screen and in
the local draft, and the save is retried on its own; **Retry now** sends it
immediately. A save the server *rejected* says "Save failed" and is not
retried automatically, because it would fail the same way.

## Cancelling did not stop the GPU right away

ACE-Step cannot interrupt a render in progress. A cancel stops a queued job
at once; a running job finishes its current pass, its output is discarded,
and no take is kept. The job strip says "Cancelling" until then.

## The worker will not start

**`WorkerUnavailable: ACE-Step is not installed`:** run
`./scripts/lyre install` (or `bootstrap`). The launcher installs ACE-Step into
the same `.venv` used by the server.

**Weights are missing:** run `./scripts/lyre models`. It is resumable; re-run
it after an interrupted download. If you only need default Generate, Cover,
and Repaint, `./scripts/lyre models-core` is the smaller download.
`./scripts/lyre paths` shows where the files land.

**`LYRE_CHECKPOINTS_DIR ... must be a directory named 'checkpoints'`:** upstream
ACE-Step resolves weights as
`<project_root>/checkpoints/<name>`, so a directory named anything else can
never satisfy that convention. The worker reports the mismatch. Rename the
directory or leave the default.

**No GPU at all?** You do not need one to work on the UI or API:

```bash
LYRE_WORKER=mock ./scripts/lyre worker
```

It writes silent WAVs, never imports CUDA, and exercises the same job contract.

## Out of memory during generation

One DiT plus one LM run at a time, but the profiles differ a
lot in appetite (see [CONFIGURATION.md](CONFIGURATION.md)):

- `quality` (XL, 4B) needs CPU offload on a 16 GB card. If the worker reports
  it cannot load XL with offload, the server rejects `quality` jobs up front.
  The worker unloads the previous DiT, parks the 1.7B LM on CPU, and passes
  both `offload_to_cpu` and `offload_dit_to_cpu` so VAE decode stays on the
  GPU. A generate that still does not finish is marked `error` after
  `LYRE_JOB_TIMEOUT_SEC` (default 20 minutes) and the worker process exits;
  start it again for anything left queued.
- `polish` and `studio_ops` run 50 steps and are much slower than `iterate`'s 8.
- LoRA training targets the base checkpoint and is the app's heaviest task.
  SPEC.md sizes it at "3090-class" (24 GB).

Drop to `iterate` and confirm generation works at all before chasing a
configuration problem.

## Style-pack training fails with "labeled 0/8 staged source files"

FFmpeg is missing. ACE-Step's dataset builder decodes training audio through
torchcodec, which loads FFmpeg's shared libraries at import; the worker log
will show something like `libavutil.so.56: cannot open shared object file`.

```bash
sudo apt install ffmpeg      # or your platform's equivalent
```

Missing system FFmpeg stops style-pack LoRA training. Generation still writes
`mix.wav` (it falls back to soundfile). The playback `mix.mp3` uses `ffmpeg`
on `PATH` first. That system binary takes precedence. When it is absent, the
worker uses `imageio_ffmpeg.get_ffmpeg_exe()` from the declared
`imageio-ffmpeg` dependency (installed with the worker, including a CUDA
venv that has no system ffmpeg). If neither binary is available the take
still succeeds and the job's artifact list omits `mix.mp3`. A machine can
therefore generate takes while the training dataset builder labels zero
files. If the count is zero, install system FFmpeg before investigating the
takes. The bundled `imageio-ffmpeg` executable does not provide the shared
libraries torchcodec needs.

## Switching to Extract / Lego / Complete is slow

Expected. Those three require the `studio_ops` base checkpoint, so the worker
unloads the current DiT and loads another. The UI asks you to confirm the swap
and shows "loading base model" while it happens.

## The browser shows a hint instead of the app

`http://127.0.0.1:8421/` returns a JSON hint when `web/dist` does not exist.
Build it:

```bash
./scripts/lyre build-web
```

Or run the dev server with hot reload, which proxies `/api` to the backend:

```bash
./scripts/lyre web     # http://localhost:5173
```

**Node.js is too old:** the current Vite toolchain needs Node.js 20.19+ or
22.12+. Upgrade Node, then re-run `./scripts/lyre install`.

## The UI says "server offline"

The SPA is reachable but `/api/health` is not. Either the FastAPI server is not
running (`./scripts/lyre server`), or you changed `LYRE_PORT` for the server
but left the dev server unchanged. The Vite proxy reads the same variable, so
export it for both.

## `./scripts/lyre: Permission denied`

`chmod +x scripts/lyre`. This affected clones made before 0.1.0, where the
launcher was recorded in git without its executable bit.

## Tests

**`pytest` tries to import `acestep` or CUDA`:** it should never do that. Tests
pin `LYRE_WORKER=mock`. If you hit this, something imported `acestep` at module
scope; the rule is that only `worker/acestep_worker/` may touch it, and only
lazily inside functions.

**A test passes but does not seem to test anything:** if it monkeypatches
something in `server.storage`, `server.jobs`, or `worker.acestep_worker`, check
that it patches the *defining module* rather than the package re-export. See
[CONTRIBUTING.md](../CONTRIBUTING.md#things-worth-knowing-before-you-edit).

## Something else

Open an issue with the output of `./scripts/lyre paths`, your GPU and VRAM,
your OS, and the worker's terminal output.
