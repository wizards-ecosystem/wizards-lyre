<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/lyre-logo-dark.png">
    <img src="docs/assets/lyre-logo.png" alt="The Wizard's Lyre" width="420">
  </picture>
</h1>

<p align="center">
  Shape music on your own GPU. Keep every take. Choose where generation runs.
</p>

<p align="center">
  <a href="https://github.com/wizards-ecosystem/wizards-lyre/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/wizards-ecosystem/wizards-lyre/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/wizards-ecosystem/wizards-lyre/actions/workflows/codeql.yml"><img alt="CodeQL" src="https://github.com/wizards-ecosystem/wizards-lyre/actions/workflows/codeql.yml/badge.svg"></a>
  <a href="https://github.com/wizards-ecosystem/wizards-lyre/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/wizards-ecosystem/wizards-lyre?display_name=tag&amp;sort=semver&amp;color=456348"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-272522"></a>
  <a href="pyproject.toml"><img alt="Python 3.11 and 3.12" src="https://img.shields.io/badge/python-3.11%20%7C%203.12-6f816d"></a>
  <img alt="Local-first; remote GPU optional" src="https://img.shields.io/badge/inference-local%20first-35633b">
</p>

<p align="center">
  <a href="docs/INSTALLATION.md">Install</a> |
  <a href="#the-studio-loop">Studio loop</a> |
  <a href="docs/TROUBLESHOOTING.md">Troubleshoot</a> |
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

Lyre is a state-of-the-art local music studio powered by
[ACE-Step 1.5][acestep]. Describe a song or write the full brief yourself, and
Lyre renders it on your own GPU, with no account and no subscription. The same
studio is a music tool for AI assistants: a typed `/v1` API and a built-in
[MCP server](docs/MCP.md) let Claude Desktop, Cursor, and any other MCP host
write songs, branch takes, and export mixes from the library you have open.

Each song is a project with an editable composition plan, an immutable lineage
of takes, and a waveform you can select and reshape. Throw a seed, listen, keep
what works, and push it somewhere new.

| Compose | Transform | Finish |
|---|---|---|
| Start from a simple idea or write the caption, lyrics, BPM, key, meter, sections, and duration yourself. | Cover a take, repaint a selected region, isolate a track, add or replace an instrument, or complete an arrangement. | Compare takes A/B, score and annotate them, restore any earlier take, train a style pack, and export a DAW-ready archive. |

What you write wins over the planner. Jobs survive reloads and crashes. Every
take records exactly how it was made, and an assistant works under the same
rules through `/v1` and MCP. See the
[0.3.1 release notes](docs/releases/0.3.1.md) for the recorded verification on a
16 GB NVIDIA GPU.

## Quick start

Lyre runs on Linux x86-64 or Windows 11 with WSL2, using an NVIDIA GPU,
`git`, and [`uv`][uv]. The defaults are tuned for 16 GB VRAM. A full setup
needs 55 GB of free disk, plus space for your music.

Download the `.tar.gz` or `.zip` archive and `SHA256SUMS` from the
[latest release](https://github.com/wizards-ecosystem/wizards-lyre/releases/latest),
then verify and unpack it. The archive includes the compiled studio UI, so
Node.js is not required.

```bash
sha256sum --ignore-missing --check SHA256SUMS
tar -xzf wizards-lyre-*-linux-x86_64.tar.gz
cd wizards-lyre-*-linux-x86_64
./scripts/lyre bootstrap
./scripts/lyre doctor
```

To install from source instead, clone the repository and run the same two
commands from its root. Source setup additionally requires Node.js 20.19+ or
22.12+. Both setup paths fetch the pinned ACE-Step source and model weights
directly from upstream.

`bootstrap` creates a local Python environment, installs the pinned ACE-Step
source, prepares the web app, and downloads every model profile. It is
resumable. For a smaller start, install only the default generation models:

```bash
./scripts/lyre install
./scripts/lyre models-core
```

See the [installation guide](docs/INSTALLATION.md) for archive verification,
prerequisites, WSL2, model footprints, updating, backups, and the GPU-free
developer setup.

Start two processes in separate terminals:

```bash
./scripts/lyre server   # API + built SPA at 127.0.0.1:8421
```

```bash
./scripts/lyre worker   # the only process that loads CUDA
```

Then open <http://127.0.0.1:8421>.

The split is deliberate: generation never blocks the API, a GPU failure does
not take down the server, and jobs posted while the worker is stopped wait in
the local SQLite queue.

## The studio loop

```text
idea -> plan -> generate -> listen -> keep / branch / reshape -> export
                    `-------- immutable take history --------'
```

- **Generate:** Simple mode lets ACE-Step's 5 Hz planner expand a natural
  language seed. Custom mode gives you direct control over the composition.
- **Cover / Repaint:** Remix a source or drag across the waveform to rewrite
  only that region.
- **Extract / Lego / Complete:** Isolate a track, add or replace one, or fill
  an arrangement using the base checkpoint.
- **Style packs:** Train and apply a LoRA from at least eight of your own takes.
  Training uses system FFmpeg on `PATH`. Generation and MP3 playback copies
  work out of the box.
- **Traceable iteration:** Every generated take is immutable and points to its
  parent. Ratings, favorites, and notes remain yours to change.
- **Presets:** Six curated starting points for songs and game cues preview
  before they apply and leave your own fields alone.
- **Local library:** Search projects, ingest WAV/MP3 sources, compare A/B, use
  keyboard shortcuts, watch loudness, and export a complete zip with a
  checksummed manifest.

The four model profiles trade speed, detail, memory, and editing capability.
The default `iterate` profile uses the 2B turbo checkpoint; the optional 4B
`quality` profile needs CPU offload on a 16 GB card. See
[Configuration](docs/CONFIGURATION.md) for the exact map.

## Driven by your assistant

`./scripts/lyre mcp` speaks MCP over stdio, and the server answers
`POST /mcp` on the same port as the studio. Thirteen tools cover the whole
loop: create a song, generate another take, cover or repaint one, keep the best,
edit the plan, and fetch the export. Everything an assistant makes opens in the
studio as an ordinary project. Setup for Claude Desktop and Cursor is in
[MCP](docs/MCP.md); the HTTP routes are in the [API guide](docs/API.md).

## Local means local

```text
Browser ----> FastAPI server ----> SQLite + project files
                       ^
                       `-------- dedicated ACE-Step GPU worker
```

Only installation downloads packages, the pinned upstream source, and model
weights. Runtime inference does not call an external music API. Writable state
is kept under the checkout; `./scripts/lyre paths` shows every location.

The server binds to `127.0.0.1`, where the studio opens without a login. To
reach it from another machine or through a proxy, turn on API keys first; the
[security policy](SECURITY.md) shows how.

### Bring any GPU

The opt-in [Remote GPU lane](docs/remote-gpu.md) runs the same ACE-Step 1.5
on a GPU you rent or own elsewhere, while your projects and takes stay on your
machine. Lyre starts and stops a [Runpod](docs/runpod.md) pod for you, shows its
hourly rate, and rents one only when you press Start.

## Documentation

| Guide | What it answers |
|---|---|
| [Installation](docs/INSTALLATION.md) | Prerequisites, model sizes, WSL2, first run, updates, and backups |
| [Architecture](docs/ARCHITECTURE.md) | Process boundaries, queue leases, storage, and failure recovery |
| [Configuration](docs/CONFIGURATION.md) | Every `LYRE_*` setting and all DiT profiles |
| [HTTP API](docs/API.md) | Every route the server serves; live OpenAPI is at `/docs` |
| [MCP](docs/MCP.md) | Using Lyre as a music tool from Claude Desktop, Cursor, and other MCP hosts |
| [Agent API design](docs/adr/0001-agent-api.md) | The design record behind the agent API in SPEC.md section 15 |
| [Remote GPU](docs/remote-gpu.md) | The opt-in lane for rendering on a GPU you rent or own, and its host protocol |
| [Runpod](docs/runpod.md) | Starting, stopping, and paying for a Runpod pod from Lyre |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | Worker startup, missing weights, VRAM, FFmpeg, and stuck jobs |
| [Live stack test](docs/LIVE_STACK_TEST.md) | End-to-end verification against real weights and a real GPU |
| [Contributing](CONTRIBUTING.md) | GPU-free setup, project scope, test loop, and pull requests |
| [Governance](GOVERNANCE.md) | Maintainer responsibilities, decisions, and repository authority |
| [Support](SUPPORT.md) | Where to ask for help and what diagnostics to include |
| [Release guide](docs/RELEASING.md) | Reproducible, security, browser, and GPU release gates |
| [0.3.2 release notes](docs/releases/0.3.2.md) | Patch: takes, exports and backups record the Lyre version that made them |
| [0.3.1 release notes](docs/releases/0.3.1.md) | Maintenance: job, export and backup fixes, updated dependencies, and its verification |
| [0.3.0 release notes](docs/releases/0.3.0.md) | Bounded completion: creation contract, durable jobs, provenance, and its verification |
| [0.2.0 release notes](docs/releases/0.2.0.md) | The Remote GPU lane, its live Runpod verification, and what changed |
| [0.1.0 release notes](docs/releases/0.1.0.md) | Highlights, verified hardware, and test evidence |
| [Repository settings](docs/REPOSITORY_SETTINGS.md) | GitHub contribution, branch, workflow, and release controls |
| [Dependency audit](docs/SECURITY_AUDIT.md) | The patched ACE-Step overlay and the reviewed advisories |

`SPEC.md` is the sole product specification and the authority when any other
document disagrees.

## Development

Lyre develops on any machine, with or without a GPU. The mock worker writes
silent WAV files while exercising the same server/UI contract:

```bash
LYRE_WORKER=mock ./scripts/lyre worker
./scripts/lyre server
./scripts/lyre web
```

The ordinary quality gate is GPU-free:

```bash
./scripts/lyre test        # pytest against the mocked worker
./scripts/lyre test-web    # Vitest + Testing Library against a mocked API
./scripts/lyre lint        # Ruff, mypy, TypeScript, ESLint, Prettier, REUSE, ShellCheck
./scripts/lyre audit       # installed Python environment + frontend lockfile
```

Real-GPU checks are manual and isolated in `smoke-gpu` and `live-check`. Please
read [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md) before opening a pull request.

## License

Lyre is free and open-source software under the [MIT License](LICENSE).
ACE-Step source and model artifacts are fetched from upstream under their own
licenses. [Third-party notices](THIRD_PARTY_NOTICES.md) has the details,
including rights in the audio and lyrics you bring to Lyre.

[acestep]: https://github.com/ace-step/ACE-Step-1.5
[uv]: https://docs.astral.sh/uv/
