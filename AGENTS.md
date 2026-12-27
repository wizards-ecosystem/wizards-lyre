# Agent rules: The Wizard's Lyre

Rules for coding agents working in this repository. Human contributors want
[CONTRIBUTING.md](CONTRIBUTING.md), which covers the same scope constraints
alongside setup and the test loop.

- **SPEC.md is the sole product spec.** Do not re-open product-scope research.
  Section 16 (bounded completion) shipped in 0.3.0 with every release gate
  passed, so the work is maintenance, security, and compatibility; new
  capabilities need a separate scope decision.
- User-facing docs describe Lyre as the finished product it is: present tense,
  capability first, exact numbers, and requirements as plain facts. No status
  hedges or disclaimers. Verify every claim against the code or a recorded run.
- Generation is **ACE-Step 1.5 only**: on the local GPU by default, or through
  the opt-in Remote GPU lane (SPEC.md section 3.1), which runs the same
  `worker/acestep_worker` adapter on a GPU the user rents or owns. No Lyria,
  Gemini music, ElevenLabs Music, Stability Audio, Magenta RealTime, LeVo, YuE,
  or unofficial Suno/Udio clients. Do not add stubs or optional adapters for
  those. `tests/test_spec_lock.py` enforces this by scanning the source.
- Do not ship ACE-Step's Gradio UI. Call the ACE-Step Python API from
  `worker/acestep_worker/`.
- The Lyre server binds **127.0.0.1** with no auth unless the operator opts in.
  SPEC.md section 15.2 defines API keys and the non-loopback bind. Keep the
  source default at `127.0.0.1`.
  No cloud deploy of Lyre itself. Docker only for the Remote GPU host image
  (`docker/remote-gpu/Dockerfile`).
- The release workflows publish the Remote GPU host image; never push one by
  hand. A `permission_denied: write_package` failure means the GHCR package's
  "Manage Actions access" no longer grants this repository Write.
- Remote GPU code must never rent hardware except from an explicit user request
  (`POST /api/remote-gpu/session`): no timers, no start-on-launch, no
  provisioning because a job is queued. Stop terminates, never merely stops.
- Tests never make real network calls. Remote GPU and provisioner tests patch
  `server.remote_gpu.client.TRANSPORT`.
- Default tests mock the worker. **`pytest` must never require a GPU** and must
  never import `acestep` or `torch` at module scope.
- If upstream ACE-Step parameter names change, adapt inside the worker adapter
  and keep Lyre's HTTP schema stable.
- `server/storage`, `server/jobs`, and `worker/acestep_worker` are packages
  whose `__init__` re-exports their modules' surface. When patching one of
  these in a test, patch the **defining module**, not the package re-export;
  patching the re-export leaves internal callers on the real implementation and
  the test will pass while exercising nothing.
