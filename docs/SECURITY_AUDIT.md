# Dependency security audit

Last reviewed: 2026-12-26 against ACE-Step revision
`14c0211d5a0653b0f63e27686f4c3f151b4d8629`.

The Wizard's Lyre installs ACE-Step into the same local Python environment as
its API. That
keeps GPU integration reproducible, but upstream's lock describes a complete
demo and training application rather than Lyre's narrower runtime. The release
process therefore audits both the installed environment and the frontend
lockfile with `./scripts/lyre audit`.

## Patched overlay

[requirements/ace-step-security.txt](../requirements/ace-step-security.txt)
pins patched versions of shared packages after the upstream lock is installed.
The file is intentionally small and exact. It serves as the compatibility
layer for dependency versions, just as `worker/acestep_worker/` does for Python
parameters.

ACE-Step's Gradio packages are removed after installation, together with
`brotli` and `orjson`, which only Gradio requires. Lyre neither imports nor
serves that UI, and removing it eliminates an unused network surface and its
transitive advisories. ACE-Step's headless downloader and Python generation
API remain installed.

Every overlay change requires the worker signature conformance test and a real
GPU smoke test. A release requires the full live-stack test. Dependabot's
monthly version updates leave the overlay out for that reason, so check its
pins for newer releases at each GPU session. Dependabot alerts still cover it.

## Reviewed exceptions

`scripts/lyre audit` ignores only the advisory identifiers below. They remain
visible here because an explicit, reviewed exception is safer than presenting a
misleading zero without context.

| Package / advisories | Why the vulnerable path is unreachable in Lyre |
|---|---|
| `diskcache`: `PYSEC-2026-2447` | Exploitation requires another actor to write a malicious pickle into the local cache. Lyre is single-user, keeps caches inside the checkout, accepts no cache uploads, and grants no remote filesystem access. An actor able to alter that directory already has code execution as the Lyre user. No fixed release exists: 5.6.4 changes only the version number. |
| `transformers`: `PYSEC-2025-217`, `PYSEC-2026-2288`, `PYSEC-2026-2289`, `PYSEC-2026-2290`, `CVE-2026-9856`, `PYSEC-2026-4174`, `CVE-2026-145808` | The affected paths load attacker-controlled X-CLIP, LightGlue, Trainer, model/config, or chat-template data, fetch custom generation code from a Hub repository before the trust check, or belong to the `transformers serve` HTTP server. Lyre loads only its fixed ACE-Step model set from local checkpoint directories, which ACE-Step's pinned downloader fills from its fixed repositories at setup or on first use of a profile. Lyre accepts no model repository or model configuration from HTTP and never starts `transformers serve`. ACE-Step currently requires Transformers `<4.58`; this exception must be removed when upstream supports a fixed major version. |
| `accelerate`: `PYSEC-2026-3804` | The path traversal needs an attacker-supplied sharded-checkpoint index (`weight_map`) reaching `load_checkpoint_in_model` / `load_checkpoint_and_dispatch`. Lyre loads only its fixed ACE-Step model set, which ACE-Step's pinned downloader fetches from its fixed repositories at setup or on first use of a profile, and accepts no model, checkpoint, or index from HTTP. Style packs are trained from audio, not loaded from uploaded checkpoints. No fixed release exists yet: 1.16.0 still joins index entries to the checkpoint folder unchecked. Remove this exception when one does. |
| `pillow`: `CVE-2026-137940` | The crash needs an application to run an `ImageMath` divide or modulo on an image decoded from a crafted TIFF. Lyre accepts no image input, and neither Lyre, ACE-Step, nor any other installed package calls `ImageMath`. No fixed release exists yet (affected through 13.0.0); remove this exception when one does. |
| `setuptools`: `PYSEC-2025-49`, `PYSEC-2026-3447`, `GHSA-xmj3-9gf7-h52w` | These issues affect deprecated package-index download behavior, macOS source-distribution manifest exclusion, and legacy wheel-as-egg installation on Windows. Lyre does not invoke any of these paths at runtime, runs only on Linux (natively or under WSL2), and builds its own artifacts in an isolated environment. ACE-Step currently pins Setuptools `<72`; review when that upstream constraint changes. |

The audit still reports unauditable local ACE-Step/nano-vLLM packages and CUDA
wheel variants. Their source revision and PyTorch versions are pinned upstream;
they require manual review during an ACE-Step revision bump.

## Review policy

- Any advisory not listed above fails the audit.
- An exception is allowed only with a source-to-sink reachability explanation,
  not merely because a package is transitive.
- Review every exception at each release and each ACE-Step revision bump.
- Remove an exception as soon as a compatible patched version is available.
- If Lyre ever accepts models, checkpoints, cache contents, or training state
  from an untrusted source, these conclusions are invalid and release must stop.
