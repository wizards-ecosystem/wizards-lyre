# Security

## Supported versions

Security fixes land on `main` and ship in the next release. The latest
published release is the supported one; upgrade to it before reporting a
version-specific issue.

## Threat model

The Wizard's Lyre is a **single-operator studio**. By default, its security
boundary is the loopback interface:

- **Loopback access is full access.** The default server asks for no
  credentials. Whoever can reach the HTTP port controls every project, take,
  and file operation the server can perform. On the default bind that is a
  local user of the machine.
- **The server binds `127.0.0.1` unless you set `LYRE_BIND`.** The default
  constant in `server/config.py` stays `127.0.0.1`. `tests/test_spec_lock.py`
  fails the build if a public bind host appears as a literal in Lyre's own
  source. Operators who want another interface set `LYRE_BIND` themselves.
- **Do not expose the auth-off server to a network.** Do not put that
  default behind a reverse proxy, do not port-forward it, and do not run it
  on a shared machine you do not trust. Treat the port as equivalent to a
  shell on that machine.

To open Lyre to a network, use API keys (SPEC.md section 15.2). A non-loopback
`LYRE_BIND` refuses to start unless a key exists (`./scripts/lyre api-key create`),
and then serves `/v1` and `/mcp` only. A tunnel or reverse proxy onto loopback must set
`LYRE_REQUIRE_AUTH=1`, because the server cannot see the client in front of
the proxy. `LYRE_REQUIRE_AUTH=0` on a network bind is a startup error. Keys
are sha256-hashed in an owner-only file, and each one names one of the
operator's agents. The studio stays on the loopback server; reach it from
another machine with an SSH tunnel.

Starting a Remote GPU session is always a human action on the loopback studio.
An agent job never rents a machine.

## The optional Remote GPU

The opt-in [Remote GPU lane](docs/remote-gpu.md) sends render jobs to an
ACE-Step host on another machine. It opens nothing on yours. The host is the
one Lyre component that serves on a network, so it is built for that:

- It authenticates every request with a shared secret before reading the body,
  caps request size, and refuses to start with a missing, short, or placeholder
  secret.
- Lyre sends the secret only over HTTPS (plain HTTP only to loopback), never
  follows a redirect, stores it in an owner-only file, and never returns it
  from its API.
- A provisioner's API key stays in the server's environment. A Runpod pod gets
  only a secret generated for that session.

Anyone who has the host's address and secret can use that GPU, and read the
lyrics, captions, and source audio of jobs sent to it. Treat both as
credentials, and terminate a rented host when you are done.

## Built-in defenses

Lyre constrains its inputs on every bind, and tests cover each of these:

- **Path jail.** Every filesystem path is resolved through
  `server/storage/paths.py`, which rejects any path escaping `projects/` or
  `output/`, including `..` traversal and symlinks. Job payloads,
  `upload_path` values, and export archive member names all pass through it.
- **Upload limits.** Request bodies are counted as they arrive by an ASGI
  middleware above routing (`server/app.py`), so an oversized upload is
  rejected before `python-multipart` can spool it to disk. Uploads are capped
  at `MAX_UPLOAD_BYTES` and restricted to `.wav` / `.mp3`; the client's
  filename is discarded in favour of a generated id.
- **Zip-slip.** Export archive member names are sanitized and then re-checked
  for absolute paths and `..` segments before being written.

## Reporting a vulnerability

Please report anything security-relevant privately rather than in a public
issue: open a [security advisory][advisory] on the repository.

Include the affected revision, impact, reproduction steps or a proof of
concept, and any suggested remediation. Do not include private audio or model
weights. Maintainers acknowledge reports, keep them private while they are
assessed, and coordinate disclosure after a fix is available.

Because of the threat model above, "the default API has no authentication"
and "anyone on localhost can call it" describe expected behavior rather than
vulnerabilities. A network bind that starts without a key, a key file that
is readable by other users, and an agent path that rents a GPU are in scope.
Reports about the path jail, the upload limits, the archive builder, or
anything that lets Lyre read or write outside its own directories are very
much wanted.

Dependency vulnerabilities without a demonstrated Lyre impact are still
useful, but please check the lockfiles and existing Dependabot alerts before
reporting. Pull requests are scanned by dependency review, and the repository
is scanned with CodeQL. The installed ACE-Step environment, patched dependency
overlay, and narrowly reviewed audit exceptions are documented in
[docs/SECURITY_AUDIT.md](docs/SECURITY_AUDIT.md).

[advisory]: https://github.com/wizards-ecosystem/wizards-lyre/security/advisories/new
