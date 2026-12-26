"""Portable launcher regression checks. These must stay GPU- and network-free."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "lyre"


def test_portable_launcher_is_executable_and_reports_repo_local_paths() -> None:
    assert LAUNCHER.is_file()
    assert LAUNCHER.stat().st_mode & 0o111

    syntax = subprocess.run(["bash", "-n", str(LAUNCHER)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    result = subprocess.run([str(LAUNCHER), "paths"], capture_output=True, text=True, check=True)
    paths = dict(line.split(":", 1) for line in result.stdout.splitlines() if ":" in line)

    assert Path(paths["root"].strip()) == ROOT
    assert Path(paths["venv"].strip()) == ROOT / ".venv"
    assert Path(paths["ACE-Step"].strip()) == ROOT / "vendor" / "ACE-Step-1.5"
    assert Path(paths["models"].strip()) == ROOT / "checkpoints"
    assert Path(paths["projects"].strip()) == ROOT / "projects"
    assert Path(paths["output"].strip()) == ROOT / "output"
    assert Path(paths["caches"].strip()) == ROOT / ".cache"
    assert Path(paths["config"].strip()) == ROOT / ".config"
    assert Path(paths["temporary"].strip()) == ROOT / ".tmp"


def test_portable_setup_pins_ace_step_and_downloads_all_lyre_profiles() -> None:
    revision = (ROOT / "ACE_STEP_REVISION").read_text(encoding="utf-8").strip()
    assert re.fullmatch(r"[0-9a-f]{40}", revision)

    source = LAUNCHER.read_text(encoding="utf-8")
    assert 'ACESTEP_CHECKPOINTS_DIR="$ROOT/checkpoints"' in source
    assert 'LYRE_CHECKPOINTS_DIR="$ROOT/checkpoints"' in source
    for model in (
        "acestep-v15-sft",
        "acestep-v15-base",
        "acestep-v15-xl-turbo",
    ):
        assert f"download_checkpoint {model}" in source

    help_result = subprocess.run(
        [str(LAUNCHER), "help"], capture_output=True, text=True, check=True
    )
    for command in (
        "models-core",
        "models-standard",
        "models",
        "doctor",
        "audit",
        "release",
    ):
        assert command in help_result.stdout

    assert 'RELEASE_MANIFEST="$ROOT/LYRE_RELEASE.json"' in source
    assert "Using the prebuilt release UI (Node.js is not required)." in source


def test_release_bundle_install_skips_node_and_development_dependencies(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    launcher = bundle / "scripts" / "lyre"
    launcher.parent.mkdir(parents=True)
    shutil.copy2(LAUNCHER, launcher)
    (bundle / "ACE_STEP_REVISION").write_text("a" * 40 + "\n", encoding="ascii")
    (bundle / "LYRE_RELEASE.json").write_text("{}\n", encoding="ascii")
    (bundle / "requirements").mkdir()
    (bundle / "requirements" / "ace-step-security.txt").write_text("", encoding="utf-8")
    (bundle / "web" / "dist").mkdir(parents=True)
    (bundle / "web" / "dist" / "index.html").write_text("Lyre\n", encoding="utf-8")
    (bundle / "vendor" / "ACE-Step-1.5" / ".git").mkdir(parents=True)
    (bundle / ".venv" / "bin").mkdir(parents=True)
    (bundle / ".venv" / "bin" / "activate").write_text("", encoding="utf-8")
    python = bundle / ".venv" / "bin" / "python"
    python.symlink_to(sys.executable)
    settings_file = Path("worker/acestep_worker/settings.py")
    (bundle / settings_file).parent.mkdir(parents=True)
    shutil.copy2(ROOT / settings_file, bundle / settings_file)

    tools = tmp_path / "tools"
    tools.mkdir()
    git = tools / "git"
    git.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$*" == "--version" ]]; then\n'
        '  echo "git version fixture"\n'
        'elif [[ "$*" == *"rev-parse --is-inside-work-tree"* ]]; then\n'
        "  echo true\n"
        'elif [[ "$*" == *"rev-parse HEAD"* ]]; then\n'
        "  printf '%040d\\n' 0 | tr 0 a\n"
        "else\n"
        "  exit 90\n"
        "fi\n",
        encoding="utf-8",
    )
    uv = tools / "uv"
    uv.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$UV_LOG"\n', encoding="utf-8")
    for executable in (git, uv):
        executable.chmod(0o755)
    for name in ("node", "npm"):
        forbidden = tools / name
        forbidden.write_text("#!/usr/bin/env bash\nexit 91\n", encoding="utf-8")
        forbidden.chmod(0o755)

    uv_log = tmp_path / "uv.log"
    result = subprocess.run(
        [launcher, "install"],
        capture_output=True,
        check=False,
        text=True,
        env={
            "PATH": f"{tools}:/usr/bin:/bin",
            "UV_LOG": str(uv_log),
        },
    )

    assert result.returncode == 0, result.stderr
    assert "prebuilt release UI" in result.stdout
    uv_commands = uv_log.read_text(encoding="utf-8")
    assert "--no-install-project" in uv_commands
    assert "--extra dev" not in uv_commands

    for model in (
        "acestep-v15-turbo",
        "acestep-v15-sft",
        "acestep-v15-base",
        "acestep-5Hz-lm-1.7B",
        "Qwen3-Embedding-0.6B",
        "vae",
    ):
        checkpoint = bundle / "checkpoints" / model
        checkpoint.mkdir(parents=True)
        (checkpoint / "config.json").write_text("{}", encoding="utf-8")
        (checkpoint / "model.safetensors").write_bytes(b"x")
    quality = bundle / "checkpoints" / "acestep-v15-xl-turbo"
    quality.mkdir()
    (quality / "config.json").write_text("{}", encoding="utf-8")
    (quality / "model.safetensors.index.json").write_text(
        '{"weight_map":{"a":"model-00001-of-00002.safetensors",'
        '"b":"model-00002-of-00002.safetensors"}}',
        encoding="utf-8",
    )
    (quality / "model-00001-of-00002.safetensors").write_bytes(b"x")

    def doctor() -> str:
        result = subprocess.run(
            [launcher, "doctor"],
            capture_output=True,
            check=False,
            text=True,
            env={"PATH": f"{tools}:/usr/bin:/bin", "UV_LOG": str(uv_log)},
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    incomplete = doctor()
    assert "[warn] quality model: model files incomplete" in incomplete
    assert "[ok]   quality model" not in incomplete

    download_log = tmp_path / "download.log"
    downloader = bundle / ".venv" / "bin" / "acestep-download"
    downloader.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$DOWNLOAD_LOG"\n',
        encoding="utf-8",
    )
    downloader.chmod(0o755)

    def download(command: str) -> list[str]:
        download_log.unlink(missing_ok=True)
        result = subprocess.run(
            [launcher, command],
            capture_output=True,
            check=False,
            text=True,
            env={"PATH": f"{tools}:/usr/bin:/bin", "DOWNLOAD_LOG": str(download_log)},
        )
        assert result.returncode == 0, result.stderr
        return download_log.read_text(encoding="utf-8").splitlines()

    commands = download("models")
    assert [command for command in commands if "--force" in command] == [
        f"--dir {bundle}/checkpoints --model acestep-v15-xl-turbo --skip-main --force"
    ]
    (quality / "model-00002-of-00002.safetensors").write_bytes(b"x")
    assert "[ok]   quality model" in doctor()
    assert all("--force" not in command for command in download("models"))

    config = quality / "config.json"
    for broken in (b"", b'{"model_type":', b"null", b"[]", b"\xff"):
        config.write_bytes(broken)
        report = doctor()
        assert "[warn] quality model: model files incomplete" in report
        assert "[ok]   quality model" not in report
        assert "[ok]   iterate model" in report
        assert [command for command in download("models") if "--force" in command] == [
            f"--dir {bundle}/checkpoints --model acestep-v15-xl-turbo --skip-main --force"
        ]

    config.write_text('{"model_type":"fixture"}', encoding="utf-8")
    assert "[ok]   quality model" in doctor()
    assert all("--force" not in command for command in download("models"))

    (bundle / "checkpoints" / "acestep-5Hz-lm-1.7B" / "model.safetensors").unlink()
    assert download("models-core") == [f"--dir {bundle}/checkpoints --force"]


def test_no_legacy_project_name_survives() -> None:
    """Lyre's runtime contract is LYRE_* and its database is lyre.db.

    The project carried an earlier name before its first release; nothing in
    this repository should still say it. A half-finished rename is easy to
    miss by eye and leaves a silently ignored setting behind, so scan every
    tracked file.

    Matched with letter boundaries (not \\b) so `LYRE_`-style underscore joins
    and `.db` suffixes are still caught, while an ordinary word that merely
    contains the letters is not. Generated lock files are skipped: their
    content hashes are effectively random text and are not ours to rename.
    vendor/ is upstream ACE-Step, likewise not ours.
    """
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()

    pattern = re.compile(r"(?<![A-Za-z])bard(?![A-Za-z])", re.IGNORECASE)
    skip_suffixes = ("uv.lock", "package-lock.json")

    hits: list[str] = []
    for name in tracked:
        path = ROOT / name
        if (
            name.startswith("vendor/")
            or name.endswith(skip_suffixes)
            or name == "tests/test_portable_setup.py"
            or not path.is_file()
        ):
            continue
        if pattern.search(path.read_text(encoding="utf-8", errors="replace")):
            hits.append(name)
    assert hits == []
