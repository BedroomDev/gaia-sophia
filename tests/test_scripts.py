"""run.sh / stop.sh: the PID file is looked up under GAIA_DATA_DIR."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _stop(tmp_path: Path, env_extra: dict[str, str]) -> subprocess.CompletedProcess[str]:
    shutil.copy(ROOT / "stop.sh", tmp_path / "stop.sh")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GAIA_")}
    env.update(env_extra)
    return subprocess.run(
        ["bash", str(tmp_path / "stop.sh")],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )


def _dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


@pytest.mark.parametrize("source", ["dotenv", "environment"])
def test_stop_finds_the_pid_file_under_gaia_data_dir(tmp_path: Path, source: str) -> None:
    pid_file = tmp_path / "custom" / "gaia-server.pid"
    pid_file.parent.mkdir()
    pid_file.write_text(str(_dead_pid()))
    port = "GAIA_PORT=59871"
    env_extra: dict[str, str] = {}
    if source == "dotenv":
        (tmp_path / ".env").write_text(f"GAIA_DATA_DIR=custom\n{port}\n")
    else:
        (tmp_path / ".env").write_text(f"{port}\n")
        env_extra["GAIA_DATA_DIR"] = "custom"

    result = _stop(tmp_path, env_extra)

    assert result.returncode == 0
    assert not pid_file.exists()
    assert "Gaia was not running." in result.stdout


def test_run_reaches_the_server_start_under_system_bash(tmp_path: Path) -> None:
    bash = Path("/bin/bash")
    if not bash.exists():
        pytest.skip("/bin/bash not available")
    root = Path(__file__).resolve().parent.parent
    shutil.copy(root / "run.sh", tmp_path / "run.sh")
    (tmp_path / "run.sh").chmod(0o755)
    stop = tmp_path / "stop.sh"
    stop.write_text("#!/usr/bin/env bash\nexit 0\n")
    stop.chmod(0o755)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(
        '#!/usr/bin/env bash\n'
        'echo "UV_STUB $* GAIA_PORT=$GAIA_PORT GAIA_VOICE_ENABLED=$GAIA_VOICE_ENABLED"\n'
    )
    uv.chmod(0o755)
    lsof = bin_dir / "lsof"
    lsof.write_text("#!/usr/bin/env bash\nexit 1\n")
    lsof.chmod(0o755)
    (tmp_path / ".env").write_text("GAIA_PORT=59873\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GAIA_")}
    env["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    env["LC_ALL"] = "en_US.UTF-8"
    env["LANG"] = "en_US.UTF-8"

    result = subprocess.run(
        [str(bash), str(tmp_path / "run.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "unbound variable" not in result.stderr
    assert "Starting Gaia on port 59873" in result.stdout
    assert "UV_STUB run gaia-server GAIA_PORT=59873 GAIA_VOICE_ENABLED=true" in result.stdout


def test_scripts_never_put_a_non_ascii_byte_right_after_a_variable() -> None:
    import re

    root = Path(__file__).resolve().parent.parent
    pattern = re.compile(rb"\$[A-Za-z_][A-Za-z0-9_]*[\x80-\xff]")
    for name in ("run.sh", "stop.sh"):
        assert not pattern.search((root / name).read_bytes()), name
