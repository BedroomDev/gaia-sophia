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
