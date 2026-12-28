import os
import re
import stat
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "run_install_deep_filter.sh"


def _write_executable(path, content):
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _setup_fake_environment(tmp_path, hash_output):
    script = tmp_path / "run_install_deep_filter.sh"
    script.write_text(SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
    script.chmod(0o755)

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    _write_executable(
        fake_bin / "uname",
        '#!/bin/bash\nif [ "$1" = "-s" ]; then echo Linux; else echo x86_64; fi\n',
    )
    _write_executable(
        fake_bin / "curl",
        '#!/bin/bash\nout=""\nwhile [ $# -gt 0 ]; do\n'
        '  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi\n'
        'done\nprintf "#!/bin/bash\\necho deep-filter 0.5.6\\n" > "$out"\n',
    )
    hash_tool = f'#!/bin/bash\necho "{hash_output}  $1"\n'
    _write_executable(fake_bin / "sha256sum", hash_tool)
    _write_executable(fake_bin / "shasum", hash_tool)

    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:/usr/bin:/bin"
    return script, env


def _expected_linux_x86_64_hash():
    match = re.search(
        r'Linux:x86_64\)\s*\n\s*ASSET=.*\n\s*SHA256="([0-9a-f]+)"',
        SCRIPT.read_text(encoding="utf-8"),
    )
    assert match is not None
    return match.group(1)


def test_installer_rejects_a_download_with_a_wrong_checksum(tmp_path):
    script, env = _setup_fake_environment(tmp_path, "0" * 64)

    result = subprocess.run(
        ["/bin/bash", str(script)],
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode != 0
    assert "Checksum mismatch" in result.stderr
    assert not (tmp_path / "bin" / "deep-filter").exists()


def test_installer_installs_a_download_with_a_matching_checksum(tmp_path):
    script, env = _setup_fake_environment(tmp_path, _expected_linux_x86_64_hash())

    result = subprocess.run(
        ["/bin/bash", str(script)],
        capture_output=True,
        text=True,
        env=env,
    )

    installed = tmp_path / "bin" / "deep-filter"
    assert result.returncode == 0, result.stderr
    assert installed.exists()
    assert os.access(installed, os.X_OK)
