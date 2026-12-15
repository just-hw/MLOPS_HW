import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare_workspace(path):
    (path / "tools").mkdir()
    (path / "data").mkdir()
    shutil.copyfile(ROOT / "tools/create_env.py", path / "tools/create_env.py")
    shutil.copyfile(ROOT / ".env.example", path / ".env.example")
    state = {"identities": [{"user_id": "alice"}, {"user_id": "anton"}]}
    (path / "data/service_state.json").write_text(json.dumps(state), encoding="utf-8")
    return path / ".env"


def generate(path):
    subprocess.run([sys.executable, "-B", path / "tools/create_env.py"], check=True, capture_output=True)


def test_generates_once_with_distinct_secrets_and_private_permissions(tmp_path):
    env_file = prepare_workspace(tmp_path)
    generate(tmp_path)

    before = env_file.read_text(encoding="utf-8")
    values = dict(line.split("=", 1) for line in before.splitlines())
    assert values["PGDATABASE"] == "nimbusdesk"
    assert values["PGPASSWORD"]
    assert values["NIMBUS_TOKEN_ALICE"] != values["NIMBUS_TOKEN_ANTON"]
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600

    generate(tmp_path)
    assert env_file.read_text(encoding="utf-8") == before


def test_preserves_existing_values_and_adds_missing_settings(tmp_path):
    env_file = prepare_workspace(tmp_path)
    before = "# test\nPGPASSWORD=custom-password\nNIMBUS_PORT=9100"
    env_file.write_text(before, encoding="utf-8")
    generate(tmp_path)
    after = env_file.read_text(encoding="utf-8")
    assert after.startswith(before + "\n")
    assert after.count("PGPASSWORD=") == 1
    assert after.count("NIMBUS_PORT=") == 1
    assert "PGHOST=db\n" in after
