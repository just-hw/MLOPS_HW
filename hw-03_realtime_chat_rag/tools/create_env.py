import json
import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    state = json.loads((ROOT / "data/service_state.json").read_text(encoding="utf-8"))
    settings = dict(
        line.split("=", 1)
        for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    )
    settings["PGPASSWORD"] = secrets.token_hex(24)
    for identity in state["identities"]:
        name = f"NIMBUS_TOKEN_{identity['user_id'].upper()}"
        settings[name] = secrets.token_urlsafe(32)

    descriptor = os.open(ROOT / ".env", os.O_RDWR | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "r+", encoding="utf-8") as file:
        existing = file.read()
        keys = {
            line.split("=", 1)[0].strip().removeprefix("export ")
            for line in existing.splitlines()
            if "=" in line and not line.lstrip().startswith("#")
        }
        missing = {name: value for name, value in settings.items() if name not in keys}
        if missing:
            if existing and not existing.endswith("\n"):
                file.write("\n")
            for name, value in missing.items():
                file.write(f"{name}={value}\n")

    print("Добавлены недостающие настройки в .env" if missing else ".env уже настроен")


if __name__ == "__main__":
    main()
