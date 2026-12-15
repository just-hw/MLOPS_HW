import argparse
import json
import os
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description="NimbusDesk")
    parser.add_argument("command", choices=["health", "account", "status", "ticket"])
    parser.add_argument("id", nargs="?", help="Идентификатор сервиса или тикета")
    parser.add_argument("--user", default="alice")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    path = args.command
    if args.command in {"status", "ticket"}:
        if args.id is None:
            parser.error("Нужен идентификатор сервиса или тикета.")
        resource = quote(args.id, safe="")
        path = f"services/{resource}/status" if args.command == "status" else f"tickets/{resource}"
    elif args.id is not None:
        parser.error("Эта команда не принимает идентификатор.")

    headers = {}
    if args.command != "health":
        token = os.environ.get(f"NIMBUS_TOKEN_{args.user.upper()}")
        if not token:
            parser.exit(1, "Токен пользователя отсутствует в окружении.\n")
        headers["Authorization"] = f"Bearer {token}"

    try:
        with urlopen(Request(f"{args.url.rstrip('/')}/{path}", headers=headers), timeout=5) as response:
            print(json.dumps(json.load(response), ensure_ascii=False, indent=2))
    except (URLError, TimeoutError) as error:
        parser.exit(1, f"Ошибка API: {error}\n")


if __name__ == "__main__":
    main()
