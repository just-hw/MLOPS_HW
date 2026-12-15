import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from agent.execution import io_timeout


def check_ready():
    try:
        with urlopen(qdrant_url() + "/readyz", timeout=1):
            pass
    except (URLError, TimeoutError) as error:
        raise RuntimeError("Qdrant не готов") from error


def qdrant_url():
    return os.environ.get("QDRANT_URL", "http://qdrant:6333").rstrip("/")


def ensure_collection(path, dimensions):
    if not request("GET", f"{path}/exists")["exists"]:
        try:
            request("PUT", path, {"vectors": {"size": dimensions, "distance": "Cosine"}})
        except RuntimeError:
            if not request("GET", f"{path}/exists")["exists"]:
                raise


def request(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    try:
        with urlopen(Request(qdrant_url() + path, data=data, headers=headers, method=method), timeout=io_timeout(10)) as response:
            return json.load(response)["result"]
    except HTTPError as error:
        raise RuntimeError(f"Qdrant: {method} {path} вернул HTTP {error.code}") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError("Qdrant недоступен") from error
