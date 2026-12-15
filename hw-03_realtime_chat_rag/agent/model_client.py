import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from contextlib import contextmanager

from agent.execution import io_timeout


@contextmanager
def model_connection(endpoint, config, model_key, payload):
    base_url_env = config["base_url_env"]
    model_env = config[model_key]
    base_url = os.environ.get(base_url_env)
    model = os.environ.get(model_env)
    missing = [key for key, value in ((base_url_env, base_url), (model_env, model)) if not value]
    if missing:
        raise ValueError(f"Заполни переменные: {', '.join(missing)}")

    headers = {"Content-Type": "application/json"}
    if api_key := os.environ.get(config["api_key_env"]):
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(
        base_url.rstrip("/") + endpoint,
        data=json.dumps({"model": model, **payload}).encode(),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=io_timeout(30)) as response:
            yield response
    except HTTPError as error:
        raise RuntimeError(f"Сервис модели вернул HTTP {error.code} для {endpoint}") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f"Сервис модели недоступен для {endpoint}") from error


def model_request(endpoint, config, model_key, payload):
    with model_connection(endpoint, config, model_key, payload) as response:
        return json.load(response)


def stream_completion(config, payload, on_text):
    message = {"content": ""}
    calls = {}
    reasoning = {}
    finish = None
    with model_connection("/chat/completions", config, "chat_model_env", {**payload, "stream": True}) as response:
        for line in response:
            io_timeout(30)
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise RuntimeError("Ошибка потокового ответа модели")
            for choice in chunk.get("choices", []):
                if choice.get("index", 0) != 0:
                    continue
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                if content := delta.get("content"):
                    message["content"] += content
                    on_text(content)
                for part in delta.get("tool_calls") or []:
                    call = calls.setdefault(part["index"], {"type": "function", "function": {}})
                    if part.get("id"):
                        call["id"] = part["id"]
                    for field, value in (part.get("function") or {}).items():
                        if value is not None:
                            call["function"][field] = call["function"].get(field, "") + value
                for part in delta.get("reasoning_details") or []:
                    key = (part.get("index"), part.get("type"))
                    item = reasoning.setdefault(key, {})
                    for field, value in part.items():
                        if value is not None:
                            if field in {"text", "summary", "data", "signature"}:
                                value = item.get(field, "") + value
                            item[field] = value
    if finish not in {"stop", "tool_calls"} or (finish == "tool_calls" and not calls):
        raise RuntimeError("Потоковый ответ модели прерван")
    if calls:
        message["tool_calls"] = [call for _, call in sorted(calls.items())]
        message["content"] = message["content"] or None
    if reasoning:
        message["reasoning_details"] = list(reasoning.values())
    return message
