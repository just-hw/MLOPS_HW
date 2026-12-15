from contextvars import ContextVar
from hashlib import sha256
import json
import os
from time import monotonic


class ChatTrace:
    def __init__(self, transport):
        self.transport = transport
        self.started = monotonic()
        self.first_text_ms = None
        self.config_version = None
        self.events = []

    def elapsed_ms(self):
        return round((monotonic() - self.started) * 1000, 3)

    def set_config(self, config, prompt):
        model = config["model"]
        public_settings = {
            "config": config,
            "prompt": prompt,
            "chat_model": os.environ.get(model["chat_model_env"]),
            "embedding_model": os.environ.get(model["embedding_model_env"]),
        }
        self.config_version = sha256(json.dumps(public_settings, sort_keys=True).encode()).hexdigest()

    def event(self, stage, **details):
        self.events.append({"stage": stage, "at_ms": self.elapsed_ms(), **details})

    def text_ready(self, text):
        if self.first_text_ms is None and text.strip():
            self.first_text_ms = self.elapsed_ms()

    def tool_result(self, name, cached, output):
        data = output.get("data")
        summary = {}
        if name == "search_knowledge" and data is not None:
            summary["matches"] = [
                {field: row[field] for field in ("document_id", "version", "chunk_id")} for row in data
            ]
        elif name in {"list_tickets", "search_memory_facts"} and data is not None:
            summary["count"] = len(data)
        self.event("tool_result", name=name, status=output["status"], cached=cached, summary=summary)


current_trace = ContextVar("current_chat_trace", default=None)
