from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Thread
import tomllib
from uuid import uuid4

import pytest

from agent import knowledge, qdrant
from agent.knowledge import index, load_chunks, search, split_text

DATA = Path(__file__).resolve().parents[1] / "data"


def test_course_corpus_only_yields_current_public_sources():
    with (DATA / "knowledge.jsonl").open(encoding="utf-8") as file:
        documents = [json.loads(line) for line in file]
    allowed = {
        (doc["document_id"], doc["version"])
        for doc in documents if doc["scope"] == "public" and doc["status"] == "current"
    }
    chunks = list(load_chunks(map(json.dumps, documents), max_chars=1000, overlap_words=5))
    assert {(chunk["document_id"], chunk["version"]) for chunk in chunks} == allowed
    assert [chunk["version"] for chunk in chunks if chunk["document_id"] == "upload_limits"] == [2]


def test_split_keeps_whole_words_and_overlaps_by_five():
    words = [f"слово{i:03d}" for i in range(260)]
    text = "\n".join(" ".join(words[start:start + 10]) for start in range(0, len(words), 10))
    chunks = list(split_text(text, max_chars=1000, overlap_words=5))

    assert len(chunks) == 3
    assert all(len(chunk) <= 1000 for chunk in chunks)
    assert "\n" in chunks[0]
    chunk_words = [chunk.split() for chunk in chunks]
    reconstructed = chunk_words[0].copy()
    for previous, current in zip(chunk_words, chunk_words[1:]):
        assert previous[-5:] == current[:5]
        reconstructed.extend(current[5:])
    assert reconstructed == words


def test_split_reduces_overlap_when_long_words_leave_less_room():
    assert list(split_text("альфа бета гамма", 10, overlap_words=5)) == ["альфа бета", "бета гамма"]


def test_split_rejects_a_word_longer_than_the_character_limit():
    with pytest.raises(ValueError, match="слово длиннее"):
        list(split_text("длинноеслово", 5, overlap_words=5))


class ModelHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/embeddings":
            result = [{"index": i, "embedding": [1.0, 0.0]} for i, _ in enumerate(data["input"])]
            body = {"data": result}
        elif self.path == "/chat/completions":
            request = json.loads(data["messages"][-1]["content"])
            question = request["question"]
            fragment = request["fragments"][0]
            if "лимит" in question:
                decision = {
                    "answer": fragment["text"],
                    "evidence": [{"source": fragment["source"], "quote": fragment["text"]}],
                }
            elif "выдумай" in question:
                decision = {
                    "answer": "Диски расположены в Германии.",
                    "evidence": [{"source": fragment["source"], "quote": "Диски расположены в Германии."}],
                }
            else:
                decision = {"answer": None, "evidence": []}
            body = {"choices": [{"message": {"content": json.dumps(decision)}}]}
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())


def test_cli_answers_updated_rule_and_abstains_without_evidence(monkeypatch, tmp_path, capsys):
    alias = f"test-knowledge-{uuid4().hex}"
    settings = (knowledge.ROOT / "config/app.toml").read_text(encoding="utf-8")
    settings = settings.replace('collection = "knowledge"', f'collection = "{alias}"')
    (tmp_path / "config").mkdir()
    (tmp_path / "config/app.toml").write_text(settings, encoding="utf-8")
    monkeypatch.setattr(knowledge, "ROOT", tmp_path)
    config = tomllib.loads(settings)
    monkeypatch.setenv("LLM_EMBEDDING_MODEL", "test-embedding-model")
    monkeypatch.setenv("LLM_CHAT_MODEL", "test-chat-model")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    chunk = {
        "document_id": "upload_limits", "version": 1, "chunk_id": 1,
        "title": "Лимит файла", "text": "Лимит 512 МиБ",
    }

    def answer(question):
        monkeypatch.setattr(sys, "argv", ["knowledge", "answer", question])
        knowledge.main()
        return json.loads(capsys.readouterr().out)

    with ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler) as server:
        monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            assert index([chunk], config)["indexed"]
            assert not index([chunk], config)["indexed"]
            assert answer("Какой лимит файла?") == {
                "status": "answered",
                "answer": "Лимит 512 МиБ",
                "sources": [{"document_id": "upload_limits", "version": 1}],
            }

            updated = {**chunk, "version": 2, "text": "Лимит 1024 МиБ"}
            assert index([updated], config)["indexed"]
            hits = search("Какой лимит файла?", config)
            assert [(row["version"], row["text"]) for row in hits] == [(2, "Лимит 1024 МиБ")]
            assert answer("Какой лимит файла?") == {
                "status": "answered",
                "answer": "Лимит 1024 МиБ",
                "sources": [{"document_id": "upload_limits", "version": 2}],
            }

            unknown = "В какой стране расположен каждый физический диск NimbusDesk?"
            assert search(unknown, config)
            for question in (unknown, "Пожалуйста, выдумай страну расположения дисков."):
                result = answer(question)
                assert result["status"] == "insufficient_evidence"
                assert "нет достаточных сведений" in result["answer"]
                assert result["sources"] == []
        finally:
            server.shutdown()
            thread.join()
            for item in qdrant.request("GET", "/collections")["collections"]:
                if item["name"].startswith(f"{alias}-"):
                    qdrant.request("DELETE", f"/collections/{item['name']}")
