import asyncio
from contextlib import contextmanager
from dataclasses import replace
import json
from time import sleep
from uuid import UUID

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import delete

from agent import api, graph, model_client
from agent.execution import active
from agent.stream import stream_turn
from agent.tracing import ChatTrace
from nimbusdesk.models import ChatRequest, Dialog
from nimbusdesk.storage import Session
from tests.test_agent_graph import call, token_for
from tools.trace_report import load_traces, summarize


@pytest.fixture
def saved_chat(monkeypatch):
    monkeypatch.setattr(graph, "relevant_facts", lambda *args: [])
    auth = token_for("alice")
    with TestClient(api.app) as client:
        headers = {"Authorization": auth}
        response = client.post("/dialogs", headers=headers)
        assert response.status_code == 201
        dialog_id = UUID(response.json()["dialog_id"])
        try:
            yield client, headers, dialog_id
        finally:
            with Session.begin() as db:
                db.execute(delete(ChatRequest).where(ChatRequest.dialog_id == dialog_id))
                db.execute(delete(Dialog).where(Dialog.dialog_id == dialog_id))


def test_stream_sends_tool_updates_and_validated_deltas(saved_chat, monkeypatch):
    client, headers, dialog_id = saved_chat

    def packet(delta=None, finish=None):
        data = {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
        return b"data: " + json.dumps(data).encode() + b"\n"

    @contextmanager
    def connect(endpoint, config, model_key, payload):
        assert payload["stream"] is True
        if payload["messages"][-1]["role"] == "user":
            yield [
                packet({"tool_calls": [{"index": 0, "id": "tool-1", "function": {"name": "get_account", "arguments": "{"}}]}),
                packet({"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]}),
                packet(finish="tool_calls"),
                b"data: [DONE]\n",
            ]
        else:
            assert json.loads(payload["messages"][-1]["content"])["data"]["tenant_id"] == "aurora"
            yield [
                packet({"content": '{"status":"answered","evidence":[]}\nВаш'}),
                packet({"content": " тариф — Team."}),
                packet(finish="stop"),
                b"data: [DONE]\n",
            ]

    monkeypatch.setattr(model_client, "model_connection", connect)
    path = f"/dialogs/{dialog_id}/messages"
    response = client.post(path + "/stream", json={"message": "Какой у нас тариф?"}, headers=headers)
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
    events = [
        (frame.splitlines()[0][7:], json.loads(frame.splitlines()[1][6:]))
        for frame in response.text.strip().split("\n\n")
    ]
    assert [event for event, _ in events] == ["status", "progress", "progress", "progress", "progress", "text", "text", "done"]
    assert events[2][1]["name"] == "get_account"
    assert [data["delta"] for event, data in events if event == "text"] == ["Ваш", " тариф — Team."]
    assert events[-1][1]["status"] == "completed"
    assert events[-1][1]["result"]["answer"] == "Ваш тариф — Team."
    turns = client.get(path, headers=headers).json()
    assert {data["request_id"] for _, data in events} == {turns[0]["request_id"]}
    assert turns[0]["result"] == events[-1][1]["result"]
    request_id = UUID(turns[0]["request_id"])
    row = load_traces([request_id])[request_id]
    assert row["dialog_id"] == str(dialog_id)
    assert (row["user_id"], row["tenant_id"], row["transport"]) == ("alice", "aurora", "sse")
    assert len(row["config_version"]) == 64
    assert 0 <= row["first_text_ms"] <= row["duration_ms"]
    assert row["status"] == "completed" and row["outcome"] == "answered"
    assert [entry["stage"] for entry in row["events"]] == [
        "memory_start", "memory_result", "model_start", "model_result", "tool_start", "tool_result",
        "model_start", "model_result", "finished",
    ]
    assert row["events"][5]["name"] == "get_account" and row["events"][5]["status"] == "ok"
    assert headers["Authorization"] not in json.dumps(row)
    assert "Ваш тариф" not in json.dumps(row, ensure_ascii=False)
    assert summarize([row])["error_rate"] == 0


@pytest.mark.parametrize(("include_account", "quote", "expected_status"), [
    (False, None, "insufficient_evidence"),
    (True, None, "insufficient_evidence"),
    (True, "Лимит Team — 512 МиБ.", "insufficient_evidence"),
    (True, "Лимит Team — 1024 МиБ.", "answered"),
])
def test_stream_requires_verified_evidence_after_document_search(
    saved_chat, monkeypatch, include_account, quote, expected_status,
):
    client, headers, dialog_id = saved_chat
    answer = "Максимальный размер файла — 1024 МиБ."
    fragment = {
        "document_id": "upload_limits", "version": 2, "chunk_id": 1,
        "title": "Лимит файла", "text": "Лимит Team — 1024 МиБ.", "score": 0.9,
    }
    search_tool = graph.TOOLS["search_knowledge"]
    monkeypatch.setitem(graph.TOOLS, "search_knowledge", replace(search_tool, run=lambda args, context: [fragment]))

    def complete(config, payload, on_text):
        if payload["messages"][-1]["role"] == "user":
            calls = [call("search_knowledge", {"query": "Лимит файла Team"})]
            if include_account:
                calls.append(call("get_account", {}))
            return {"tool_calls": calls}
        evidence = [{"source": 1, "quote": quote}] if quote is not None else []
        header = json.dumps({"status": "answered", "evidence": evidence}) + "\n"
        on_text(header)
        on_text(answer)
        return {"content": header + answer}

    monkeypatch.setattr(graph, "stream_completion", complete)
    path = f"/dialogs/{dialog_id}/messages"
    response = client.post(path + "/stream", json={"message": "Какой лимит файла на Team?"}, headers=headers)
    assert response.status_code == 200
    events = [
        (frame.splitlines()[0][7:], json.loads(frame.splitlines()[1][6:]))
        for frame in response.text.strip().split("\n\n")
    ]
    event, terminal = events[-1]
    result = terminal["result"]
    assert event == "done" and result["status"] == expected_status
    if expected_status == "answered":
        assert result["answer"] == answer
        assert result["sources"] == [{"document_id": "upload_limits", "version": 2}]
    else:
        assert result["answer"] != answer
        assert result["sources"] == []
    assert [data["delta"] for event, data in events if event == "text"] == [result["answer"]]
    assert client.get(path, headers=headers).json()[0]["result"] == result


@pytest.mark.parametrize("failure", ["timed_out", "dependency_error"])
def test_failed_stream_is_not_a_completed_turn(saved_chat, monkeypatch, failure):
    client, headers, dialog_id = saved_chat
    config = api.load_config()
    config["agent"]["timeout_seconds"] = 0.1 if failure == "timed_out" else 60
    monkeypatch.setattr(api, "load_config", lambda: config)

    def complete(*args):
        if failure == "timed_out":
            sleep(0.2)
            active.get().remaining()
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(graph, "stream_completion", complete)
    path = f"/dialogs/{dialog_id}/messages"
    response = client.post(path + "/stream", json={"message": "Какой у нас тариф?"}, headers=headers)
    assert response.status_code == 200
    assert "event: done" in response.text
    assert f'"status": "{failure}"' in response.text
    assert "event: text" not in response.text
    turns = client.get(path, headers=headers).json()
    assert turns[0]["status"] == failure and turns[0]["result"] is None
    request_id = UUID(turns[0]["request_id"])
    row = load_traces([request_id])[request_id]
    assert row["status"] == failure and row["first_text_ms"] is None
    assert row["duration_ms"] > 0
    summary = summarize([row])
    assert summary["first_text_median_ms"] is None and summary["error_rate"] == 1


def test_disconnect_stops_graph_before_next_tool(saved_chat, monkeypatch):
    client, headers, dialog_id = saved_chat
    identity = api.get_me(headers["Authorization"])
    trace = ChatTrace("sse")
    request_id, history = api.dialogs.start_request(dialog_id, identity, "Покажи аккаунт", trace=trace)

    class ClientConnection:
        disconnected = False

        async def is_disconnected(self):
            return self.disconnected

    def complete(*args):
        for _ in range(50):
            active.get().remaining()
            sleep(0.02)
        pytest.fail("Graph continued after disconnect")

    monkeypatch.setattr(graph, "stream_completion", complete)

    async def disconnect():
        request = ClientConnection()
        async for event in stream_turn(request, request_id, "Покажи аккаунт", identity, headers["Authorization"], history, 10, trace=trace):
            if event.startswith("event: progress"):
                request.disconnected = True

    asyncio.run(disconnect())
    turns = client.get(f"/dialogs/{dialog_id}/messages", headers=headers).json()
    assert turns[0]["status"] == "cancelled" and turns[0]["result"] is None
    row = load_traces([request_id])[request_id]
    summary = summarize([row])
    assert summary["cancelled"] == 1 and summary["eligible"] == 0 and summary["error_rate"] is None
