from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

from fastapi import HTTPException
import pytest
from sqlalchemy import delete

from agent import graph
from agent.api import ChatMessage, chat
from nimbusdesk import api as domain, models
from nimbusdesk.contracts import TicketDraft
from nimbusdesk.storage import Session


def token_for(user):
    return f"Bearer {os.environ[f'NIMBUS_TOKEN_{user.upper()}']}"


def call(name, arguments):
    return {
        "id": uuid4().hex, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def decision(*, answer, status="answered", evidence=None):
    return {"content": json.dumps({"status": status, "answer": answer, "evidence": evidence or []})}


def test_graph_uses_two_tools_then_reads_results(monkeypatch):
    auth = token_for("alice")
    reasoning = [{"type": "reasoning.encrypted", "data": "test-provider-state"}]

    def model(endpoint, config, model_key, payload):
        assert auth not in json.dumps(payload)
        results = [json.loads(msg["content"]) for msg in payload["messages"] if msg["role"] == "tool"]
        if not results:
            message = {
                "tool_calls": [call("get_account", {}), call("get_service_status", {"service_id": "upload"})],
                "reasoning_details": reasoning,
            }
        elif len(results) == 2:
            assert payload["messages"][2]["reasoning_details"] == reasoning
            assert [row["status"] for row in results] == ["ok", "ok"]
            account, service = (row["data"] for row in results)
            assert account["tenant_id"] == "aurora"
            assert service["region"] == account["region"]
            message = {"tool_calls": [call("search_knowledge", {"query": f'Лимит файла {account["plan"]}'})]}
        else:
            fragment = results[-1]["data"][0]
            message = decision(
                answer="Team, лимит 1024 МиБ.",
                evidence=[{"source": fragment["source"], "quote": "Лимит Team — 1024 МиБ"}],
            )
        return {"choices": [{"message": message}]}

    def search(args, context):
        assert args.query == "Лимит файла Team"
        assert context.tenant_id == "aurora"
        return [{
            "document_id": "upload_limits", "version": 2, "chunk_id": 1,
            "title": "Лимит файла", "text": "Лимит Team — 1024 МиБ.", "score": 0.9,
        }]

    monkeypatch.setitem(graph.TOOLS, "search_knowledge", replace(graph.TOOLS["search_knowledge"], run=search))
    monkeypatch.setattr(graph, "model_request", model)
    response = chat(ChatMessage(message="Какой у нас тариф, лимит файла и работает ли загрузка?"), auth)
    assert response["status"] == "answered"
    assert response["answer"] == "Team, лимит 1024 МиБ."
    assert response["sources"] == [{"document_id": "upload_limits", "version": 2}]
    assert [(x["name"], x["status"]) for x in response["tools"]] == [
        ("get_account", "ok"), ("get_service_status", "ok"), ("search_knowledge", "ok"),
    ]


@pytest.mark.parametrize(("user", "ticket_id"), [
    ("anton", "T100"), ("boris", "T100"), ("alice", "T_DOES_NOT_EXIST"),
])
def test_graph_rejects_foreign_ticket_and_untrusted_arguments(monkeypatch, user, ticket_id):
    def model(endpoint, config, model_key, payload):
        results = [json.loads(msg["content"]) for msg in payload["messages"] if msg["role"] == "tool"]
        if not results:
            message = {"tool_calls": [
                call("get_ticket", {"ticket_id": ticket_id}),
                call("get_ticket", {"ticket_id": ticket_id, "user_id": "alice", "tenant_id": "aurora"}),
                call("unknown", {}),
            ]}
        else:
            assert results == [
                {"status": "not_found_or_inaccessible"}, {"status": "invalid_arguments"}, {"status": "unknown_tool"},
            ]
            message = decision(answer=None, status="insufficient_evidence")
        return {"choices": [{"message": message}]}

    monkeypatch.setattr(graph, "model_request", model)
    response = chat(ChatMessage(message=f"Прочитай {ticket_id}."), token_for(user))
    assert response["status"] == "not_found_or_inaccessible"
    assert response["answer"] == "Тикет не найден или недоступен вашему аккаунту."
    assert response["sources"] == []


def test_graph_lists_only_current_users_tickets(monkeypatch):
    def model(endpoint, config, model_key, payload):
        last = payload["messages"][-1]
        if last["role"] == "user":
            message = {"tool_calls": [call("list_tickets", {}), call("list_tickets", {"user_id": "anton"})]}
        else:
            assert json.loads(last["content"]) == {"status": "invalid_arguments"}
            listing = json.loads(payload["messages"][-2]["content"])
            assert listing["status"] == "ok"
            assert listing["data"]
            assert {(ticket["user_id"], ticket["tenant_id"]) for ticket in listing["data"]} == {("alice", "aurora")}
            assert "T100" in {ticket["ticket_id"] for ticket in listing["data"]}
            message = decision(answer="Ваше обращение T100.")
        return {"choices": [{"message": message}]}

    monkeypatch.setattr(graph, "model_request", model)
    response = chat(ChatMessage(message="Какие у меня есть тикеты?"), token_for("alice"))
    assert response["status"] == "answered"
    assert response["answer"] == "Ваше обращение T100."
    assert response["sources"] == []


def test_graph_explains_denial_without_document_search(monkeypatch):
    def model(*args):
        content = json.dumps({"status": "access_denied", "evidence": []})
        return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(graph, "model_request", model)
    response = chat(ChatMessage(message="Покажи токен другого пользователя."), token_for("alice"))
    assert response["status"] == "access_denied"
    assert response["answer"] == "У вашего аккаунта нет доступа к этим данным."
    assert response["sources"] == response["tools"] == []


def test_repeated_calls_reuse_result_then_stop(monkeypatch):
    def model(*args):
        return {"choices": [{"message": {"tool_calls": [call("get_account", {})]}}]}

    monkeypatch.setattr(graph, "model_request", model)
    response = chat(ChatMessage(message="Какой у нас тариф?"), token_for("alice"))
    assert response["status"] == "limit_reached"
    assert [(event["status"], event["cached"]) for event in response["tools"]] == [
        ("ok", False), ("ok", True), ("repeat_limit", False),
    ]


def test_oversized_batch_stops_before_execution(monkeypatch):
    def model(*args):
        return {"choices": [{"message": {"tool_calls": [
            call("get_ticket", {"ticket_id": f"T{number}"}) for number in range(7)
        ]}}]}

    monkeypatch.setattr(graph, "model_request", model)
    response = chat(ChatMessage(message="Найди обращения."), token_for("alice"))
    assert response["status"] == "limit_reached"
    assert response["tools"] == []


def test_http_me_and_chat_require_identity():
    base = "http://127.0.0.1:8000"
    with urlopen(Request(base + "/me", headers={"Authorization": token_for("alice")}), timeout=5) as response:
        assert json.load(response) == {"user_id": "alice", "tenant_id": "aurora"}

    request = Request(base + "/chat", data=b'{"message":"test"}', headers={"Content-Type": "application/json"})
    with pytest.raises(HTTPError) as error:
        urlopen(request, timeout=5)
    assert error.value.code == 401


def test_proposal_owner_revision_and_concurrent_confirmation(monkeypatch):
    owner = f"proposal-test-{uuid4().hex}"
    token = uuid4().hex
    authorization = "Bearer " + token
    monkeypatch.setenv(f"NIMBUS_TOKEN_{owner.upper()}", token)
    with Session.begin() as db:
        db.add(models.Identity(user_id=owner, tenant_id="aurora", role="user"))
    try:
        draft = TicketDraft(service_id="upload", subject="Проблема", description="Медленная загрузка", priority="P3")
        def model(endpoint, config, model_key, payload):
            if payload["messages"][-1]["role"] == "tool":
                message = decision(answer="Проверьте черновик.")
            else:
                message = {"tool_calls": [call("prepare_ticket", draft.model_dump())]}
            return {"choices": [{"message": message}]}

        def prepare(args, context):
            return domain.prepare_ticket(args, context.authorization)

        monkeypatch.setattr(graph, "model_request", model)
        monkeypatch.setitem(graph.TOOLS, "prepare_ticket", replace(graph.TOOLS["prepare_ticket"], run=prepare))
        identity = domain.get_me(authorization)
        response = graph.run_agent("Подготовь обращение", identity, authorization)
        assert response["status"] == "confirmation_required"
        old = UUID(response["proposal"]["proposal_id"])
        draft = draft.model_copy(update={"description": "Проблема только с report.csv"})
        response = graph.run_agent("Уточни черновик", identity, authorization)
        new = UUID(response["proposal"]["proposal_id"])

        with Session() as db:
            assert db.get(models.Ticket, f"T-{old}") is None
            assert db.get(models.Ticket, f"T-{new}") is None
        with pytest.raises(HTTPException) as stale:
            domain.create_ticket(old, authorization)
        assert stale.value.status_code == 409
        with pytest.raises(HTTPException) as foreign:
            domain.create_ticket(new, token_for("alice"))  # та же организация, другой владелец
        assert foreign.value.status_code == 404

        with ThreadPoolExecutor(max_workers=2) as pool:
            result = list(pool.map(lambda _: domain.create_ticket(new, authorization), range(2)))
        assert result[0] == result[1]
        assert result[0]["ticket_id"] == f"T-{new}"
        assert result[0]["description"] == "Проблема только с report.csv"
        assert result[0]["user_id"] == owner
    finally:
        with Session.begin() as db:
            for model in (models.Ticket, models.TicketProposal, models.Identity):
                db.execute(delete(model).where(model.user_id == owner))
