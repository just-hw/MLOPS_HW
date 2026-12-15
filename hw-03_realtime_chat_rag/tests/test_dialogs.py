from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from threading import Event
from urllib.error import HTTPError
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from sqlalchemy import delete

from agent import api, graph, nimbusdesk_client
from nimbusdesk import api as domain
from nimbusdesk.models import ChatRequest, Dialog, Identity, Ticket, TicketProposal
from nimbusdesk.storage import Session
from tests.test_agent_graph import decision, token_for


def test_dialogs_keep_separate_history_and_reject_concurrent_turns(monkeypatch):
    running = Event()
    release = Event()
    opened = []

    def model(endpoint, config, model_key, payload):
        messages = payload["messages"]
        question = json.loads(messages[-1]["content"])["question"]
        if question == "Первый вопрос":
            running.set()
            assert release.wait(5)
        elif question == "Вопрос с ошибкой":
            raise RuntimeError("model unavailable")
        elif question == "Продолжение":
            assert messages[1]["content"] == "Первый вопрос"
            assert messages[2]["content"] == "Ответ на: Первый вопрос"
            assert len(messages) == 4
        elif question == "Проверка окна":
            assert [message["content"] for message in messages[1:-1]] == [
                line for number in range(1, 6)
                for line in (f"Реплика {number}", f"Ответ на: Реплика {number}")
            ]
        elif question.startswith("Реплика"):
            assert len(messages) <= 12
        else:
            assert len(messages) == 2
        return {"choices": [{"message": decision(answer=f"Ответ на: {question}", status="needs_clarification")}]}

    monkeypatch.setattr(graph, "model_request", model)
    monkeypatch.setattr(graph, "relevant_facts", lambda *args, **kwargs: [])
    alice = {"Authorization": token_for("alice")}
    anton = {"Authorization": token_for("anton")}

    try:
        with TestClient(api.app) as client:
            for _ in range(2):
                response = client.post("/dialogs", headers=alice)
                assert response.status_code == 201, response.text
                opened.append(UUID(response.json()["dialog_id"]))
            first, second = [f"/dialogs/{dialog_id}/messages" for dialog_id in opened]
            visible = {item["dialog_id"] for item in client.get("/dialogs", headers=alice).json()}
            assert visible.issuperset(map(str, opened))
            assert client.get(first, headers=anton).status_code == 404
            assert client.post(first, headers=anton, json={"message": "Чужой чат"}).status_code == 404

            with ThreadPoolExecutor() as pool:
                pending = pool.submit(client.post, first, headers=alice, json={"message": "Первый вопрос"})
                try:
                    assert running.wait(5)
                    state = client.get(first, headers=alice).json()
                    assert [(row["status"], row["result"]) for row in state] == [("running", None)]
                    assert client.post(first, headers=alice, json={"message": "Конфликт"}).status_code == 409
                    assert client.post(second, headers=alice, json={"message": "Отдельный чат"}).status_code == 201
                finally:
                    release.set()
                assert pending.result(timeout=5).status_code == 201

            assert client.post(first, headers=alice, json={"message": "Вопрос с ошибкой"}).status_code == 503
            assert client.post(first, headers=alice, json={"message": "Продолжение"}).status_code == 201
            assert [row["status"] for row in client.get(first, headers=alice).json()] == [
                "completed", "failed", "completed",
            ]
            assert len(client.get(second, headers=alice).json()) == 1
            for number in range(6):
                assert client.post(first, headers=alice, json={"message": f"Реплика {number}"}).status_code == 201
            assert client.post(first, headers=alice, json={"message": "Проверка окна"}).status_code == 201
            assert len(client.get(first, headers=alice).json()) == 10
    finally:
        with Session.begin() as db:
            db.execute(delete(ChatRequest).where(ChatRequest.dialog_id.in_(opened)))
            db.execute(delete(Dialog).where(Dialog.dialog_id.in_(opened)))


def test_ticket_draft_confirm_and_delete_are_owner_scoped(monkeypatch):
    user = f"ticket-test-{uuid4().hex}"
    token = uuid4().hex
    monkeypatch.setenv(f"NIMBUS_TOKEN_{user.upper()}", token)
    owner = {"Authorization": f"Bearer {token}"}
    anton = {"Authorization": token_for("anton")}
    proposal_id = None
    ticket_id = None
    with Session.begin() as db:
        db.add(Identity(user_id=user, tenant_id="aurora", role="user"))
    try:
        with TestClient(domain.app) as domain_client, TestClient(api.app) as client:
            def send_to_domain(request, timeout):
                response = domain_client.request(
                    request.get_method(), urlsplit(request.full_url).path,
                    content=request.data, headers=dict(request.header_items()),
                )
                body = BytesIO(response.content)
                if response.status_code >= 400:
                    raise HTTPError(request.full_url, response.status_code, response.reason_phrase, None, body)
                body.status = response.status_code
                return body

            monkeypatch.setattr(nimbusdesk_client, "urlopen", send_to_domain)
            response = client.post("/ticket-proposals", headers=owner, json={
                "service_id": "upload", "subject": "Проверка веб-интерфейса",
                "description": "Учебное обращение", "priority": "P3",
            })
            assert response.status_code == 201, response.text
            proposal_id = response.json()["proposal_id"]
            path = f"/ticket-proposals/{proposal_id}/confirm"
            assert client.post(path, headers=anton).status_code == 404
            response = client.post(path, headers=owner)
            assert response.status_code == 200, response.text
            ticket_id = response.json()["ticket_id"]
            assert ticket_id in {row["ticket_id"] for row in client.get("/tickets", headers=owner).json()}
            assert ticket_id not in {row["ticket_id"] for row in client.get("/tickets", headers=anton).json()}
            assert client.delete(f"/tickets/{ticket_id}", headers=anton).status_code == 404
            assert client.delete(f"/tickets/{ticket_id}", headers=owner).status_code == 204
            assert client.get(f"/tickets/{ticket_id}", headers=owner).status_code == 404
            assert ticket_id not in {row["ticket_id"] for row in client.get("/tickets", headers=owner).json()}
    finally:
        with Session.begin() as db:
            if ticket_id:
                db.execute(delete(Ticket).where(Ticket.ticket_id == ticket_id))
            if proposal_id:
                db.execute(delete(TicketProposal).where(TicketProposal.proposal_id == UUID(proposal_id)))
            db.execute(delete(Identity).where(Identity.user_id == user))
