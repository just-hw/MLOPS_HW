from http.client import RemoteDisconnected
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import delete, select

from nimbusdesk import api, models
from nimbusdesk.storage import Session


def test_confirm_ticket_retry_after_lost_http_response(monkeypatch):
    user = f"retry-{uuid4().hex}"
    token = uuid4().hex
    monkeypatch.setenv(f"NIMBUS_TOKEN_{user.upper()}", token)
    headers = {"Authorization": f"Bearer {token}"}
    committed = []

    with Session.begin() as db:
        db.add(models.Identity(user_id=user, tenant_id="aurora", role="user"))
    try:
        with TestClient(api.app) as nimbusdesk:
            draft = nimbusdesk.post("/ticket-proposals", headers=headers, json={
                "service_id": "upload", "subject": "Сбой доставки ответа",
                "description": "Проверка повтора HTTP-запроса", "priority": "P3",
            })
            assert draft.status_code == 201
            proposal_id = UUID(draft.json()["proposal_id"])

            class Relay(BaseHTTPRequestHandler):
                def do_POST(self):
                    response = nimbusdesk.post(self.path, headers={"Authorization": self.headers["Authorization"]})
                    committed.append((response.status_code, response.json()))
                    if len(committed) == 1:
                        # NimbusDesk уже сохранил запись. Реле закрывает соединение без HTTP-ответа.
                        self.close_connection = True
                        return
                    self.send_response(response.status_code)
                    self.send_header("Content-Length", str(len(response.content)))
                    self.end_headers()
                    self.wfile.write(response.content)

            with ThreadingHTTPServer(("127.0.0.1", 0), Relay) as relay:
                thread = Thread(target=relay.serve_forever)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{relay.server_port}/ticket-proposals/{proposal_id}/confirm"
                    first_request_id = str(uuid4())
                    first_request = Request(url, method="POST", headers={**headers, "X-Request-ID": first_request_id})
                    with pytest.raises(RemoteDisconnected):
                        urlopen(first_request, timeout=5)
                    first_status, first = committed[0]
                    assert first_status == 200
                    with Session() as db:
                        ticket = db.get(models.Ticket, first["ticket_id"])
                        assert ticket is not None
                        assert db.get(models.TicketProposal, proposal_id).status == "confirmed"

                    retry_request_id = str(uuid4())
                    retry_request = Request(url, method="POST", headers={**headers, "X-Request-ID": retry_request_id})
                    with urlopen(retry_request, timeout=5) as response:
                        retry_status = response.status
                        retry = json.load(response)
                    assert retry == first
                    with Session() as db:
                        ids = db.scalars(select(models.Ticket.ticket_id).where(models.Ticket.user_id == user)).all()
                    assert ids == [first["ticket_id"]]
                    print(json.dumps({
                        "scenario": "ticket_confirmation_with_lost_response",
                        "proposal_id": str(proposal_id),
                        "events": [
                            {"stage": "ticket_committed", "request_id": first_request_id,
                             "domain_status": first_status, "ticket_id": first["ticket_id"]},
                            {"stage": "response_lost", "request_id": first_request_id, "client_status": "disconnected"},
                            {"stage": "retry_returned", "request_id": retry_request_id,
                             "http_status": retry_status, "ticket_id": retry["ticket_id"]},
                            {"stage": "storage_checked", "ticket_count": len(ids)},
                        ],
                    }))
                finally:
                    relay.shutdown()
                    thread.join(timeout=5)
    finally:
        with Session.begin() as db:
            for model in (models.Ticket, models.TicketProposal, models.Identity):
                db.execute(delete(model).where(model.user_id == user))
