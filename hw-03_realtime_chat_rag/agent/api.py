from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from pydantic import BaseModel, ConfigDict, StringConstraints
from sqlalchemy.exc import SQLAlchemyError

from agent import dialogs, memory
from agent.graph import load_config, run_agent
from agent.nimbusdesk_client import domain_get, domain_request
from agent.qdrant import check_ready
from agent.stream import stream_turn
from agent.tracing import ChatTrace, current_trace
from nimbusdesk.contracts import (
    Account, CurrentUser, ServiceId, ServiceStatus, Ticket, TicketDraft, TicketId, TicketProposal,
)

app = FastAPI(title="NimbusDesk Agent API")


def bearer_header(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Security(HTTPBearer(auto_error=False))
    ],
) -> str | None:
    if credentials is None:
        return None
    return f"{credentials.scheme} {credentials.credentials}"


Authorization = Annotated[str | None, Depends(bearer_header)]


@app.get("/health")
def health():
    domain_get("/health")
    try:
        check_ready()
    except RuntimeError as error:
        raise HTTPException(503, "Qdrant unavailable") from error
    return {"status": "ok", "domain": "ok", "postgresql": "ok", "qdrant": "ok"}


@app.get("/account")
def account(authorization: Authorization = None) -> Account:
    return domain_get("/account", authorization)


@app.get("/services/{service_id}/status")
def service_status(service_id: ServiceId, authorization: Authorization = None) -> ServiceStatus:
    return domain_get(f"/services/{service_id}/status", authorization, "service status not found")


@app.get("/tickets")
def list_tickets(authorization: Authorization = None) -> list[Ticket]:
    return domain_get("/tickets", authorization)


@app.delete("/tickets/{ticket_id}", status_code=204)
def delete_ticket(ticket_id: TicketId, authorization: Authorization = None) -> None:
    domain_request(f"/tickets/{ticket_id}", authorization, "ticket not found", method="DELETE")


@app.get("/tickets/{ticket_id}")
def ticket(ticket_id: TicketId, authorization: Authorization = None) -> Ticket:
    return domain_get(f"/tickets/{ticket_id}", authorization, "ticket not found")


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]


@app.get("/me")
def get_me(authorization: Authorization = None) -> CurrentUser:
    return domain_get("/me", authorization)


@app.post("/memory/facts", status_code=201)
def save_memory_fact(body: memory.FactInput, authorization: Authorization = None) -> memory.Fact:
    identity = get_me(authorization)
    try:
        return memory.save_fact(body.text, identity, load_config())
    except (RuntimeError, ValueError, KeyError, TypeError, SQLAlchemyError) as error:
        raise HTTPException(503, "Не удалось сохранить факт") from error


@app.get("/memory/facts")
def list_memory_facts(authorization: Authorization = None) -> list[memory.Fact]:
    identity = get_me(authorization)
    try:
        return memory.list_facts(identity)
    except SQLAlchemyError as error:
        raise HTTPException(503, "Память недоступна") from error


@app.delete("/memory/facts/{fact_id}", status_code=204)
def delete_memory_fact(fact_id: UUID, authorization: Authorization = None) -> None:
    identity = get_me(authorization)
    try:
        removed = memory.delete_fact(fact_id, identity, load_config())
    except SQLAlchemyError as error:
        raise HTTPException(503, "Не удалось удалить факт") from error
    except memory.VectorCleanupError as error:
        raise HTTPException(
            503, "Факт исключён из памяти. Повторите запрос для удаления вектора.",
        ) from error
    if not removed:
        raise HTTPException(404, "Факт не найден")


@app.post("/chat")
def chat(body: ChatMessage, authorization: Authorization = None):
    identity = get_me(authorization)
    try:
        return run_agent(body.message, identity, authorization)
    except SQLAlchemyError as error:
        raise HTTPException(503, "Память недоступна") from error
    except (RuntimeError, ValueError, KeyError, TypeError) as error:
        raise HTTPException(503, "Модель или конфигурация агента недоступна") from error


@app.get("/dialogs")
def list_dialogs(authorization: Authorization = None) -> list[dialogs.DialogInfo]:
    return dialogs.list_dialogs(get_me(authorization))


@app.post("/dialogs", status_code=201)
def create_dialog(authorization: Authorization = None) -> dialogs.DialogInfo:
    return dialogs.create_dialog(get_me(authorization))


@app.get("/dialogs/{dialog_id}/messages")
def list_turns(dialog_id: UUID, authorization: Authorization = None) -> list[dialogs.Turn]:
    return dialogs.list_turns(dialog_id, get_me(authorization))


@app.post("/dialogs/{dialog_id}/messages", status_code=201)
def send_turn(dialog_id: UUID, body: ChatMessage, authorization: Authorization = None) -> dialogs.Turn:
    identity = get_me(authorization)
    trace = ChatTrace("json")
    request_id, history = dialogs.start_request(dialog_id, identity, body.message, trace=trace)
    marker = current_trace.set(trace)
    result = None
    try:
        result = run_agent(body.message, identity, authorization, history=history)
        if result["status"] == "dependency_error":
            result = None
            raise HTTPException(503, "Модель или один из сервисов временно недоступны")
        trace.text_ready(result["answer"])
    except (RuntimeError, ValueError, KeyError, TypeError, SQLAlchemyError) as error:
        raise HTTPException(503, "Не удалось получить ответ") from error
    finally:
        current_trace.reset(marker)
        turn = dialogs.finish_request(request_id, result, trace=trace)

    if turn["status"] != "completed":
        raise HTTPException(409, "Время обработки запроса истекло")
    return turn


@app.post("/dialogs/{dialog_id}/messages/stream", response_class=StreamingResponse,
          responses={200: {"content": {"text/event-stream": {}}}})
def stream_message(dialog_id: UUID, body: ChatMessage, request: Request, authorization: Authorization = None):
    identity = get_me(authorization)
    trace = ChatTrace("sse")
    seconds = load_config()["agent"]["timeout_seconds"]
    request_id, history = dialogs.start_request(dialog_id, identity, body.message, trace=trace)
    return StreamingResponse(
        stream_turn(request, request_id, body.message, identity, authorization, history, seconds, trace=trace),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/ticket-proposals", status_code=201)
def prepare_ticket(draft: TicketDraft, authorization: Authorization = None) -> TicketProposal:
    return domain_request(
        "/ticket-proposals", authorization, "service not found", method="POST", body=draft.model_dump(),
    )


@app.post("/ticket-proposals/{proposal_id}/confirm")
def create_ticket(proposal_id: UUID, authorization: Authorization = None) -> Ticket:
    return domain_request(
        f"/ticket-proposals/{proposal_id}/confirm", authorization, "proposal not found", method="POST",
    )
