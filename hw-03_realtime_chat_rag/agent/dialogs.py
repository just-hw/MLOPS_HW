from datetime import datetime, timedelta
from typing import Literal, TypedDict
from uuid import UUID, uuid4

from fastapi import HTTPException
from sqlalchemy import func, select, update

from nimbusdesk.contracts import CurrentUser
from agent.tracing import ChatTrace
from nimbusdesk.models import ChatRequest, ChatRequestTrace, Dialog
from nimbusdesk.storage import Session

REQUEST_WINDOW = timedelta(minutes=10)
HISTORY_MESSAGES = 10


class DialogInfo(TypedDict):
    dialog_id: UUID
    created_at: datetime
    title: str


class Turn(TypedDict):
    request_id: UUID
    question: str
    status: Literal["running", "completed", "failed", "timed_out", "dependency_error", "cancelled"]
    result: dict | None


def require_dialog(db, dialog_id: UUID, identity: CurrentUser, *, lock=False) -> Dialog:
    query = select(Dialog).where(Dialog.dialog_id == dialog_id, Dialog.user_id == identity["user_id"])
    row = db.scalar(query.with_for_update() if lock else query)
    if row is None:
        raise HTTPException(404, "Диалог не найден")
    return row


def create_dialog(identity: CurrentUser) -> DialogInfo:
    with Session.begin() as db:
        row = Dialog(dialog_id=uuid4(), user_id=identity["user_id"])
        db.add(row)
        db.flush()
        return {"dialog_id": row.dialog_id, "created_at": row.created_at, "title": "Новый чат"}


def list_dialogs(identity: CurrentUser) -> list[DialogInfo]:
    first_question = select(ChatRequest.question).where(
        ChatRequest.dialog_id == Dialog.dialog_id,
        ChatRequest.tenant_id == identity["tenant_id"],
    ).order_by(ChatRequest.created_at, ChatRequest.request_id).limit(1).scalar_subquery()
    with Session() as db:
        rows = db.execute(select(Dialog.dialog_id, Dialog.created_at, first_question).where(
            Dialog.user_id == identity["user_id"],
        ).order_by(Dialog.created_at.desc(), Dialog.dialog_id.desc()))
        return [
            {"dialog_id": dialog_id, "created_at": created_at, "title": question[:60] if question else "Новый чат"}
            for dialog_id, created_at, question in rows
        ]


def expire_requests(db, dialog_id: UUID):
    db.execute(update(ChatRequest).where(
        ChatRequest.dialog_id == dialog_id,
        ChatRequest.status == "running",
        ChatRequest.created_at <= func.now() - REQUEST_WINDOW,
    ).values(status="timed_out"))


def turn_view(row: ChatRequest) -> Turn:
    return {"request_id": row.request_id, "question": row.question, "status": row.status, "result": row.result}


def list_turns(dialog_id: UUID, identity: CurrentUser) -> list[Turn]:
    with Session.begin() as db:
        require_dialog(db, dialog_id, identity)
        expire_requests(db, dialog_id)
        rows = db.scalars(select(ChatRequest).where(
            ChatRequest.dialog_id == dialog_id,
            ChatRequest.tenant_id == identity["tenant_id"],
        ).order_by(ChatRequest.created_at, ChatRequest.request_id))
        return [turn_view(row) for row in rows]


def start_request(dialog_id: UUID, identity: CurrentUser, question: str, *, trace: ChatTrace | None = None):
    with Session.begin() as db:
        # Блокировка строки нужна только для регистрации запроса, пока другой процесс
        # не может зарегистрировать второй активный запрос того же диалога.
        require_dialog(db, dialog_id, identity, lock=True)
        expire_requests(db, dialog_id)
        running = db.scalar(select(ChatRequest.request_id).where(
            ChatRequest.dialog_id == dialog_id, ChatRequest.status == "running",
        ).limit(1))
        if running is not None:
            raise HTTPException(409, "В этом чате уже выполняется запрос")

        previous = db.scalars(select(ChatRequest).where(
            ChatRequest.dialog_id == dialog_id,
            ChatRequest.tenant_id == identity["tenant_id"],
            ChatRequest.status == "completed",
        ).order_by(ChatRequest.created_at.desc(), ChatRequest.request_id.desc()).limit(HISTORY_MESSAGES // 2)).all()
        history = []
        for turn in reversed(previous):
            history.extend([
                {"role": "user", "content": turn.question},
                {"role": "assistant", "content": turn.result["answer"]},
            ])

        request_id = uuid4()
        db.add(ChatRequest(
            request_id=request_id, dialog_id=dialog_id, tenant_id=identity["tenant_id"],
            question=question, status="running",
        ))
        if trace is not None:
            db.flush()
            db.add(ChatRequestTrace(request_id=request_id, transport=trace.transport, details={}))
        return request_id, history


def finish_request(request_id: UUID, result: dict | None, *, failure_status="failed", trace: ChatTrace | None = None) -> Turn:
    with Session.begin() as db:
        row = db.scalar(select(ChatRequest).where(ChatRequest.request_id == request_id).with_for_update())
        if row.status != "running":
            raise HTTPException(409, "Время обработки запроса истекло")
        if row.created_at <= db.scalar(select(func.now())) - REQUEST_WINDOW:
            row.status = "timed_out"
        elif result is None:
            row.status = failure_status
        else:
            row.status = "completed"
            row.result = result
        if trace is not None:
            stored = db.get(ChatRequestTrace, request_id)
            trace.event("finished", status=row.status, outcome=row.result["status"] if row.result else None)
            stored.config_version = trace.config_version
            stored.first_text_ms = trace.first_text_ms
            stored.duration_ms = trace.elapsed_ms()
            stored.details = {"events": trace.events, "sources": row.result["sources"] if row.result else []}
        return turn_view(row)
