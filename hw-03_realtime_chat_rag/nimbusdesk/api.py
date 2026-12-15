from contextlib import asynccontextmanager
import hmac
import os
from typing import Annotated
from uuid import UUID

from fastapi import FastAPI, Header, HTTPException
from sqlalchemy import literal, select
from sqlalchemy.exc import SQLAlchemyError

from nimbusdesk import models, tickets

from nimbusdesk.contracts import Account, CurrentUser, ServiceId, ServiceStatus, Ticket, TicketDraft, TicketId, TicketProposal
from nimbusdesk.storage import Session, initialize


@asynccontextmanager
async def lifespan(app):
    initialize()
    yield


app = FastAPI(title="NimbusDesk Domain API", lifespan=lifespan)
Authorization = Annotated[str | None, Header()]


def authenticated_identity(db, authorization):
    unauthorized = HTTPException(
        401, "invalid bearer token", headers={"WWW-Authenticate": "Bearer"}
    )
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token or not token.isascii():
        raise unauthorized

    for identity in db.scalars(select(models.Identity)):
        expected = os.environ.get(f"NIMBUS_TOKEN_{identity.user_id.upper()}")
        if expected and hmac.compare_digest(token.encode(), expected.encode()):
            return identity

    raise unauthorized


@app.get("/health")
def health():
    try:
        with Session() as db:
            db.scalar(select(literal(1)))
    except SQLAlchemyError as error:
        raise HTTPException(503, "database unavailable") from error
    return {"status": "ok"}


@app.get("/me")
def get_me(authorization: Authorization = None) -> CurrentUser:
    with Session() as db:
        identity = authenticated_identity(db, authorization)
        return {"user_id": identity.user_id, "tenant_id": identity.tenant_id}


@app.get("/account")
def account(authorization: Authorization = None) -> Account:
    with Session() as db:
        return authenticated_identity(db, authorization).account.data


@app.get("/services/{service_id}/status")
def service_status(service_id: ServiceId, authorization: Authorization = None) -> ServiceStatus:
    with Session() as db:
        identity = authenticated_identity(db, authorization)
        row = db.get(models.ServiceStatus, (service_id, identity.account.data["region"]))

    if row is None:
        raise HTTPException(404, "service status not found")
    return row.data


@app.get("/tickets")
def list_tickets(authorization: Authorization = None) -> list[Ticket]:
    with Session() as db:
        identity = authenticated_identity(db, authorization)
        return [row.data for row in db.scalars(tickets.visible_tickets(identity).order_by(models.Ticket.ticket_id))]


@app.get("/tickets/{ticket_id}")
def ticket(ticket_id: TicketId, authorization: Authorization = None) -> Ticket:
    with Session() as db:
        identity = authenticated_identity(db, authorization)
        row = db.scalar(tickets.visible_tickets(identity).where(models.Ticket.ticket_id == ticket_id))

    if row is None:
        raise HTTPException(404, "ticket not found")
    return row.data


@app.delete("/tickets/{ticket_id}", status_code=204)
def delete_ticket(ticket_id: TicketId, authorization: Authorization = None) -> None:
    with Session.begin() as db:
        identity = authenticated_identity(db, authorization)
        row = db.scalar(tickets.visible_tickets(identity).where(
            models.Ticket.ticket_id == ticket_id,
        ).with_for_update())
        if row is None:
            raise HTTPException(404, "ticket not found")
        row.data = {**row.data, "deleted": True}


@app.post("/ticket-proposals", status_code=201)
def prepare_ticket(draft: TicketDraft, authorization: Authorization = None) -> TicketProposal:
    with Session.begin() as db:
        return tickets.prepare(db, authenticated_identity(db, authorization), draft)


@app.post("/ticket-proposals/{proposal_id}/confirm")
def create_ticket(proposal_id: UUID, authorization: Authorization = None) -> Ticket:
    with Session.begin() as db:
        return tickets.confirm(db, authenticated_identity(db, authorization), proposal_id)
