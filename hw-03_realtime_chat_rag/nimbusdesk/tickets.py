from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy import select, update

from nimbusdesk import models


def visible_tickets(identity):
    return select(models.Ticket).where(
        models.Ticket.user_id == identity.user_id,
        models.Ticket.tenant_id == identity.tenant_id,
        models.Ticket.data["deleted"].astext.is_distinct_from("true"),
    )


def lock_identity(db, identity):
    # Все изменения предложений одного пользователя выполняются последовательно.
    db.scalar(select(models.Identity).where(
        models.Identity.user_id == identity.user_id,
    ).with_for_update())


def prepare(db, identity, draft):
    lock_identity(db, identity)
    if db.get(models.ServiceStatus, (draft.service_id, identity.account.data["region"])) is None:
        raise HTTPException(404, "service not found")

    db.execute(update(models.TicketProposal).where(
        models.TicketProposal.user_id == identity.user_id,
        models.TicketProposal.tenant_id == identity.tenant_id,
        models.TicketProposal.status == "pending",
    ).values(status="superseded"))
    proposal = models.TicketProposal(
        proposal_id=uuid4(), user_id=identity.user_id, tenant_id=identity.tenant_id,
        status="pending", data=draft.model_dump(),
    )
    db.add(proposal)
    return {"proposal_id": str(proposal.proposal_id), **proposal.data}


def confirm(db, identity, proposal_id):
    lock_identity(db, identity)
    proposal = db.scalar(select(models.TicketProposal).where(
        models.TicketProposal.proposal_id == proposal_id,
        models.TicketProposal.user_id == identity.user_id,
        models.TicketProposal.tenant_id == identity.tenant_id,
    ))
    if proposal is None:
        raise HTTPException(404, "proposal not found")
    if proposal.status == "superseded":
        raise HTTPException(409, "proposal superseded")

    ticket_id = f"T-{proposal_id}"
    if proposal.status == "confirmed":
        ticket = db.scalar(visible_tickets(identity).where(models.Ticket.ticket_id == ticket_id))
        if ticket is None:
            raise HTTPException(404, "ticket not found")
        return ticket.data

    ticket = {
        **proposal.data, "ticket_id": ticket_id, "user_id": identity.user_id,
        "tenant_id": identity.tenant_id, "status": "open",
    }
    db.add(models.Ticket(ticket_id=ticket_id, user_id=identity.user_id, tenant_id=identity.tenant_id, data=ticket))
    proposal.status = "confirmed"
    return ticket
