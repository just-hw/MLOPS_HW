from typing import Annotated, Literal, TypedDict

from fastapi import Path
from pydantic import BaseModel, ConfigDict, StringConstraints

SERVICE_ID_PATTERN = r"^[a-z][a-z0-9_-]{0,31}$"
TICKET_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
ServiceId = Annotated[str, Path(pattern=SERVICE_ID_PATTERN)]
TicketId = Annotated[str, Path(pattern=TICKET_ID_PATTERN)]


class Account(TypedDict):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class ServiceStatus(TypedDict):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


class Ticket(TypedDict):
    ticket_id: str
    user_id: str
    tenant_id: str
    service_id: str
    subject: str
    description: str
    priority: str
    status: str


class CurrentUser(TypedDict):
    user_id: str
    tenant_id: str


class TicketDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    service_id: Annotated[str, StringConstraints(pattern=SERVICE_ID_PATTERN)]
    subject: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    description: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    priority: Literal["P1", "P2", "P3"]


class TicketProposal(TypedDict):
    proposal_id: str
    service_id: str
    subject: str
    description: str
    priority: Literal["P1", "P2", "P3"]
