from datetime import datetime
from uuid import UUID

from sqlalchemy import DateTime, ForeignKey, Index, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    type_annotation_map = {str: Text(), dict: JSONB()}


class Account(Base):
    __tablename__ = "accounts"
    __table_args__ = {"schema": "domain"}

    tenant_id: Mapped[str] = mapped_column(primary_key=True)
    data: Mapped[dict]


class Identity(Base):
    __tablename__ = "identities"
    __table_args__ = {"schema": "domain"}

    user_id: Mapped[str] = mapped_column(primary_key=True)
    tenant_id: Mapped[str] = mapped_column(ForeignKey("domain.accounts.tenant_id"))
    role: Mapped[str]
    account: Mapped[Account] = relationship()


class ServiceStatus(Base):
    __tablename__ = "service_statuses"
    __table_args__ = {"schema": "domain"}

    service_id: Mapped[str] = mapped_column(primary_key=True)
    region: Mapped[str] = mapped_column(primary_key=True)
    data: Mapped[dict]


class Ticket(Base):
    __tablename__ = "tickets"
    __table_args__ = {"schema": "domain"}

    ticket_id: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("domain.identities.user_id"))
    tenant_id: Mapped[str] = mapped_column(ForeignKey("domain.accounts.tenant_id"))
    data: Mapped[dict]


class Dialog(Base):
    __tablename__ = "dialogs"

    dialog_id: Mapped[UUID] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("domain.identities.user_id"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class ChatRequest(Base):
    __tablename__ = "chat_requests"
    __table_args__ = (Index("ix_chat_requests_dialog", "dialog_id", "created_at"),)

    request_id: Mapped[UUID] = mapped_column(primary_key=True)
    dialog_id: Mapped[UUID] = mapped_column(ForeignKey("dialogs.dialog_id"))
    tenant_id: Mapped[str] = mapped_column(ForeignKey("domain.accounts.tenant_id"))
    question: Mapped[str]
    status: Mapped[str]
    result: Mapped[dict | None]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ChatRequestTrace(Base):
    __tablename__ = "chat_request_traces"

    request_id: Mapped[UUID] = mapped_column(ForeignKey("chat_requests.request_id", ondelete="CASCADE"), primary_key=True)
    transport: Mapped[str]
    config_version: Mapped[str | None]
    first_text_ms: Mapped[float | None]
    duration_ms: Mapped[float | None]
    details: Mapped[dict]


class MemoryFact(Base):
    __tablename__ = "memory_facts"
    __table_args__ = (Index("ix_memory_facts_owner", "tenant_id", "user_id"),)

    fact_id: Mapped[UUID] = mapped_column(primary_key=True)
    tenant_id: Mapped[str] = mapped_column(ForeignKey("domain.accounts.tenant_id"))
    user_id: Mapped[str] = mapped_column(ForeignKey("domain.identities.user_id"))
    text: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class TicketProposal(Base):
    __tablename__ = "ticket_proposals"
    __table_args__ = {"schema": "domain"}

    proposal_id: Mapped[UUID] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("domain.identities.user_id"))
    tenant_id: Mapped[str] = mapped_column(ForeignKey("domain.accounts.tenant_id"))
    status: Mapped[str]
    data: Mapped[dict]
