from dataclasses import dataclass
from typing import Annotated, Callable, TypedDict
from uuid import UUID

from fastapi import HTTPException

from pydantic import BaseModel, ConfigDict, StringConstraints, TypeAdapter

from agent import memory
from agent.knowledge import search
from agent.nimbusdesk_client import domain_get, domain_request
from nimbusdesk.contracts import (
    SERVICE_ID_PATTERN, TICKET_ID_PATTERN, Account, ServiceStatus, Ticket, TicketDraft, TicketProposal,
)


class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchArgs(EmptyArgs):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class ServiceArgs(EmptyArgs):
    service_id: Annotated[str, StringConstraints(pattern=SERVICE_ID_PATTERN)]


class TicketArgs(EmptyArgs):
    ticket_id: Annotated[str, StringConstraints(pattern=TICKET_ID_PATTERN)]


class DeleteMemoryArgs(EmptyArgs):
    fact_id: UUID
    request_quote: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class MemoryChange(TypedDict):
    fact_id: str


def save_memory(args, context) -> MemoryChange:
    if args.text not in context.question:
        raise HTTPException(422, "Факт должен быть цитатой из последней реплики")
    fact = memory.save_fact(args.text, context.identity, context.config)
    return {"fact_id": str(fact["fact_id"])}


def delete_memory(args, context) -> MemoryChange:
    if args.request_quote not in context.question:
        raise HTTPException(422, "Нужна цитата с просьбой забыть факт из последней реплики")
    if not memory.delete_fact(args.fact_id, context.identity, context.config):
        raise HTTPException(404, "Факт не найден")
    return {"fact_id": str(args.fact_id)}


class KnowledgeHit(TypedDict):
    document_id: str
    version: int
    chunk_id: int
    title: str
    text: str
    score: float


@dataclass(frozen=True)
class Tool:
    description: str
    args: type[BaseModel]
    result: TypeAdapter
    run: Callable


TOOLS = {
    "search_knowledge": Tool(
        "Поиск действующих публичных правил и инструкций NimbusDesk.",
        SearchArgs, TypeAdapter(list[KnowledgeHit]),
        lambda args, context: search(args.query, context.config),
    ),
    "get_account": Tool(
        "Тариф, регион и заполненность хранилища организации пользователя.",
        EmptyArgs, TypeAdapter(Account),
        lambda args, context: domain_get("/account", context.authorization),
    ),
    "get_service_status": Tool(
        "Текущий статус сервиса в регионе пользователя. Сервисы: upload, search, auth.",
        ServiceArgs, TypeAdapter(ServiceStatus),
        lambda args, context: domain_get(
            f"/services/{args.service_id}/status", context.authorization, "service status not found",
        ),
    ),
    "list_tickets": Tool(
        "Список своих обращений текущего пользователя. Используй для «Какие у меня тикеты?». "
        "Аргументы и номера тикетов не нужны. Пустой список означает, что обращений нет.",
        EmptyArgs, TypeAdapter(list[Ticket]),
        lambda args, context: domain_get("/tickets", context.authorization),
    ),
    "get_ticket": Tool(
        "Состояние обращения, принадлежащего текущему пользователю.",
        TicketArgs, TypeAdapter(Ticket),
        lambda args, context: domain_get(f"/tickets/{args.ticket_id}", context.authorization, "ticket not found"),
    ),
    "search_memory_facts": Tool(
        "Поиск своих сохранённых фактов и предпочтений. Если saved_facts не хватает, "
        "сформулируй самостоятельный запрос по смыслу текущей реплики и предыдущих сообщений. "
        "Например, для «удали этот факт» после обсуждения обращения: «как ко мне обращаться, имя или форма обращения».",
        SearchArgs, TypeAdapter(list[memory.MemoryMatch]),
        lambda args, context: memory.relevant_facts(args.query, context.identity, context.config),
    ),
    "save_memory_fact": Tool(
        "Сохранить явно выраженное долгосрочное предпочтение пользователя или факт по его просьбе. "
        "Передай дословную самодостаточную цитату из question с текстом факта.",
        memory.FactInput, TypeAdapter(MemoryChange), save_memory,
    ),
    "delete_memory_fact": Tool(
        "Удалить свой сохранённый факт только по явной просьбе пользователя. "
        "Передай ID из saved_facts, результата search_memory_facts или question и дословную просьбу из question.",
        DeleteMemoryArgs, TypeAdapter(MemoryChange), delete_memory,
    ),
    "prepare_ticket": Tool(
        "Подготовить черновик по просьбе пользователя. Подтверждение — отдельное действие.",
        TicketDraft, TypeAdapter(TicketProposal),
        lambda args, context: domain_request(
            "/ticket-proposals", context.authorization, "service not found", method="POST", body=args.model_dump(),
        ),
    ),
}


def model_tools():
    return [
        {"type": "function", "function": {
            "name": name, "description": tool.description, "parameters": tool.args.model_json_schema(),
        }}
        for name, tool in TOOLS.items()
    ]
