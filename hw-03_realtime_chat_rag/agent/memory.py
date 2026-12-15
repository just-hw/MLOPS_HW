from datetime import datetime
from typing import Annotated, TypedDict
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, StringConstraints
from sqlalchemy import func, select, update

from agent import qdrant
from agent.embeddings import embed
from nimbusdesk.contracts import CurrentUser
from nimbusdesk.models import MemoryFact
from nimbusdesk.storage import Session


class FactInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class Fact(TypedDict):
    fact_id: UUID
    text: str
    created_at: datetime


class MemoryMatch(TypedDict):
    fact_id: str
    text: str


class VectorCleanupError(RuntimeError):
    pass


def owner_conditions(identity: CurrentUser):
    return MemoryFact.tenant_id == identity["tenant_id"], MemoryFact.user_id == identity["user_id"]


def collection_path(config):
    return f"/collections/{config['memory']['collection']}"


def save_fact(text: str, identity: CurrentUser, config) -> Fact:
    fact_id = uuid4()
    vector, = embed([text], config["model"])
    path = collection_path(config)
    qdrant.ensure_collection(path, len(vector))

    with Session.begin() as db:
        row = MemoryFact(fact_id=fact_id, text=text, **identity)
        db.add(row)
        db.flush()
        qdrant.request("PUT", f"{path}/points?wait=true", {"points": [
            {"id": str(fact_id), "vector": vector, "payload": {
                "user_id": identity["user_id"], "tenant_id": identity["tenant_id"],
            }},
        ]})
        return {"fact_id": fact_id, "text": text, "created_at": row.created_at}


def list_facts(identity: CurrentUser) -> list[Fact]:
    with Session() as db:
        rows = db.execute(select(
            MemoryFact.fact_id, MemoryFact.text, MemoryFact.created_at,
        ).where(
            *owner_conditions(identity),
            MemoryFact.deleted_at.is_(None),
        ).order_by(MemoryFact.created_at, MemoryFact.fact_id))
        return [dict(row) for row in rows.mappings()]


def delete_fact(fact_id: UUID, identity: CurrentUser, config) -> bool:
    with Session.begin() as db:
        owned_fact = db.scalar(update(MemoryFact).where(
            MemoryFact.fact_id == fact_id,
            *owner_conditions(identity),
        ).values(
            deleted_at=func.coalesce(MemoryFact.deleted_at, func.now()),
            text=None,
        ).returning(MemoryFact.fact_id))
    if owned_fact is None:
        return False

    path = collection_path(config)
    try:
        if qdrant.request("GET", f"{path}/exists")["exists"]:
            qdrant.request("POST", f"{path}/points/delete?wait=true", {"points": [str(fact_id)]})
    except RuntimeError as error:
        raise VectorCleanupError from error
    return True


def relevant_facts(
    question: str, identity: CurrentUser, config, *, saved_this_turn: tuple[str, ...] = (),
) -> list[MemoryMatch]:
    with Session() as db:
        has_facts = db.scalar(select(MemoryFact.fact_id).where(
            *owner_conditions(identity),
            MemoryFact.deleted_at.is_(None),
        ).limit(1))
    if has_facts is None:
        return []

    vector, = embed([question], config["model"])
    limit = config["memory"]["top_k"]
    matches = qdrant.request("POST", f"{collection_path(config)}/points/query", {
        "query": vector,
        "filter": {"must": [
            {"key": field, "match": {"value": identity[field]}}
            for field in ("tenant_id", "user_id")
        ]},
        "limit": limit,
        "score_threshold": config["memory"]["score_threshold"],
        "with_payload": False,
    })["points"]
    ids = list(dict.fromkeys(UUID(fact_id) for fact_id in [
        *(point["id"] for point in matches), *saved_this_turn,
    ]))
    if not ids:
        return []

    with Session() as db:
        rows = db.execute(select(MemoryFact.fact_id, MemoryFact.text).where(
            MemoryFact.fact_id.in_(ids),
            *owner_conditions(identity),
            MemoryFact.deleted_at.is_(None),
        ))
        active = {fact_id: text for fact_id, text in rows}
    return [
        {"fact_id": str(fact_id), "text": active[fact_id]}
        for fact_id in ids if fact_id in active
    ][:limit]
