import json
from pathlib import Path

from sqlalchemy.dialects.postgresql import insert

from nimbusdesk.models import Account, Identity, ServiceStatus, Ticket
from nimbusdesk.storage import Session

DATA = Path(__file__).resolve().parents[1] / "data"


def seed():
    state = json.loads((DATA / "service_state.json").read_text(encoding="utf-8"))

    with Session.begin() as db:
        for model, records, keys in (
            (Account, state["accounts"], ("tenant_id",)),
            (ServiceStatus, state["service_statuses"], ("service_id", "region")),
        ):
            statement = insert(model)
            db.execute(
                statement.on_conflict_do_update(index_elements=list(keys), set_={"data": statement.excluded.data}),
                [{**{key: row[key] for key in keys}, "data": row} for row in records],
            )
        identity = insert(Identity)
        db.execute(
            identity.on_conflict_do_update(
                index_elements=[Identity.user_id],
                set_={"tenant_id": identity.excluded.tenant_id, "role": identity.excluded.role},
            ),
            state["identities"],
        )
        db.execute(
            insert(Ticket).on_conflict_do_nothing(index_elements=[Ticket.ticket_id]),
            [
                {"ticket_id": row["ticket_id"], "user_id": row["user_id"],
                 "tenant_id": row["tenant_id"], "data": row}
                for row in state["tickets"]
            ],
        )
    print(f"Загружено: {len(state['accounts'])} организаций")


if __name__ == "__main__":
    seed()
