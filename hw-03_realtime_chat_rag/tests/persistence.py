"""Insert marked test rows, then verify them after reseeding and restart."""
import argparse
from unittest.mock import patch
from uuid import UUID

from sqlalchemy import delete

from agent import memory, qdrant
from agent.graph import load_config

from nimbusdesk.models import ChatRequest, Dialog, Identity, MemoryFact, Ticket
from nimbusdesk.storage import Session


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prepare", "check-seed", "check-restart"])
    parser.add_argument("run_id", type=UUID)
    args = parser.parse_args()
    ticket_id = f"bootstrap-test-{args.run_id}"

    with Session.begin() as db:
        if args.phase == "prepare":
            alice = db.get(Identity, "alice")
            db.add(Dialog(dialog_id=args.run_id, user_id=alice.user_id))
            db.flush()
            db.add(ChatRequest(
                request_id=args.run_id, dialog_id=args.run_id, tenant_id=alice.tenant_id,
                question="Проверка истории", status="completed", result={"answer": "История сохранена"},
            ))
            db.add(Ticket(ticket_id=ticket_id, user_id=alice.user_id, tenant_id=alice.tenant_id,
                          data={"test": str(args.run_id)}))
            print("Добавлены тестовые диалог и тикет")
        elif args.phase == "check-seed":
            ticket = db.get(Ticket, ticket_id)
            if ticket is None or ticket.data != {"test": str(args.run_id)}:
                raise RuntimeError("Seed изменил или удалил записанный тикет")
            print("Повторная загрузка сохранила тикет")
        else:
            dialog = db.get(Dialog, args.run_id)
            if dialog is None or dialog.user_id != "alice":
                raise RuntimeError("Диалог потерян при перезапуске")
            turn = db.get(ChatRequest, args.run_id)
            if turn is None or turn.dialog_id != args.run_id or turn.result != {"answer": "История сохранена"}:
                raise RuntimeError("Реплика диалога потеряна при перезапуске")
            db.delete(turn)
            db.flush()
            db.delete(db.get(Ticket, ticket_id))
            db.delete(dialog)
            print("Диалог и реплика пережили пересоздание контейнеров")

    check_memory(args.phase, args.run_id)


def check_memory(phase, run_id):
    config = load_config()
    config["memory"]["collection"] = f"test-memory-persistence-{run_id}"
    identity = {"user_id": "alice", "tenant_id": "aurora"}
    text = f"Предпочитаю короткие ответы ({run_id})"
    with patch("agent.memory.embed", return_value=[[1, 0]]):
        if phase == "prepare":
            memory.save_fact(text, identity, config)
        elif phase == "check-restart":
            facts = memory.relevant_facts("Какой формат ответа мне удобнее?", identity, config)
            if [fact["text"] for fact in facts] != [text]:
                raise RuntimeError("Поиск по памяти не восстановился после перезапуска")
            with Session.begin() as db:
                db.execute(delete(MemoryFact).where(
                    MemoryFact.text == text,
                    MemoryFact.user_id == identity["user_id"],
                    MemoryFact.tenant_id == identity["tenant_id"],
                ))
            qdrant.request("DELETE", memory.collection_path(config))
            print("Память в PostgreSQL и Qdrant пережила пересоздание контейнеров")


if __name__ == "__main__":
    main()
